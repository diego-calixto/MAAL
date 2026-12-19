"""
src/models/maal_faithful.py  --  MAAL-F (new file; src/models/maal.py is unchanged)
===================================================================================
"Faithful-by-construction" variant of MAAL for the ICML 2027 paper.

Identical to src/models/maal.py in everything except the classification path:
  * same SharedEncoder (ResNet-50), same SegmentationDecoder;
  * same per-stage saliency heads: 1x1 conv, no bias, on stages 1-4 (256/512/1024/2048 ch),
    bilinearly upsampled (align_corners=True) to the stage-1 resolution;
  * same fusion: 1x1 conv over the 4 maps, no bias  ->  S_fused.

Difference (CAM-style decision path, as in GG-CAM, Zhu et al. 2022):
  * there is no avgpool+fc classifier. The crack logit IS the spatial mean of S_fused:
        z      = mean_{h,w} S_fused + b
        y_cls  = [0, z]            (2 logits, so CrossEntropy(y_cls) == BCE-with-logits(z)
                                    and softmax(y_cls)[1] == sigmoid(z))
    The map aligned with the mask is therefore the map that produces the decision.
  * the alignment loss sees  s * S_fused  with a learned scale s = exp(log_s) > 0 (init 1),
    returned as outputs[2]; the loss is the unchanged src.models.maal.MultiTaskLoss
    (BCE + Dice on positive images, weight ALIGNMENT_WEIGHT = 0.05).
    s lets the logit use large values of S_fused while sigmoid(s * S_fused) stays a
    probability map (GG-CAM's "trainable scale").
  * b and log_s live in a small module (DecisionAffine) so that the optimizer of
    src.utils.common.run_training_pipeline (model.parameters() only) trains them and the
    sanity-check randomization (reset_parameters) can reset them.

Outputs (same order/meaning as MAAL, so the existing train/validate loops work unchanged):
    y_cls [B,2], y_seg [B,1,H,W], align_logits = s*S_fused [B,1,H/4,W/4], per-stage maps (list of 4)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils.common import SharedEncoder, SegmentationDecoder


class DecisionAffine(nn.Module):
    """Holds the classification bias b and the alignment log-scale log_s."""

    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(1))
        self.log_scale = nn.Parameter(torch.zeros(1))

    def reset_parameters(self):
        nn.init.zeros_(self.bias)
        nn.init.zeros_(self.log_scale)


class MultiTaskNetwork(nn.Module):
    def __init__(self, num_classes_cls=2, fusion_mode='learned_forward'):
        super().__init__()
        if fusion_mode != 'learned_forward':
            raise ValueError("Only 'learned_forward' fusion_mode is supported.")
        if num_classes_cls != 2:
            raise ValueError("MAAL-F is defined for the binary crack / no-crack task (num_classes_cls=2).")
        self.encoder = SharedEncoder()

        # identical to src/models/maal.py
        self.saliency_stages = [1, 2, 3, 4]
        stage_channels = [256, 512, 1024, 2048]
        self.saliency_heads = nn.ModuleList([
            nn.Conv2d(ch, 1, kernel_size=1, bias=False)
            for ch in stage_channels
        ])
        self.num_scales = len(self.saliency_heads)
        self.fusion_conv = nn.Conv2d(self.num_scales, 1, kernel_size=1, bias=False)

        # new: decision path through the fused map
        self.decision = DecisionAffine()

        self.decoder = SegmentationDecoder(num_classes=1)

    def forward(self, x):
        features = self.encoder(x)

        saliency_maps = []
        target_size = features[self.saliency_stages[0]].shape[2:]
        for idx, stage_idx in enumerate(self.saliency_stages):
            stage_map = self.saliency_heads[idx](features[stage_idx])
            stage_map = F.interpolate(stage_map, size=target_size, mode='bilinear', align_corners=True)
            saliency_maps.append(stage_map)

        fused = self.fusion_conv(torch.cat(saliency_maps, dim=1))      # S_fused [B,1,h,w]

        z = fused.mean(dim=(2, 3)).squeeze(1) + self.decision.bias     # crack logit [B]
        y_cls = torch.stack([torch.zeros_like(z), z], dim=1)            # [B,2]

        align_logits = fused * torch.exp(self.decision.log_scale)      # s * S_fused

        y_seg = self.decoder(features)
        return y_cls, y_seg, align_logits, saliency_maps
