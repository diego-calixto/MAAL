"""
src/models/maal_scaled.py  (new file, H-014)
=============================================
MAAL-S: the MAAL network of src/models/maal.py with the learned alignment scale of MAAL-F.

Purpose: a controlled counterpart of MAAL-F. MAAL-S and MAAL-F share
  * the encoder, decoder, per-stage heads and bias-free fusion (identical modules and names);
  * the aligned map s * S_fused with s = exp(log_scale), log_scale trained from 0;
  * the loss (src.models.maal.MultiTaskLoss) and the training protocol.
They differ only in what the classifier reads:
  * MAAL-S: y_cls = fc(GAP(F4)), as in MAAL (the map is an auxiliary output);
  * MAAL-F: crack logit = mean(S_fused) + b (the map is the decision).
A consequence of that single difference is that, in MAAL-F, the classification loss also trains S_fused.

Outputs follow src/models/maal.py: (y_cls, y_seg, align_logits = s * S_fused, saliency_maps).
Nothing in the existing files is modified.
"""
import torch
import torch.nn as nn

from src.models.maal import MultiTaskNetwork as MAALNetwork


class AlignScale(nn.Module):
    """Holds the alignment log-scale (same parameterisation as DecisionAffine.log_scale of MAAL-F)."""

    def __init__(self):
        super().__init__()
        self.log_scale = nn.Parameter(torch.zeros(1))

    def reset_parameters(self):
        nn.init.zeros_(self.log_scale)


class MultiTaskNetwork(MAALNetwork):
    def __init__(self, num_classes_cls=2, fusion_mode='learned_forward'):
        super().__init__(num_classes_cls=num_classes_cls, fusion_mode=fusion_mode)
        self.align_scale = AlignScale()

    def forward(self, x):
        y_cls, y_seg, fused, saliency_maps = super().forward(x)
        return y_cls, y_seg, fused * torch.exp(self.align_scale.log_scale), saliency_maps
