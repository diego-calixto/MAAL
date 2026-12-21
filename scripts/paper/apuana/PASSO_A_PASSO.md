# Rodar o protocolo v2 do MAAL no Apuana (CIn/UFPE)

Uma única submissão roda tudo, sem precisar intervir:

1. **Teste rápido na GPU (smoke):** cada modelo treina 1 época e é avaliado. Se falhar, o Slurm cancela o resto, sem gastar GPU.
2. **Treino:** 35 tarefas (7 modelos × 5 folds).
3. **Avaliação:** as mesmas 35 tarefas.
   - **Avaliação externa (DeepCrack):** os mesmos 35 modelos avaliados no DeepCrack, sem novo treino. Começa depois da avaliação principal.
4. **Finalização:** gera as tabelas do artigo e a tabela de custo, e empacota os resultados num `.tar.gz` no seu `$HOME`.

Se um job for interrompido (preempção), o Slurm o recoloca na fila e ele continua de onde parou. O treino retoma da última época salva, com resultado idêntico ao de uma execução sem interrupção. A avaliação retoma a partir da última imagem gravada.

Nada no experimento muda: os scripts chamam `train_protocol_v2.py` e `eval_faithfulness.py` com os mesmos argumentos de `run_train_protocol_v2.sh` e `run_eval_faithfulness.sh`. Mudam só os caminhos, os recursos pedidos ao Slurm e a ordem dos jobs.

Troque `<login>` pelo seu usuário do CIn. Os comandos do seu computador são para o **PowerShell** (não use o Prompt de Comando nem o Git Bash), com a VPN do CIn ligada.

O código vem do GitHub: depois do `git push` feito no seu computador, o cluster só precisa de um `git pull`.

## 1. No cluster: entrar e atualizar o código

```powershell
ssh <login>@slurm-client1.cin.ufpe.br
```

Os comandos abaixo rodam no cluster:

```bash
cd ~/MAAL
git status                                                 # veja se há arquivos alterados ou não rastreados
git pull                                                   # baixa o código atualizado do GitHub
sed -i 's/\r$//' scripts/paper/apuana/*.sh                 # garante fim de linha Linux
```

Se o `git pull` recusar porque arquivos locais seriam sobrescritos (por exemplo, scripts copiados antes à mão), guarde-os e repita:

```bash
git stash -u && git pull                                   # as alterações locais ficam guardadas no stash
```

O dataset precisa estar em `~/MAAL/processed_dataset_MTL`, com `Positive/images`, `Positive/masks`, `Negative/images` e `Negative/masks`. É o mesmo local usado nos jobs anteriores; o git não o toca (está no `.gitignore`).

## 2. No cluster: preparar o DeepCrack (uma vez, cerca de 1 minuto)

Os dados do DeepCrack não ficam no GitHub, por causa da licença (uso não comercial em pesquisa). O script baixa o zip oficial, confere a soma SHA-256, gera os 829 patches com os mesmos argumentos do artigo e confere que a lista de patches é idêntica à preparação local:

```bash
bash ~/MAAL/scripts/paper/apuana/prepare_deepcrack.sh
```

Ele deve terminar com **`DEEPCRACK OK`**. Se esta etapa for pulada, a avaliação externa não é submetida (aparece um aviso), e o resto roda normalmente.

## 3. No cluster: verificação (1 a 3 minutos)

```bash
bash ~/MAAL/scripts/paper/apuana/preflight.sh
```

O preflight confere:
- o ambiente Python (`~/maal` ou `~/env_maal`);
- a versão do código;
- o dataset (contagem de imagens e máscaras);
- o DeepCrack preparado (esperado: 794 patches positivos e 35 negativos);
- os pesos do ResNet-50, que ele baixa para o cache (os nós de computação podem não ter internet);
- a pasta de resultados (`$SCRATCH/maal_v2`);
- a lista de nós com GPU.

Ele deve terminar com **`PREFLIGHT OK`**. Se aparecer `[FAIL]`, corrija o item indicado e rode o preflight de novo.

## 4. No cluster: submeter tudo (uma vez)

```bash
bash ~/MAAL/scripts/paper/apuana/submit_all.sh
```

O comando mostra os números dos 5 jobs (smoke, train, eval, external e finalize) e termina. Você pode desconectar (`exit`): os jobs continuam na fila.

**Escolha de GPU.** Por padrão, só os nós com A100 são usados (`GPU_SET=a100`). Assim todos os modelos rodam no mesmo tipo de GPU, e a tabela de custo computacional compara medidas equivalentes. Se a fila das A100 estiver muito longa, há duas alternativas:
- `GPU_SET=big bash ~/MAAL/scripts/paper/apuana/submit_all.sh`: qualquer GPU, exceto as RTX 3090 de 24 GB;
- `GPU_SET=any bash ~/MAAL/scripts/paper/apuana/submit_all.sh`: sem restrição de GPU.

## 5. Acompanhar (quando quiser)

```bash
bash ~/MAAL/scripts/paper/apuana/status.sh                  # fila + progresso por modelo e fold
squeue -u $USER                                             # fila do Slurm
tail -f $SCRATCH/maal_v2/logs/smoke_*.out                    # log do teste rápido
ls $SCRATCH/maal_v2/logs/                                    # logs de cada tarefa
```

No `status.sh`, cada fold aparece com dois códigos, treino/avaliação:

| Código | Significado |
|---|---|
| `T` | treino concluído |
| `t7` | treinando, na época 7 |
| `E` | avaliação concluída |
| `e` | avaliando |
| `-` | ainda não começou |

A última linha do `status.sh` também mostra `EXTERNAL (DeepCrack) n/35`.

O log do smoke mostra, para cada modelo, a GPU usada, o pico de memória e o tempo de uma época. Com esses números dá para estimar a duração do treino completo.

## 6. Se algo falhar

Rode de novo o **mesmo comando** do passo 4. O script submete apenas o que ainda não terminou: folds com `fold_summary.json` e avaliações com `DONE` são pulados. Os logs com problema aparecem no final do `status.sh`.

## 7. Buscar os resultados

Ao final, o arquivo `~/maal_v2_results/maal_v2_results_<data>.tar.gz` contém:
- tudo de `protocol_v2/`, exceto os checkpoints `.pt`: históricos, `fold_summary.json` (com o custo de GPU), `split_manifest.csv` e `dataset_manifest.json`;
- a avaliação por imagem;
- a avaliação no DeepCrack (`paper_faithfulness/<RUN_ID>/external_DeepCrack/`);
- as tabelas do artigo (`paper_tables/`) e as do DeepCrack (`paper_tables/external_DeepCrack/`);
- os logs.

Para trazer o pacote, no PowerShell do seu computador:

```powershell
scp "<login>@slurm-client1.cin.ufpe.br:~/maal_v2_results/maal_v2_results_*.tar.gz" $env:USERPROFILE\Desktop\github\MAAL\resultados_cluster\
```

Os checkpoints (`best.pt` e `last.pt`, cerca de 50 GB) ficam em `$SCRATCH/maal_v2/protocol_v2`. O `$SCRATCH` apaga arquivos sem uso há 90 dias. Para guardá-los, copie-os para o `$ARCHIVE`, que só está disponível no nó de login.
