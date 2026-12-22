# Apuana: regras da documentação e padrão de uso

Fonte: documentação oficial em https://apuana.cin.ufpe.br, extraída em 21/12/2026 do pacote `assets/index-DMZSwvTo.js`. Foram lidas as 19 páginas: Visão Geral, Arquitetura, Instruções de Uso, Infraestrutura e políticas, Dashboard, FAQ, as páginas de Teoria, Guia do Usuário, Executando o seu código, Python, Nós Múltiplos, ACLs e Portabilidade.

As regras estão separadas em dois grupos: **documentado** (com a página de origem) e **a verificar no cluster** (a documentação é omissa ou se contradiz).

## 1. Regras documentadas

### Acesso
- **Requisitos.** É preciso ter login `cin.ufpe.br`, acesso habilitado pelo formulário de cadastro e a VPN do CIn ligada. *(Instruções de Uso)*
- **Conexão.** `ssh <login>@slurm-client1.cin.ufpe.br` *(Instruções de Uso)*
- **Chave SSH.** A FAQ ensina a criar uma com `ssh-keygen -t rsa`, então chaves são permitidas. *(FAQ 3)*

### Nó de login (slurm-client1/2)
- *"Os nós de login são usados por todos que usam o cluster e deve-se tomar cuidado para não sobrecarregá-los. Consequentemente, apenas processos muito curtos e leves devem ser executados nesses nós."* *(Partes de um cluster)*
- **O que é leve:** `git`, `curl`/`rsync` de arquivos, `ls`, `sbatch`, `squeue`, `sinfo`, `sacct` e editar arquivos. **Não é leve:** treinar, avaliar, preparar datasets ou instalar pacotes grandes.
- **`$ARCHIVE`** só existe nos nós de login. *(Infraestrutura)*

### Partições *(Instruções de Uso, tabela "Partições")*
*"O cluster possui sete partições. Apenas `install` e `debug` aceitam execução interativa."*

| Partição | Interativa | Recursos | Tempo máx. | Prioridade |
|---|---|---|---|---|
| emergency | não | completo | 1 dia | 1000 |
| install | **sim** | meio nó | 30 min | 100 |
| debug | **sim** | nó completo | 30 min | 10 |
| short-simple | não | meio nó | 2 dias | 100 |
| short-complex | não | nó completo | 2 dias | 50 |
| long-simple | não | meio nó | 7 dias | 50 |
| long-complex | não | nó completo | 7 dias | 25 |

### QoS *(Instruções de Uso; FAQ 4)*
| QoS | Máx. CPUs | Máx. RAM | Máx. GPUs |
|---|---|---|---|
| simple | 16 | 64 GB | 2 |
| complex | 48 | 500 GB | 4 |

- *"Quanto mais recursos ele solicitar, menor a prioridade."* *(Arquitetura)*
- *"Não é possível solicitar mais memória do que o estabelecido pelos limites do cluster, que dependem da partição utilizada."* Os recursos são fixados na submissão. *(FAQ 7)*

### Jobs
- **Sessão interativa:** `salloc`, só nas partições `install` e `debug`.
  - O exemplo `salloc --mem 64G -c 48 --gpus 1` *(Instruções de Uso)* não indica partição e contradiz a tabela; vale a tabela.
  - Para levar o ambiente atual ao job interativo, use `--preserve-env` no `srun`. *(Executando o seu código)*
- **Job em lote:** `sbatch script.sh`, com diretivas `#SBATCH` (`--job-name`, `-c`, `--mem`, `--time`, `--gres`/`--gpus`, `-o`/`--error`). *(Executando o seu código; Instruções de Uso)*
- **Gerenciamento:** `squeue`, `scancel <id>` e `sacct -j <id> --format=JobID,State,Elapsed,MaxRSS,AveCPU,ReqMem,AllocCPUs`. *(Instruções de Uso; FAQ 9)*
- **Estado PD:** AssocGrp, AssocMax, BeginTime, Dependency, QOSMax, Priority ou Resources. *(FAQ 6)*
- **Preempção:** *"Ao sofrer interrupção, o job volta para a fila de espera ... O usuário é responsável por implementar o salvamento e carregamento do estado do seu job (checkpointing)."* *(Arquitetura; FAQ 8)*

### Armazenamento *(Infraestrutura)*
| Caminho | Uso | Cota | Backup | Limpeza |
|---|---|---|---|---|
| `$HOME` | código, bibliotecas, ambientes | 100 GB / 1.000K arquivos | diário | não |
| `$SCRATCH` | resultados temporários, datasets processados | — | não | 90 dias sem uso |
| `$SLURM_TMPDIR` | disco local do nó | 4 TB | não | fim do job |
| `/network/projects/` | compartilhado | 200 GB | diário | não |
| `$ARCHIVE` | longo prazo, só no login | 500 GB | não | não |

- **Ver a cota do `$HOME`:** `beegfs-ctl --cfgFile=/etc/beegfs/home.d/beegfs-client.conf --getquota --uid $USER`

### Python *(Instruções de Uso; Python; Portabilidade)*
- **Padrão documentado:** carregar o módulo, criar o venv em `$HOME/<env>`, ativar e instalar com `pip`.
- **Alternativa:** `module load miniforge3/2025.07` e `conda create -n <env> python=<versão> -y`.
- **Versões:** *"Mantenha registro das versões específicas (ex: pip freeze)."*

### Transferência de arquivos *(Instruções de Uso)*
- `rsync --bwlimit=1000 -azP <pasta> <login>@slurm-client1.cin.ufpe.br:~`, nos dois sentidos.

### GPUs *(FAQ 5)*
| Nó | GPUs |
|---|---|
| 1 | RTX 3090 + RTX 5090 |
| 2–3 | 3 × RTX 3090 |
| 4–5 | 2 × RTX 3090 |
| 6 | 1 × A100 80 GB |
| 7 | 2 × A100 |
| 8 | 1 × L40S |
| 9 | 2 × A100 |
| 10 | 1 × RTX PRO 6000 |

## 2. A verificar no cluster (documentação omissa ou contraditória)

1. **Nome do módulo de Python.** A documentação cita `Python3.10`, `Python/3.10`, `python/3.8`, `python/3.7` e `python/3.5`. No nó da partição `install`, `module spider Python` não encontrou nenhum. É preciso ver o que existe nos nós de GPU.
2. **Software dos nós.** O `.venv` atual aponta para `/opt/easybuild/software/Python/3.10.8-GCCcore-12.2.0`, que não existe nem no login nem no nó `install`. Falta saber em que nó ele foi criado e se esse caminho existe nos nós de GPU.
3. **Nós de cada partição:** em particular, se os nós com A100 estão em `short-simple` ou só em `short-complex`.
4. **QoS do usuário:** quais estão liberadas para a associação e se é preciso passar `--qos`.
5. **Internet nos nós de computação:** não documentado.
6. **`$SCRATCH`:** se a variável está definida para o usuário.

## 3. Padrão para rodar o MAAL (depois da verificação)
1. **No login, só tarefas leves:** `git pull`, `curl` dos arquivos grandes (pesos do ResNet-50, zip do DeepCrack), `sbatch`, `squeue`.
2. **Ambiente Python:**
   - criar e instalar dentro de uma alocação `salloc -p install`, com no máximo 30 minutos e meio nó;
   - ou criar por um job `sbatch -p install`, se a instalação passar de 30 minutos ou precisar ser repetida;
   - usar o mesmo interpretador que existir nos nós de GPU.
3. **Teste curto de GPU:** um job `sbatch` de poucos minutos na partição dos jobs, que importa o torch, verifica a CUDA e mostra a GPU. Ele confirma que o ambiente funciona onde os jobs vão rodar.
4. **Preparo de dados (DeepCrack):** dentro de `salloc -p install` (cerca de 1 minuto), nunca no login.
5. **Submissão:** `submit_all.sh` no login, que só chama `sbatch`.
   - Recursos por tarefa: 1 GPU, 8 CPUs e 48–64 GB, dentro do QoS simple.
   - Tempo: 2 dias (partições short).
   - Checkpoint e `--requeue` para a preempção.
6. **Resultados:** saem do `$SCRATCH` e são empacotados no `$HOME`; os checkpoints podem ir para o `$ARCHIVE` (só no login).
