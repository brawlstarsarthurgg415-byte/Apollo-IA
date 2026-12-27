# Treino reproduzível da Apollo no Kaggle (opcional)

O notebook Apollo_Kaggle_Zero_Cost.ipynb executa o modelo próprio a partir de pesos aleatórios. Não usa pesos pré-treinados nem APIs externas de inferência. A GPU gratuita depende da disponibilidade e quota da sua conta; não selecione recursos pagos. Nenhuma sessão é iniciada por este guia.

## Acelerador atual: verificar T4 ×2 na sua conta

A P100 não deve mais ser tratada como acelerador padrão disponível. O Kaggle CLI registra NvidiaTeslaT4 como identificador da GPU T4 ×2; em setembro de 2026, a equipe do Kaggle confirmou que o pool T4 padrão provisiona duas T4. A imagem PyTorch CUDA atual também pode ser incompatível com a arquitetura Pascal da P100. Algumas páginas antigas do Kaggle ainda listam P100, portanto confira a disponibilidade real na sua conta em vez de confiar em tutoriais antigos.

1. Abra o editor do Notebook na sua própria conta.
2. Em Settings → Accelerator, confira se GPU T4 ×2 está disponível e se sua quota gratuita permite uso.
3. Se a opção estiver indisponível, deixe CPU ou pare. Não escolha uma opção paga.
4. Depois de iniciar manualmente uma sessão gratuita, rode:

```python
!nvidia-smi -L
import torch
print("CUDA:", torch.cuda.is_available())
print("GPU count:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_name(i))
```

Este repositório não consegue consultar o estado privado da sua conta Kaggle. Só a interface da sua conta confirma a disponibilidade no momento.

Fontes:
- https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md
- https://github.com/Kaggle/kaggle-cli/issues/1196
- https://github.com/Kaggle/kaggle-cli/issues/1151
- https://www.kaggle.com/docs/notebooks (página que ainda pode conter informação antiga sobre P100)

## Primeiro treino reproduzível

Para validar somente o pipeline, mantenha DATA_ROOT = None. O notebook produz snippets sintéticos originais, treina do zero e valida em split independente. Isso não mede capacidade de programação.

Modos:
- APOLLO_GPU_MODE=auto: prefere duas placas no treino compatível, se ambas forem detectadas.
- APOLLO_GPU_MODE=one + APOLLO_GPU_INDEX=1: usa apenas GPU 1.
- APOLLO_GPU_MODE=two + APOLLO_GPU_INDEX=1: tenta GPU 1 como principal e GPU 0 como secundária.
- APOLLO_GPU_INDEX=0: usa GPU 0 como principal.

Na CLI Python da Apollo, a preferência e o índice são salvos por /gpu one 1, /gpu two 1 ou /gpu auto 0. Os scripts de treino/avaliação/geração também aceitam --gpu-mode e --gpu-index, por exemplo:

```bash
python train.py --data data/corpus --validation-data data/validation --out runs/apollo-small --steps 200 --gpu-mode two --gpu-index 1
python evaluate.py --data data/corpus --validation-data data/validation --checkpoint runs/apollo-small/checkpoint.pt --gpu-mode one --gpu-index 1
python generate.py --checkpoint runs/apollo-small/checkpoint.pt --prompt "def soma(a, b):" --gpu-mode one --gpu-index 1
```

O notebook faz um probe diagnóstico de forward + backward, separado dos passos reais de otimização. O probe só recebe status validado depois de verificar loss finita, gradientes finitos e evidência de backward finito nos dois dispositivos. O estado RNG CPU/CUDA é restaurado em finally e o probe não incrementa o contador de treino. Durante o treino, zero_grad ocorre antes do forward; cada passo real verifica loss e gradientes finitos e registra forward/backward por dispositivo. multi_gpu_work_verified exige probe finito e evidência dos dois dispositivos nos passos reais. multi_gpu_training_requested sozinho é apenas configuração. As placas não compartilham automaticamente VRAM: cada T4 tem sua própria memória e DataParallel divide o batch.

## Retomar checkpoint anexado automaticamente

1. Salve a versão do Notebook que concluiu o treino e confirme apollo_checkpoint/checkpoint.pt, tokenizer.json e training-summary.json em Output.
2. Na próxima sessão, use Input → Add Input → Notebook Output e anexe a saída da versão anterior.
3. O Notebook procura automaticamente por checkpoint.pt acompanhado de tokenizer.json em /kaggle/input. Se encontrar exatamente um, ele o seleciona.
4. Se encontrar mais de um, a retomada automática é interrompida para evitar escolher o arquivo errado. Defina APOLLO_RESUME_FROM com o caminho exato para checkpoint.pt, ou ajuste RESUME_FROM na célula de configuração.
5. A retomada verifica fingerprints dos bytes de treino e validação e a arquitetura; restaura modelo, AdamW, contador de passo e RNG. Não altere dados ou arquitetura durante a retomada.
6. O novo checkpoint será salvo em /kaggle/working/apollo_checkpoint. Salve outra versão para manter o estado atualizado anexável.

O notebook não inicia sessões por conta própria nem mantém compute em background.

## Dados reais — aprovação obrigatória

Não há corpus real aprovado embutido. **Não defina DATA_ROOT para um dataset real até que você aprove explicitamente a fonte, licença, proveniência, atribuição e separação por projeto.** A curadoria e os manifestos descritos em DATA_SOURCES.md precisam ser revistos por você. Use projetos diferentes para treino e validação. evaluation/code_tasks.jsonl é separado e fica fora do treino; contém tarefas sintéticas internas para avaliação.

## Comandos reproduzíveis fora do Kaggle

A partir de training/:

```bash
# Smoke sintético CPU: cria dataset, treina 8 passos, retoma +4 e salva checkpoint.
python synthetic_smoke.py --workspace runs/synthetic-smoke

# Corpus real somente depois da aprovação explícita e revisão do manifesto/licença/proveniência.
python train.py --data data/corpus --validation-data data/validation --out runs/apollo-small --steps 200 --gpu-mode auto

# Retomar: --steps representa passos adicionais.
python train.py --data data/corpus --validation-data data/validation --out runs/apollo-small --steps 200 --resume --gpu-mode auto

# Loss/perplexity e avaliação de tarefas inéditas (não executa o código gerado).
python evaluate.py --data data/corpus --validation-data data/validation --checkpoint runs/apollo-small/checkpoint.pt
python evaluate_code_tasks.py --checkpoint runs/apollo-small/checkpoint.pt --tasks evaluation/code_tasks.jsonl --output runs/code-evaluation/results.json --gpu-mode auto
```

A avaliação registra respostas e análise sintática estática opcional. Testes funcionais continuam desligados até existir sandbox descartável isolado, comprovado e revisado.

## Limites

- 10B é o teto futuro de parâmetros únicos somando principal, divisora e agentes ativos. Não são 10B por agente.
- 100 agentes é meta arquitetural, não promessa de 100 inferências simultâneas no Kaggle gratuito.
- O custo só pode ser R$ 0 quando o editor mostrar quota gratuita disponível e você selecionar o acelerador gratuito. A disponibilidade varia por conta e horário.
- Nenhuma sessão Kaggle real foi iniciada ou testada por este trabalho.


## Correção do relatório multi-GPU
O campo gpu_probe é apenas um probe diagnóstico e não conta como passo de treino. Estados RNG de CPU e CUDA são salvos antes e restaurados em finally. O campo gpu_training_evidence coleta IDs separadamente nos hooks de forward e backward durante os passos reais de otimização. multi_gpu_work_verified só é verdadeiro se o probe tiver loss/gradientes finitos e as duas GPUs escolhidas aparecerem em forward e backward finitos durante pelo menos um passo real de treino. multi_gpu_training_requested sozinho é somente configuração. Sem execução em hardware físico, não declare teste real com duas GPUs.


## Contexto padrão da CLI
O contexto padrão da Apollo é 128 tokens. O chat usa um prompt compacto; quando necessário, remove todo o histórico primeiro e o estado da equipe depois. As instruções essenciais e a mensagem atual nunca são descartadas silenciosamente. Se ainda não couberem, a CLI informa o limite e pede uma tarefa/instrução menor. Instruções personalizadas muito longas podem exceder esse contexto.

## Sobreposição e segredos
A comparação das tarefas públicas com treino e validação é textual e heurística; não prova ausência de vazamento semântico. A triagem de segredos cobre formatos comuns (chaves privadas, tokens, JWT, Bearer, variáveis de ambiente, JSON/YAML e URLs com credenciais), mas não garante detecção completa. Revisão humana de autoria, licença, privacidade e segredos é obrigatória para cada arquivo.
