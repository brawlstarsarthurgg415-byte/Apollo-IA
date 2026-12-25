# Treinamento Apollo — experimento do zero

## Requisitos e limites
O treino requer Python 3.10+ e PyTorch compatível com o sistema: `python -m pip install -r requirements.txt`. CPU é suficiente para smoke tests, mas o treino útil depende de dados e computação muito maiores.

**Android/Termux:** a CLI não exige PyTorch. PyTorch em Android ARM64 não é presumido compatível; o pacote desktop não deve ser instalado às cegas. Execute o instalador na raiz do repositório: `bash termux-install.sh`. Ele instala somente Python via `pkg`, se necessário. Não instala container ou sandbox.

Não assuma que Docker, namespaces, bubblewrap ou isolamento de processos funcionam no Android. Nenhum executor de comandos/arquivos está habilitado no Termux.

## Divisão obrigatória e manifestos
Coloque exemplos de treino em `data/corpus/` e validação independente em `data/validation/`. Diretórios precisam ser distintos, não aninhados e conter textos UTF-8 suficientemente longos para o contexto escolhido.

**Todo arquivo de ambos os conjuntos precisa de uma linha correspondente em `manifest.jsonl`** com `source_id`, `project`, `split`, `license`, `attribution`, `url`, `revision`, `sha256`, `file` e `human_reviewed: true`. A licença precisa pertencer ao allowlist conservador Apollo. O treino recusa manifesto ausente, vazio, incompleto, hash divergente ou arquivos sem registro. Não use o mesmo conteúdo, `source_id` ou projeto entre treino e validação. O treino também sinaliza possíveis quase-duplicatas por SimHash; é um filtro heurístico, com falsos positivos e negativos, não garantia contra vazamento.

O tokenizer BPE é ajustado apenas no treino. Validação ausente/insuficiente nunca é substituída por amostras de treino.

## Comandos de treinamento
A partir de `training/`:

```bash
python train.py --data data/corpus --validation-data data/validation --steps 200 --batch-size 8 --context 128
python evaluate.py --data data/corpus --validation-data data/validation --checkpoint runs/apollo-small/checkpoint.pt
python train.py --data data/corpus --validation-data data/validation --steps 200 --resume
```

A retomada adiciona 200 passos ao checkpoint e verifica hashes dos dois conjuntos e a arquitetura. Checkpoints gravados atomicamente guardam pesos, otimizador, passo e RNG. Nunca envie checkpoints, corpus ou segredos ao Git.

## Apollo // Orbit
`python -m apollo.cli` abre a CLI local. No primeiro uso interativo, Enter escolhe Termux se detectado. Preferências, perfis e fila ficam em `~/.apollo/` (ou `APOLLO_HOME`).

Comandos: `/profile name TEXTO`, `/profile calls TEXTO`, `/profile tone TEXTO`, `/profile instructions TEXTO`; `/roles`; `/role add ID descrição`; `/agent add PAPEL NOME --instructions TEXTO`; `/agents 1..100`; `/plan draft TAREFA`; `/plan approve ID`; `/plan reject ID`; `/team`; `/persist on 24h`; `/persist on indefinido`; `/persist off`.

Até haver modelo próprio conectado e executor seguro, agentes IA funcionais são zero. Planos aprovados entram somente na fila e não são executados. O limite 100 é teto de software; CPU/RAM do Android diminuem a capacidade prática.

## Testes e métricas
`python -m unittest discover -s tests -v` executa testes de tensores PyTorch, causalidade, gradientes, manifests, deduplicação heurística, checkpoint, avaliação, CLI e orquestração. O smoke training usa snippets sintéticos próprios; não é treinamento representativo e não demonstra habilidade de programação.

`runs/` é local e ignorado pelo Git. Loss e perplexity são métricas de modelagem de linguagem, não benchmarks de programação. Avaliar programação exige tarefas inéditas, compilação/testes funcionais por linguagem, revisão humana e medição de segurança.
