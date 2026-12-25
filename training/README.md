# Treinamento Apollo — experimento do zero

## Requisitos e limitações
Python 3.10+ e PyTorch instalado. `pip install -r requirements.txt`. Use uma máquina com memória suficiente; para iniciar, prefira modelo minúsculo e poucos passos. CPU funciona para testes; GPU não é obrigatória para o smoke test.

No Termux, PyTorch em Android/ARM64 pode não ter uma distribuição compatível. Não assuma que Docker, namespaces, bubblewrap ou isolamento de processos funcionam no Android. No servidor, confirme recursos e isolamento de container/VM antes de ativar qualquer executor. A CLI atual não executa comandos, não lê/escreve arquivos do usuário e não acessa repositórios.

## Divisão obrigatória
Coloque exemplos de treino em `data/corpus/` e arquivos de validação independentes em `data/validation/`. Os diretórios precisam ser separados e não podem conter um ao outro. Pelo menos um arquivo não vazio em cada split; cada split deve conter arquivo com no mínimo `context + 1` tokens após tokenização.

Não use o mesmo conteúdo, `source_id` ou projeto nos dois conjuntos. Para dados coletados, os manifestos `manifest.jsonl` registram `source_id`, projeto e split. A validação não é criada automaticamente a partir do treino. Se estiver ausente ou insuficiente, o script encerra com erro. O tokenizer BPE é aprendido exclusivamente nos arquivos de treino.

## Comandos
A partir de `training/`:

```bash
python train.py --data data/corpus --validation-data data/validation --steps 200 --batch-size 8 --context 128
python evaluate.py --data data/corpus --validation-data data/validation --checkpoint runs/apollo-small/checkpoint.pt
python train.py --data data/corpus --validation-data data/validation --steps 200 --resume
```

O último comando adiciona 200 passos ao checkpoint existente. A retomada verifica hashes dos dados e a arquitetura; se mudarem, recusa. Checkpoints são gravados atomicamente e guardam pesos, otimizador, passo e RNG. Nunca envie checkpoints, corpus ou segredos ao Git.

## Terminal
`python -m apollo.cli` abre a interface Apollo // Orbit. `/agents N` define slots solicitados (1–20), não agentes funcionais. `/persist on 24h` e `/persist on indefinido` guardam estado, mas não ativam um worker. O chat só responde quando houver modelo treinado e uma camada de inferência própria conectada — isso ainda não existe.

## Testes PyTorch
`python -m unittest discover -s tests -v` executa testes reais de tensor, causalidade, gradientes, separação de dados, checkpoint, avaliação, configuração e política de ingestão. Um treino de dois passos usa snippets sintéticos originais de teste; não é treinamento representativo e não é evidência de habilidade de programação.

## Artefatos e métricas
`runs/` é local e ignorado pelo Git. Loss e perplexity são métricas de modelagem de linguagem, não benchmarks de programação. Avaliar programação exige tarefas de teste inéditas, compilação/testes funcionais por linguagem, revisão humana e medição de segurança.
