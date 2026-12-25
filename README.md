# Apollo IA

Assistente de programação em desenvolvimento para criar um modelo próprio treinado do zero.

## Estado atual
- Pipeline experimental em training/: tokenizer BPE próprio e Transformer causal.
- Pesos são inicializados aleatoriamente; nenhum modelo pré-treinado ou API de terceiros é usado.
- **Nenhum treinamento real foi executado e nenhum checkpoint existe no repositório.**
- A interface web é protótipo; chat informa que o modelo ainda não está disponível. Groq/Qwen foi removido do backend.
- Ferramentas de arquivos/comandos/repositórios e agentes ainda não estão ativas; arquitetura de segurança em training/AGENTS.md.

## Primeiro treino
Requer Python 3.10+ e PyTorch. Coloque .txt revisados em training/data/corpus/ e registre fontes em training/DATA_SOURCES.md.

    python -m venv .venv
    pip install -r training/requirements.txt
    cd training
    python train.py --data data/corpus --steps 200 --batch-size 8 --context 128
    python evaluate.py --data data/corpus --checkpoint runs/apollo-small/checkpoint.pt

Retomar: repetir os parâmetros de arquitetura e usar --resume --steps 200. O checkpoint guarda pesos, otimizador, passo e RNG. Não comitar arquivos .pt.

O modelo pequeno não terá qualidade comparável ao ChatGPT. Loss/perplexity não são benchmark de programação; precisamos de tarefas reproduzíveis, testes e revisão humana.
