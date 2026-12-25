# Apollo IA — decisão de modelo próprio (25/12/2026)

## Direção
A proposta Groq/Qwen da v0.1 foi retirada. Não usar API de inferência de terceiros, pesos pré-treinados nem checkpoint de outro modelo. O protótipo cria tokenizer BPE de bytes e Transformer decoder-only com inicialização aleatória. Ainda não há pesos treinados no repositório.

## Protótipo implementado
Tokenizer byte-BPE treinado no corpus local, 4 tokens especiais + 256 bytes + merges. Rede causal com embeddings de token/posição, 4 blocos Transformer (padrão), largura 128, 4 cabeças, contexto 128, LayerNorm e cabeça de linguagem. Objetivo next-token, AdamW, clipping, holdout 95/5, métricas train/validation loss e checkpoints com modelo, otimizador, passo e RNG para retomada. Perplexidade não prova competência de programação.

## Dados
Nenhum dataset foi incluído ou baixado. Use código próprio ou arquivos com licença explícita verificada. The Stack tem licenças de origem variadas e proveniência por amostra; não é uma licença geral única. Stack Exchange usa CC BY-SA por data, com atribuição e ShareAlike. A política e manifesto estão em training/DATA_SOURCES.md.

## Computação e custos
- Kaggle publica acesso gratuito a GPU P100, com disponibilidade e quota semanal; documentação de uso indica até 30 horas/semana, sujeito a alteração e disponibilidade.
- Colab gratuito não garante GPU nem tempo; limites são dinâmicos, recursos mudam e sessões gratuitas podem chegar a 12 horas conforme uso/disponibilidade.
- CPU local serve para testes minúsculos, mas treino é lento. Kaggle/Colab podem treinar protótipo pequeno, não um modelo de programação competitivo.
- RunPod lista RTX 4090 24 GB por cerca de US$0,89/h na página consultada. Vast.ai é marketplace com preços variáveis; a página pública mostra ofertas e medianas, e cobra também armazenamento/tráfego. Nenhuma instância foi criada ou contratada.
- Modelos maiores exigem tokens/dados limpos, múltiplas GPUs, VRAM, paralelismo, armazenamento e dias/semanas. Estimativa de custo séria depende de arquitetura, tokens, throughput medido e duração. Nenhum gasto foi feito.

## Hospedagem
Cloudflare Workers pode servir UI e autenticação, mas não treina PyTorch nem executa inferência de Transformer pesada adequadamente. A rota de chat agora informa que o modelo ainda não está treinado/disponível. Inferência futura deverá rodar em infraestrutura própria controlada, sem fallback para APIs de terceiros.

## Agentes e ferramentas
Ver training/AGENTS.md. Padrão 2 agentes, teto 20, sujeito a recursos. A primeira fase apenas especifica orquestração e permissões. Nenhum executor ativo. Futuro executor isolado, sem privilégios, sem segredos, rede negada por padrão e aprovação antes de leitura/escrita/execução/ações externas.

## Fontes oficiais
- PyTorch checkpoints: https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html
- Hugging Face Tokenizers: https://huggingface.co/docs/tokenizers/python/latest/index.html
- BigCode The Stack: https://www.bigcode-project.org/docs/about/the-stack/
- Stack Exchange licensing: https://opendata.stackexchange.com/help/licensing
- CC BY-SA 4.0: https://creativecommons.org/licenses/by-sa/4.0/
- Kaggle notebooks/GPU: https://www.kaggle.com/docs/notebooks ; https://www.kaggle.com/docs/efficient-gpu-usage
- Colab FAQ: https://research.google.com/colaboratory/faq.html
- RunPod pricing: https://www.runpod.io/pricing
- Vast.ai pricing: https://docs.vast.ai/guides/pricing

Preços e cotas mudam. Nenhuma conta, compra ou implantação foi feita.
