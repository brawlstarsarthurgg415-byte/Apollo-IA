# Planejamento — Apollo IA

> Status: 25/12/2026. Branch feat/apollo-web-v1. Direção atual: modelo próprio, inicializado e treinado do zero. A proposta anterior de Groq/Qwen foi retirada.

## Objetivo
Criar uma assistente de programação em português com modelo próprio, pesquisa com fontes e ferramentas controladas para trabalhar em arquivos e repositórios.

## Estado real
- [x] Interface web responsiva, chat e histórico local.
- [x] Sessão protegida por senha e cookie HttpOnly; rate limit de login/chat.
- [x] Tokenizer byte-BPE treinável a partir de corpus local.
- [x] Transformer causal PyTorch com pesos inicializados aleatoriamente.
- [x] Treinamento next-token, validação, checkpoint e retomada.
- [x] Script de avaliação por loss/perplexity e geração local.
- [x] Política de dados e manifesto de proveniência.
- [x] Orquestrador assíncrono com concorrência limitada e gate de aprovação.
- [ ] Adicionar corpus licenciado e revisado.
- [ ] Executar treino real, guardar logs e checkpoint fora do Git.
- [ ] Medir benchmark de programação com tarefas próprias e testes verificáveis.
- [ ] Criar inferência própria hospedada e ligar o chat somente depois da avaliação.
- [ ] Implementar executor isolado de arquivos/comandos com consentimento granular.
- [ ] Implementar pesquisa web com busca e leitura pública, citações e limites.

## Arquitetura
- Frontend: HTML/CSS/JS responsivo; histórico local.
- UI/API: Cloudflare Worker leve para servir assets e sessão; sem inferência de terceiros.
- Treino: Python + PyTorch, tokenizer BPE e Transformer do projeto, sem pesos pré-treinados.
- Inferência: serviço próprio futuro; indisponível até existir checkpoint treinado e validado.
- Agentes: orquestrador assíncrono, padrão 2 e máximo 20 tarefas lógicas, limitado por RAM/CPU/VRAM/tempo.

## Segurança
- Nenhuma chave ou segredo no navegador, repositório, prompt de agente ou logs.
- Leitura de arquivos, escrita, execução, rede, acesso a repositórios/contas, deploy, ações destrutivas e custos exigem aprovação específica.
- Futuro executor em container/VM descartável, não-root, sem montagem do host, sem socket Docker, sem segredos e com rede negada por padrão.
- Conteúdo externo é dado não confiável; não contornar autenticação, CAPTCHA, paywall, robots ou bloqueios.
- Não criar contas, contratar recursos ou publicar sem autorização.

## Recursos
Kaggle e Colab podem permitir protótipos gratuitos, mas GPUs e cotas não são garantidas. Treino de um modelo de programação útil exige muito mais dados limpos, computação e avaliação; o primeiro modelo pequeno não será equivalente ao ChatGPT.

Consulte docs/DECISOES-TECNICAS.md, training/DATA_SOURCES.md e training/AGENTS.md.
