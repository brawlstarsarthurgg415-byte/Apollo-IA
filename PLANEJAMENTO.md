# Planejamento — Apollo IA

> Status em 25/12/2026: primeira versão web criada na branch `feat/apollo-web-v1`. A Apollo usa um modelo pronto por API; não existe modelo próprio treinado.

## Visão

Criar uma assistente especializada em programação, capaz de conversar, raciocinar, pesquisar documentação pública, ajudar a escrever, explicar, revisar e corrigir código.

## Primeira versão (v0.1)

- [x] Interface web responsiva em português.
- [x] Chat e histórico local no navegador.
- [x] Integração server-side com Groq/Qwen 3.8 27B, com esforço de raciocínio configurado.
- [x] Senha de acesso, sessão assinada e cookies HttpOnly.
- [x] Rate limits e limites de tamanho.
- [x] Leitura de URL pública de documentação com citação da fonte, condicionada à configuração Cloudflare Browser Run.
- [x] Nenhuma execução de código gerado.
- [ ] Configurar secrets na conta do operador.
- [ ] Executar o ambiente Cloudflare real e validar a integração com o modelo.
- [ ] Executar testes de ponta a ponta em dispositivo móvel e desktop.
- [ ] Comparar Qwen 3.8 27B e GPT-OSS 120B com o mesmo conjunto de tarefas.

## Decisões de arquitetura

- Frontend: HTML/CSS/JavaScript sem dependências de runtime.
- Backend: Cloudflare Worker.
- Modelo: Groq API, padrão `qwen/qwen3.8-27b`, configurável no servidor.
- Pesquisa: Cloudflare Browser Run Markdown para uma URL específica e uma allowlist de documentação técnica. A busca geral foi adiada.
- Histórico: armazenamento local do navegador; não há banco de dados remoto na v0.1.
- Segredos: variáveis secretas no ambiente do Worker e `.dev.vars` local ignorado pelo Git.

## Segurança

- Não armazenar chaves no repositório, no HTML, no JavaScript do navegador ou em logs.
- Não enviar segredos nem código confidencial a provedores externos.
- Tratar conteúdo da web como dado não confiável.
- Não contornar paywalls, CAPTCHAs, robots, autenticação ou erros 403/429.
- Não executar código de usuário ou de modelo nesta versão.
- Pedir aprovação antes de qualquer alteração em repositório, conta ou serviço externo.
- Para uso público, substituir a senha única por autenticação multiusuário e revisar privacidade e abuso.

## Próximas etapas

1. Configuração manual pelo proprietário, sem criar contas ou serviços automaticamente.
2. Testes reais da API e da leitura de documentação.
3. Benchmark interno comparando modelos em tarefas de programação com resultados reproduzíveis.
4. Busca geral na web com provedor, limites, fontes e orçamento aprovados.
5. Decidir se o ganho de navegação justifica um serviço de browser isolado. Obscura não faz parte da primeira versão; requer isolamento de processo/container e revisão adicional.
6. Só avaliar execução de código depois de desenhar sandbox com limites estritos e aprovação explícita.

Consulte [Decisões técnicas](docs/DECISOES-TECNICAS.md) para comparação de modelos, limites, privacidade, hospedagem e Obscura.
