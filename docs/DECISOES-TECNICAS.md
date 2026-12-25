# Decisões técnicas — Apollo IA v0.1

**Verificação documental:** 25 de dezembro de 2026. Limites e preços podem mudar; confira o painel e os termos antes de configurar qualquer serviço.

## 1. Modelo de IA

### Escolha inicial: Groq Cloud + `qwen/qwen3.8-27b`

A documentação da Groq lista Qwen 3.8 27B como modelo *Preview*, multimodal, com ferramentas, JSON, modo de raciocínio e modo de instrução. A página de modelo informa contexto de 131.072 tokens e máximo de 16.384 tokens de saída. A Groq publica os seguintes valores de referência: US$ 0,80 por milhão de tokens de entrada e US$ 4,00 por milhão de tokens de saída.

A mesma página publica resultados de benchmark como LiveCodeBench v6 90,3% e SWE-bench Pro 61,7%. Esses números são divulgados pelo provedor/model card, não são uma avaliação independente desta aplicação. Eles usam benchmarks e protocolos diferentes dos resultados de outros modelos; não servem para afirmar superioridade sobre ChatGPT ou outro assistente.

A tabela de limites gratuitos da Groq consultada lista, para Qwen 3.8 27B, limites-base de 10 requisições por minuto, 100 por dia, 8 mil tokens por minuto e 200 mil tokens por dia. A cota real da organização pode variar e deve ser conferida no painel da conta. O modelo é Preview: nome, disponibilidade, limites e comportamento podem mudar. Quando o provedor responder 429, o Apollo para e informa o limite; não faz fallback para um plano pago.

### Alternativa a testar: OpenAI GPT-OSS 120B na Groq

A Groq lista `openai/gpt-oss-120b` com raciocínio, uso de ferramentas, browser search e code execution no catálogo do provedor. O modelo tem 131.072 tokens de contexto e até 65.536 tokens de saída. O preço publicado é US$ 0,33 por milhão de tokens de entrada e US$ 0,71 por milhão de tokens de saída. A documentação da Groq lista uma cota-base gratuita de 10 RPM, 100 RPD, 8K TPM e 200K TPD para esse modelo.

É uma alternativa interessante para comparar qualidade e custo; a presença de capacidades de browser/code execution no catálogo não significa que a Apollo as habilitou. O MVP não executa código nem concede ferramentas ao modelo.

### Comparação resumida

| Opção | Raciocínio e programação | Gratuito | Limites/risco |
|---|---|---|---|
| Qwen 3.8 27B na Groq | Modo thinking; catálogo divulga resultados de coding e uso de ferramentas | Cota gratuita da Groq, sujeita a limites da conta | Preview; 10 RPM / 100 RPD / 8K TPM / 200K TPD como limites-base publicados |
| GPT-OSS 120B na Groq | Raciocínio; suporte a ferramentas; maior modelo MoE | Cota gratuita da Groq, sujeita a limites da conta | 10 RPM / 100 RPD / 8K TPM / 200K TPD como limites-base publicados; comparar qualidade no mesmo conjunto de tarefas |
| Modelo local aberto | Pode funcionar sem enviar prompts a um fornecedor de inferência | Sem tarifa por token, mas exige hardware e energia próprios | Um modelo grande pode não caber na memória de um celular; operação e latência passam a ser responsabilidade local |

**Protocolo de avaliação necessário:** usar tarefas próprias e idênticas nos modelos, com bugs reproduzíveis, geração de testes, refatoração e explicação de código. Registrar taxa de testes aprovados, bugs introduzidos, clareza, latência e custo. Não comparar modelos usando apenas benchmarks publicados por fornecedores.

## 2. Privacidade do modelo

A documentação de privacidade da Groq informa que, por padrão, dados de cliente de solicitações de inferência não são retidos; metadados de uso são coletados. A documentação ressalva retenção limitada quando uma funcionalidade exige armazenamento ou para confiabilidade/abuso. Isso não transforma a API em ambiente apropriado para segredos ou código confidencial.

A Apollo envia o histórico recente da conversa ao provedor para gerar a resposta. O histórico completo da interface fica no armazenamento local do navegador, não em banco de dados Apollo. Não envie senhas, tokens, chaves, dados pessoais ou código privado sem autorização e análise da política aplicável.

## 3. Hospedagem

### Escolha: Cloudflare Workers + Static Assets

O Worker serve a aplicação estática e as rotas de API no mesmo domínio, mantendo a chave da Groq no servidor. A documentação atual do plano Free lista 100.000 solicitações por dia, 10 ms de CPU por invocação e 128 MB de memória. O trabalho de rede aguardando a API do modelo não é o mesmo que tempo de CPU.

O limite de 10 ms de CPU pode ser insuficiente se o Worker passar a fazer processamento pesado. A Apollo deve manter o Worker leve: autenticação, validação, chamada externa e devolução da resposta.

### Comparação

- **Cloudflare Workers Free:** selecionado para esta arquitetura, inclui arquivos estáticos e execução de Worker; 100 mil solicitações/dia, limite de 10 ms de CPU por requisição e cotas por produto.
- **Vercel Hobby:** gratuito, com limites mensais e funções de até 300 segundos na documentação consultada. Também serviria para chat/API, mas a integração com Cloudflare Browser Run usada neste projeto não ficaria disponível como binding nativo.
- **Render Free:** útil para protótipos Node/Python, mas o serviço web gratuito suspende após 15 minutos sem tráfego e pode levar cerca de um minuto para voltar. Não é a melhor experiência para uma assistente interativa.

## 4. Pesquisa de páginas e fontes

A v0.1 implementa leitura de uma URL pública específica usando Cloudflare Browser Run Quick Actions, pelo binding do Worker. A documentação da Cloudflare mostra o método `quickAction("markdown", { url })`, que converte a página em Markdown.

O plano Workers Free inclui 10 minutos de uso de Browser Run por dia, até 3 browsers simultâneos em Browser Sessions, e limite de uma Quick Action a cada 10 segundos. É uma cota pequena para pesquisa frequente, mas suficiente para experimentar páginas pontuais.

Para reduzir risco, a v0.1:
- aceita somente HTTPS e uma lista curta de hosts públicos de documentação;
- não envia cookies nem credenciais para as páginas;
- não tenta contornar CAPTCHA, paywall, robots, bloqueios ou erros 403/429;
- faz uma leitura por solicitação, sem rastrear links ou navegar em contas;
- limita o tamanho do conteúdo enviado ao modelo;
- instrui o modelo a tratar a página como dado não confiável e devolve o URL consultado como fonte.

Essa funcionalidade lê a URL indicada; **não é um mecanismo completo de busca por palavras-chave na web**. Busca geral com índice de pesquisa pode ser uma fase posterior. A Brave Search API tem crédito promocional de US$ 5 por mês, mas não oferece um plano de API independente inteiramente gratuito: a ativação exige cadastro e cartão. Portanto, ela não foi configurada nesta versão.

## 5. Avaliação do Obscura

Repositório analisado: https://github.com/h4ckf0r0day/obscura

O projeto descreve um navegador headless desenvolvido em Rust, com V8, compatibilidade CDP para Puppeteer/Playwright e licença Apache-2.0. O README documenta binários Linux x86_64 e ARM64, Docker e interface MCP/CDP. Isso torna o projeto tecnicamente interessante para um serviço Linux dedicado.

**Não foi integrado à v0.1.** O runtime Cloudflare Workers não é um servidor Linux persistente no qual se possa simplesmente executar esse binário. Seria necessário operar um serviço/container separado ou outra infraestrutura de navegador. Cloudflare Browser Run é uma alternativa gerenciada compatível com Workers, mas é outro produto, não o Obscura.

A documentação de segurança do Obscura reconhece que páginas executam JavaScript não confiável dentro do processo V8 e recomenda isolamento no nível do sistema operacional (container/VM) para cargas não confiáveis. O próprio repositório tem histórico de issue sobre validação de URL/SSRF (#4), com correções e alterações posteriores documentadas. Isso é evidência de atenção ao tema, mas também mostra que não basta confiar em uma flag: a versão implantada precisa ser auditada e isolada.

O número de estrelas, a licença Apache-2.0, os testes e os commits não substituem uma auditoria de segurança independente. Não é possível certificar que o projeto seja “100% confiável” a partir desta inspeção documental. Também não foi possível confirmar de modo independente cada alegação do vídeo curto; a avaliação acima se baseia no repositório, README e política de segurança.

**Conclusão:** não usar Obscura no primeiro lançamento. Reavaliar apenas se houver necessidade real de navegação dinâmica avançada e uma infraestrutura isolada, com egress restrito, autenticação CDP, limites de recursos, atualização de dependências e monitoramento.

## 6. Controles implementados

- Senha única configurada por segredo no servidor; não há criação de conta.
- Cookie de sessão assinado por HMAC, HttpOnly, SameSite=Strict e Secure em HTTPS.
- Verificação de origem nas rotas mutáveis.
- Limites de tentativa de login, chat e pesquisa via Rate Limiting API.
- Tamanho máximo de mensagens e contexto limitado.
- Nenhuma ferramenta de execução de código.
- Chaves apenas em secrets/variáveis do servidor.
- Histórico local no navegador e botão para apagá-lo.
- Cabeçalhos de segurança e política CSP na interface.

O rate limiting da Cloudflare é aproximado e contabilizado por localidade, não um contador global rigoroso. A senha única também não é um sistema multiusuário: use somente em ambiente controlado. Uma publicação pública exigirá autenticação multiusuário, política de privacidade, proteção contra abuso, observabilidade e revisão de segurança.

## Fontes oficiais

- Groq — modelo Qwen 3.8 27B: https://console.groq.com/docs/model/qwen/qwen3.8-27b
- Groq — GPT-OSS 120B: https://console.groq.com/docs/model/openai/gpt-oss-120b
- Groq — limites: https://console.groq.com/docs/rate-limits
- Groq — retenção de dados: https://console.groq.com/docs/your-data
- Cloudflare — Workers Limits: https://developers.cloudflare.com/workers/platform/limits/
- Cloudflare — Workers Pricing: https://developers.cloudflare.com/workers/platform/pricing/
- Cloudflare — Static Assets: https://developers.cloudflare.com/workers/static-assets/
- Cloudflare — Browser Run Markdown: https://developers.cloudflare.com/browser-run/quick-actions/markdown-endpoint/
- Cloudflare — Browser Run Pricing: https://developers.cloudflare.com/browser-run/pricing/
- Cloudflare — Browser Run Limits: https://developers.cloudflare.com/browser-run/limits/
- Vercel — Hobby Plan: https://vercel.com/docs/plans/hobby
- Render — Free Services: https://render.com/docs/free
- Brave — Pricing: https://api-dashboard.search.brave.com/documentation/pricing
- Obscura — README: https://github.com/h4ckf0r0day/obscura
- Obscura — Security Policy: https://github.com/h4ckf0r0day/obscura/blob/main/SECURITY.md
- Obscura — SSRF issue history: https://github.com/h4ckf0r0day/obscura/issues/4
