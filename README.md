# Apollo IA

Assistente de programação em português, em fase inicial. A v0.1 usa um modelo existente pela API da Groq; não treinamos um modelo próprio.

## O que existe nesta versão

- Interface web responsiva com chat e histórico local no navegador.
- Integração server-side com Qwen 3.8 27B via Groq.
- Sessão protegida por senha e cookie assinado.
- Rate limits para login, chat e pesquisa.
- Leitura de uma URL pública de documentação via Cloudflare Browser Run, com link da fonte.
- Nenhuma execução de código e nenhum acesso automático a repositórios.
- Chaves mantidas no servidor, nunca na interface.

## Executar localmente

Requer Node.js 20 ou superior e npm.

1. Instale as dependências e copie `.dev.vars.example` para `.dev.vars`.
2. Defina `ACCESS_PASSWORD`, `SESSION_SECRET` e `GROQ_API_KEY` somente no arquivo local ignorado pelo Git.
3. Execute `npm test`.
4. Execute `npm run dev` e abra o endereço local mostrado pelo Wrangler.

Gere um valor aleatório com pelo menos 32 caracteres para `SESSION_SECRET`. Não compartilhe os valores. Para pesquisa local real, o binding de Browser Run precisa estar disponível na conta de desenvolvimento Cloudflare.

## Configurar o modelo

Modelo padrão: `qwen/qwen3.8-27b` (Preview na documentação consultada). Para comparar outro modelo disponível, configure `GROQ_MODEL` no ambiente do Worker. A Apollo não alterna para plano pago automaticamente.

## Hospedagem

A configuração alvo é Cloudflare Workers com Static Assets e Browser Run. Antes de publicar, crie/acesse sua própria conta, revise os limites e cadastre os secrets no painel ou via Wrangler. Nada foi implantado pela equipe deste repositório.

Não execute `npm run deploy` até revisar a configuração e aprovar a publicação.

Consulte [Configuração e segurança](docs/DECISOES-TECNICAS.md) para limites, privacidade, pesquisa web, custos e avaliação do Obscura.

## Limitações

- A qualidade do modelo precisa ser medida com tarefas reais; não há garantia de ser melhor que ChatGPT.
- Qwen 3.8 27B está listado como Preview e sujeito a alterações e limites.
- O histórico fica no navegador e não sincroniza entre dispositivos.
- A pesquisa atual lê uma URL de documentação aprovada; não faz busca geral na web.
- O acesso é por uma senha compartilhada, adequado somente a um protótipo privado.
- As respostas não são executadas nem validadas automaticamente.

## Testes

`npm test`
