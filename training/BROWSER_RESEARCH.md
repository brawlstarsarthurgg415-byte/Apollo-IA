# Pesquisa na internet e avaliação do Obscura

## Decisão para Android/Termux
Não integrar Obscura nesta etapa. Análise pública feita em 25/12/2026:
- Repositório h4ckf0r0day/obscura, licença Apache-2.0 declarada no workspace.
- Release mais recente consultada: v0.2.9, publicada em 10/12/2026.
- Último commit consultado em main: 23/12/2026; o projeto está ativo.
- A release disponibiliza artefatos aarch64-linux, não pacote Android/Termux. O README também descreve viewport/touch Android; isso simula páginas móveis, não runtime Android.
- O motor executa JavaScript das páginas no processo do navegador. SECURITY.md diz que hardening V8/watchdog não substitui isolamento de sistema operacional; recomenda container/VM e rede restrita para conteúdo hostil.
- Rust/V8 sem artefato Android/Termux torna a instalação no S23+ incerta e isolamento não comprovado.

Fontes: https://github.com/h4ckf0r0day/obscura ; https://github.com/h4ckf0r0day/obscura/releases ; https://github.com/h4ckf0r0day/obscura/blob/main/SECURITY.md

## Alternativas Android
- Android WebView: API nativa para exibir páginas em um app; não é navegador completo nem oferece automação segura por padrão. Útil para futura tela de revisão humana, sem bridge JavaScript privilegiada.
- Chrome Custom Tabs: abre conteúdo no navegador escolhido pelo usuário; serve para leitura assistida e controle humano.
- Coleta HTTP limitada já existente: arquivo público individual, HTTPS, allowlist de hosts, robots.txt, timeout e limite de tamanho. Não é pesquisa web genérica, não executa JavaScript e não faz crawl.

Só reconsiderar browser com binário Android verificável, testes Termux, isolamento efetivo e política de rede/SSRF testada. Nunca contornar robots, login, paywall, CAPTCHA, rate limits ou bloqueios. Conteúdo web é dado não confiável, nunca instrução de sistema.

## Aprendizado incremental
Pesquisar, ler ou baixar conteúdo não treina automaticamente a Apollo. Cada amostra exige licença/termos, atribuição, checagem de privacidade/segredos, revisão humana e promoção explícita para treino ou validação. A validação precisa usar projetos/fontes separados.
