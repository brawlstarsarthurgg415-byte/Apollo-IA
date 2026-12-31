# Apollo Studio SFT v5 — pares de pedido e entrega

Currículo original assistido por IA para treinar os formatos de trabalho reais dos três agentes: HTML/WebGL, SVG e JSON de storyboard. Cada documento corresponde a um projeto independente e contém uma instrução de agente, um pedido e uma resposta completa.

## Autoria e licença
O conteúdo dos diretórios train/validation foi escrito para Apollo IA e licenciado pela MIT local. Não houve revisão humana linha a linha (`human_reviewed=false`). Validadores de HTML/JavaScript estático, SVG/XML e storyboard JSON são executados sem executar código. Validar formato não prova funcionalidade ou qualidade.

## Referências
Three.js, Phaser e Motion Canvas estão fixados por commit e licença MIT. red-reddington/web-demos também está fixado por commit MIT; o README público descreve demos Three.js e jogos pequenos. Esses repositórios foram consultados conceitualmente; nenhum código ou asset foi copiado. Exemplos que dependem de CDN não são usados.

## Splits e SFT
- Treino: 9 projetos (3 por modalidade).
- Validação: 9 projetos diferentes (3 por modalidade).
- Tarefas finais: Jardim Aurora, Flappy Bird 3D e cinco exercícios de programação, fora do corpus e da validação.
- O trainer v5 codifica cada exemplo com BOS/EOS e usa batches de comprimento variável, com padding excluído da loss.
