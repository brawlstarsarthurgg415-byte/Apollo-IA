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


## Contrato de treino v5
O Studio usa literalmente o mesmo texto de sistema, a seção `Pedido do usuário:` e o marcador `Saída completa:` deste currículo. O trainer salva BOS antes do prompt e EOS depois da resposta. A loss supervisiona somente os tokens da resposta e o EOS; tokens do prompt servem como contexto e recebem `ignore_index=-100`. A validação calcula loss determinística somente nas respostas e no EOS.

Isso é ajuste supervisionado de instruções usando previsão causal do próximo token **dentro da resposta**, condicionado ao pedido. Não é apenas medir a previsão do próximo token em texto bruto, mas também não prova que o modelo generaliza.

## Limites conhecidos
- São apenas 9 pares de treino e 9 de validação, escritos com assistência de IA e sem revisão humana linha a linha.
- Os exemplos WebGL usam geometria 2D/primitivas e repetem bastante o esqueleto HTML. O exemplo do dirigível não implementa de verdade física, colisão ou pontuação. Portanto, o corpus ainda não ensina um Flappy Bird 3D completo.
- Os exemplos SVG e storyboard validam formatos e demonstram pequenas decisões de composição, mas têm pouca diversidade.
- As referências MIT foram verificadas por hash; são referências conceituais. Nenhum código ou asset dessas fontes foi copiado para o corpus.
- O piloto inicial é limitado a 120 passos, checkpoints e validação a cada 10 passos, com parada antecipada baseada apenas na validação. A tarefa inédita Jardim Aurora é executada somente depois da seleção do checkpoint. Flappy Bird 3D fica adiado até a revisão desse resultado.
