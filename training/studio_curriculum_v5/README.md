# Apollo Studio curriculum v5 — supervised prompt/answer examples

Currículo original assistido por IA, preparado para treinar o formato de trabalho real do Studio. Cada documento possui um pedido de usuário e uma resposta completa do agente, com início/fim de sequência aplicados pelo tokenizer SFT. Os exemplos de treino não são templates de produto; são pequenos exercícios completos sobre projetos distintos.

## Autoria e licença
Todo o texto, os prompts e as respostas-alvo nos diretórios `train/` e `validation/` foram escritos especificamente para esta experiência, com assistência de IA, e são licenciados sob a MIT local. Não houve revisão humana linha a linha; os manifests mantêm `human_reviewed=false`. O scanner de segredos é heurístico.

## Fontes conceituais com revisão e licença fixadas
- Three.js, commit `88a99efe17046e89692d1fc35299628a79a994d8`, MIT.
- Phaser, commit `f23171b8caf432b53c2600fe4bfdb40a608ea08e`, MIT; somente conceitos de física 2D.
- Motion Canvas, commit `7b91435c301d530351dcf5ebb91dd139c002e405`, MIT; somente conceitos de roteiro temporal e interpolação.
- red-reddington/web-demos, commit `9a7f50a322956789f5df2a709a02cc8955e8ee2a`, MIT; exemplos de WebGL/games foram consultados conceitualmente. Nenhum arquivo de demonstração foi copiado; dependências CDN externas foram descartadas.
Os arquivos de licença preservados e seus hashes de conteúdo estão em `THIRD_PARTY_LICENSES/`; revisão, arquivo e git blob IDs estão em `SOURCES.md`.

## Splits
- Treino: 9 projetos, 3 por modalidade (WebGL, SVG e storyboard).
- Validação: 9 projetos diferentes, também separados por modalidade.
- Tarefas finais: Jardim Aurora e Flappy Bird 3D, além de cinco tarefas de código, em `training/evaluation/`. Não estão no corpus nem na validação.
- Cada documento é um exemplo SFT independente; a serialização inclui BOS e EOS por exemplo. O trainer usa lotes de comprimento variável e ignora padding na loss.
