# Apollo Studio curriculum v2 — 3D, composição e roteiro

Este currículo foi ampliado com lições originais para preparar o Apollo Studio antes do teste de Flappy Bird 3D. Os textos ensinam fundamentos e fragmentos pequenos. Eles **não incluem um jogo completo, uma capa final reutilizável ou um anúncio final pronto**.

## Origem e licença

Os seis documentos em `train/` e `validation/` são materiais didáticos originais assistidos por IA, preparados para Apollo IA nesta experiência. A licença MIT local se aplica aos exemplos originais Apollo. `human_reviewed=false` permanece explícito: não houve revisão humana independente linha por linha.

## Referência técnica auditada

Os conceitos de cena, câmera, geometria, materiais, iluminação e renderização foram conferidos na documentação oficial do [Three.js](https://github.com/mrdoob/three.js), revisão fixada `88a99efe17046e89692d1fc35299628a79a994d8`. O LICENSE oficial dessa revisão é MIT; a cópia e o link fixados estão em `THIRD_PARTY_LICENSES/THREEJS-MIT.txt` e `SOURCES.md`. A documentação foi usada como referência conceitual. Nenhum código, texto de documentação, imagem, modelo, textura ou asset foi copiado para o corpus Apollo.

## Separação

- `train/`: lições de WebGL/3D, composição SVG e direção de storyboards.
- `validation/`: projetos diferentes (visualizador molecular, capa de exposição mineral e anúncio de temporizador de foco), fora do treino.
- `training/evaluation/fundamentals_tasks.jsonl`: tarefa inédita simples de cena orbital, capa e anúncio.
- `training/evaluation/studio_tasks.jsonl`: tarefa inédita Flappy Bird 3D, separada de treino e validação.
- `training/evaluation/code_tasks.jsonl`: cinco tarefas independentes de programação.

O pipeline verifica commit fixado, hashes de arquivos e licenças, metadados de origem, varredura heurística de privacidade, duplicação e sobreposição com as avaliações. A varredura não substitui revisão humana.
