# Apollo Studio AI experimental (desktop)

Esta versão substitui o Studio paramétrico. O antigo `project_generator.py` foi removido; a interface não fabrica jogos, capas ou storyboards por palavras-chave.

## O que acontece no clique

1. O agente de programação chama `ApolloInference.generate()` e precisa escrever o HTML e JavaScript do jogo.
2. O agente visual faz outra chamada ao mesmo checkpoint e precisa escrever um SVG completo.
3. O agente de vídeo faz uma terceira chamada e precisa escrever um storyboard JSON. Pillow e FFmpeg desenham/codificam as cenas com primitivas 2D predefinidas (pássaro, portal, esfera, estrela), painéis de texto e movimento simples. A Apollo escolhe texto, paleta, forma e movimento; o renderizador não é um modelo de vídeo.

É **um único ApolloLM local compartilhado**, com prompts de papel separados. Não há modelo separado de imagem ou vídeo nem serviço remoto. Os prompts de sistema são conteúdo fixo; os textos brutos retornados pelo modelo são guardados em `trace.json`, nos arquivos `*-model-output.txt` e no ZIP. Ferramentas, validações e saídas fixas são identificadas separadamente.

## Requisitos

- Python 3.10+.
- Um checkpoint Apollo compatível, treinado do zero. Sem checkpoint, o servidor inicia em modo informativo, mas bloqueia novas execuções.
- PyTorch compatível com esse checkpoint.
- Pillow e FFmpeg para renderizar o vídeo. Sem eles, o storyboard permanece e o MP4 é marcado como indisponível.
- Node.js é opcional. Quando presente, `node --check` analisa sintaxe sem executar o código.

Instalação das dependências Python:

```bash
python -m pip install -r training/requirements.txt pillow
```

FFmpeg precisa ser instalado pelo gerenciador de pacotes do computador (por exemplo, `sudo apt install ffmpeg` em Debian/Ubuntu).

Não usa pesos pré-treinados nem APIs externas de inferência. O servidor escuta somente em `127.0.0.1`.

## Iniciar

Na raiz do repositório:

```bash
python -m experimental.studio_server --checkpoint caminho/para/checkpoint.pt
```

Também é possível definir `APOLLO_CHECKPOINT` e iniciar com:

```bash
python -m experimental.studio_server
```

Para escolher dispositivo:

```bash
python -m experimental.studio_server --checkpoint caminho/checkpoint.pt --gpu-mode one --gpu-index 0
```

Abra `http://127.0.0.1:8765/`. Para encerrar, Ctrl+C. Saídas em `experimental/outputs-ai/<run_id>/`.

## Primeiro teste do pipeline

O smoke test abaixo cria um checkpoint do zero com exemplos sintéticos pequenos. Ele é apenas para testar a ligação com o modelo — o checkpoint de 12 passos falhou em gerar saídas úteis na avaliação real. Portanto, não espere um jogo, uma capa ou um anúncio válidos com esse checkpoint:

```bash
cd training
python synthetic_smoke.py --workspace runs/studio-smoke
cd ..
python -m experimental.studio_server --checkpoint training/runs/studio-smoke/apollo-run/checkpoint.pt
```

O checkpoint de smoke tem 12 passos e **não é considerado capaz de criar jogos, imagens ou vídeos**. Ele serve para provar que o Studio carrega o formato de checkpoint correto e chama o modelo; é normal que as etapas falhem por texto vazio, repetitivo ou malformado. Para produção criativa, será necessário um treino substancial e avaliação independente com dados revisados. Não há conjunto de treino multimodal aprovado neste PR.

## Segurança e verificação

- O Studio não executa o HTML/JavaScript gerado. O agente de programação tem varredura estática restrita; com Node, `--check` verifica apenas sintaxe. O HTML é entregue como download para revisão, não aberto automaticamente.
- O SVG passa por XML parser e allowlist de elementos/atributos; referências externas e executáveis são bloqueadas.
- O código não deve ser rodado sem isolamento descartável adequado. O Studio não fornece sandbox de execução de código ou quota de recursos.
- O vídeo é a renderização local do storyboard criado pela Apollo. Isso comprova o caminho modelo → storyboard → renderizador, não uma capacidade de geração de vídeo por rede neural.
- A validação de formato não prova correção, qualidade artística ou jogabilidade.

## Estados que a interface mostra

- `model_output_received`: a chamada local retornou texto bruto.
- `generated_syntax_valid`: HTML/JS passou as verificações estáticas e sintáticas.
- `generated_validated_svg`: SVG foi aceito pela allowlist.
- `storyboard_generated`: o modelo escreveu JSON válido.
- `video_rendered_from_model_storyboard`: FFmpeg codificou as cenas do storyboard.
- `model_or_validation_failed`: o texto do modelo não passou ou o modelo não produziu resposta útil.

Uma etapa sem saída válida fica sem artefato. Não há template, preenchimento por regras ou fallback silencioso.


## Evidência real obtida
Em 30/12/2026 a CI chamou os três papéis usando o checkpoint Apollo da própria execução (7.064 parâmetros, 12 passos, CPU). Programação: 512 tokens, saída inválida; imagem: 384 tokens, saída repetitiva; vídeo: 256 tokens, saída repetitiva. As três respostas foram marcadas como não úteis e **nenhum artefato criativo foi criado**. Isso é falha explícita, não fallback. O artifact `apollo-studio-ai-trace` preserva prompt, texto bruto, métricas e estado de cada agente.


## Treino real do Studio e tentativa Flappy

O treino de CI e o script `experimental/studio_training_run.py` usam seis arquivos de currículo original AI-assisted (três papéis no treino e três projetos diferentes na validação), sem cópia de fontes externas. O currículo está em `training/studio_curriculum/`, com licença MIT selecionada para estes exemplos; o manifesto marca `human_reviewed=false` e registra commit Git fixado, hashes da licença e dos arquivos e varredura heurística de privacidade. Isso não finge uma revisão humana independente nem uma revisão jurídica. O heldout Flappy fica em `training/evaluation/studio_tasks.jsonl` e é excluído do treino e validação.

Execute do computador com checkout limpo:

```bash
REVISION="$(git rev-parse HEAD)"
python -m experimental.studio_training_run --revision "$REVISION" --workspace training/runs/studio-flappy --first-steps 1200 --extra-steps 800
```

A primeira rodada usou context 256 e mostrou que os prompts dos agentes precisavam de 260–265 tokens; o modelo não gerou conteúdo válido. A rodada adaptativa usa context 512, width 64, 2 layers, 4 heads, batch 4, LR 3e-4 e inicialização aleatória. A avaliação de programação é executada após a primeira fase e novamente após a retomada final. Se a primeira tentativa do pedido heldout não validar os três resultados, retoma o mesmo checkpoint por mais passos e tenta novamente. Não há inferência externa. O pacote `apollo-studio-flappy-training.zip` preserva checkpoint, tokenizer, datasets, manifests, métricas de validação, outputs brutos, IDs dos tokens, traces e artefatos criados.

O HTML/JS gerado não é executado. O verificador estático não é sandbox; para execução futura seria necessário isolamento descartável separado. O renderer local do anúncio ainda desenha primitivas 2D predefinidas a partir das escolhas de texto/paleta/formas/movimento escritas pelo modelo; não existe modelo neural de vídeo.


## Resultado concreto do treino e da geração (30/12/2026)

- Treino do zero: 1.200 passos + retomada de 800, total 2.000; CPU; 165.632 parâmetros únicos; width 64; 2 layers; 4 heads; context 512; nenhum peso pré-treinado; nenhuma API externa.
- Dados: 3 documentos/3 projetos de treino (29.972 bytes) e 3 documentos/3 projetos diferentes de validação (10.334 bytes). Currículo original AI-assisted, MIT selecionado para esses arquivos, `human_reviewed`=false; nenhuma fonte de terceiros usada. Cada arquivo e a licença tiveram hash verificado contra o commit fixado.
- Validação independente final: 5.488 tokens, mean loss 2,0257, perplexity 7,5813. Na primeira fase, perplexity 13,7101. É ajuste de próximo token, não benchmark de criação.
- Tarefas inéditas de programação: 5/5 respostas não vazias; 0/5 blocos Python sintaticamente válidos; 0 testes funcionais, por não haver sandbox.
- Flappy integrado: tentativas nos passos 1.200 e 2.000. Os prompts couberam no contexto 512. Programação: HTML inválido; capa: nenhum SVG completo; vídeo: JSON malformado. Resultado: 0/3 artefatos. Não houve game.html, cover.svg, storyboard.json ou ad.mp4 válido.
- Nenhum código gerado foi executado. O HTML scanner não é sandbox. Não houve renderização de vídeo, porque nenhum storyboard passou no parser.

O checkpoint está em training/apollo-studio-model/checkpoint.pt dentro do pacote e o tokenizer em training/apollo-studio-model/tokenizer.json. O relatório e os traces incluem texto bruto e IDs exatos dos tokens. As falhas anteriores à correção de observabilidade têm uma lista `tools` vazia; os erros indicam os gates chamados. O código atual registra explicitamente as ferramentas/gates tentados e tem um teste novo para a saída malformada.

## Recuperar uma avaliação sem repetir o treinamento

A execução de 1.600 passos publicou `best_checkpoint.pt` e `checkpoint.pt`, mas o runner parou depois do treino ao tentar ler tarefas criativas pelo esquema de tarefas de programação. O treinamento não precisa ser repetido.

O workflow `.github/workflows/testes.yml` agora possui um caminho `studio-evaluation` separado. Ele baixa o artefato do Actions de origem, faz checkout do commit exato que criou o corpus, reconstrói os manifests e validações, compara best/latest e então executa baseline + refinamento das tarefas criativas. O refinamento recebe a saída real anterior do mesmo agente.

Disparo automático na branch experimental: mensagem de commit contendo `[evaluate-studio]`. Esse caminho não satisfaz o gatilho `[train-studio]`. Também pode ser chamado por `workflow_dispatch` com `operation=evaluate_existing`, `source_run_id` e `source_revision`.

Nenhum código HTML/JS gerado é executado. Os relatórios mantêm validade de formato, pistas estáticas, funcionalidade e qualidade em campos separados.


## Revisão de orçamento do contexto Studio — 31/12/2026
O Studio agora separa o orçamento de entrada do orçamento de saída, usando o contexto declarado no checkpoint carregado:
- O texto de sistema, o pedido completo e, em refinamento, a saída anterior integral são tokenizados juntos.
- A tarefa do usuário não é mais encurtada silenciosamente. Se o prompt mais a reserva mínima por agente não couber, a etapa falha e registra o erro; a saída anterior não é cortada.
- A geração recebe `min(limite_preferido_do_papel, contexto_do_checkpoint - tokens_do_prompt)`. A soma do prompt completo e do máximo efetivo de geração nunca ultrapassa o contexto do modelo.
- Reservas mínimas atuais: programação 48 tokens, arte SVG 48 e storyboard 40. Os limites preferidos por papel são programação 640, SVG 320 e storyboard 320 tokens; **não são enviados como `max_new_tokens` quando não cabem**. O trace registra limite solicitado, limite efetivo, tokens do prompt, tokens disponíveis e se qualquer corte aconteceu.
- Não há geração em partes/continuação de código. Ela foi deliberadamente adiada: continuar um HTML/SVG/JSON entre blocos exige reintroduzir uma especificação concisa e manter a estrutura sintática; concatenar trechos por posição pode corromper o documento ou remover decisões já tomadas. Se a resposta não couber no espaço restante, o resultado pode ser incompleto e deve falhar na validação. Não aumentamos o contexto do fixture de teste.
- O teste de integração usa contexto 512, mede os bytes emitidos pelo tokenizer de teste e agora faz o modelo falso respeitar `max_new_tokens`; não devolve mais um HTML/SVG/JSON inteiro quando a quota simulada teria truncado a saída. Isso prova o contrato de orçamento, não capacidade criativa do checkpoint.
- O limite é conservador: durante a geração o modelo mantém o prompt completo na janela em todas as etapas, sem depender de janela deslizante que gradualmente expulse as instruções. Projetos grandes como um jogo 3D completo ainda podem precisar de decomposição explícita em partes, que não está implementada.

A saída de artefatos no E2E usa fixtures curtas para verificar roteamento, validação, persistência e URLs. Esses arquivos de teste são exemplos fixos de harness, não resultados da Apollo treinada e não são contados como prova de criação.


O job do piloto SFT v5 é liberado somente depois de a suíte completa, incluindo estes testes de contexto 512 e o E2E local, passar. Ele permanece limitado a 120 passos e à tarefa inédita Jardim Aurora; Flappy continua adiado.
