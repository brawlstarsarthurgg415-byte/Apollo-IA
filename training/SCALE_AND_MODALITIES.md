

## Resultado da primeira rodada de aprendizado real — 30/12/2026

O runner CPU público treinou um modelo iniciado do zero por 1.200 + 800 passos, totalizando 2.000, com 165.632 parâmetros únicos, width 64, 2 camadas, 4 cabeças e contexto 512. Não foram usados pesos pré-treinados, inferência externa ou GPU paga.

Os seis documentos AI-assisted first-party foram separados em treino (3 documentos, 3 projetos, 29.972 bytes) e validação (3 documentos, 3 projetos diferentes, 10.334 bytes); o heldout Flappy ficou fora de ambos. Os manifestos e hashes da licença MIT conferiram; `human_reviewed`=false.

A perplexidade independente caiu de 13,71 para 7,58, mas isso não equivale a habilidade criativa. Em cinco tarefas inéditas de programação houve 5 respostas textuais, 0 blocos Python sintaticamente válidos e nenhum teste funcional. Nos dois pedidos Flappy (passos 1.200 e 2.000), os prompts couberam no contexto, mas HTML, SVG e JSON continuaram malformados: 0/3 artefatos válidos e nenhum anúncio renderizado. Nenhum código foi executado.

O pacote inclui o checkpoint, tokenizer, fontes/manifests, métricas, tarefas inéditas, traces e respostas brutas. A próxima necessidade é um corpus muito mais amplo e variado e avaliação repetida; não há evidência de que aumentar parâmetros sozinho resolva essa falha.


## Treino aplicado ao Apollo Studio

A primeira rodada de 2.000 passos com contexto 256 reduziu loss, mas todas as saídas Flappy falharam: dois prompts excederam o contexto, a capa ficou corrompida e nenhuma das cinco tarefas de programação passou na sintaxe. A rodada adaptativa usa contexto 512; esse ajuste corrige o overflow do prompt, não garante competência. Existe um currículo first-party AI-assisted MIT em `training/studio_curriculum/`, sem conteúdo copiado de terceiros, com treino, validação independente e um heldout Flappy separado. O preparador verifica hashes, licença MIT, commit de origem e varredura heurística de segredos/PII; os manifestos identificam a autoria AI-assisted, fixam o commit e os hashes e deixam claro `human_reviewed=false`. O treino usa pesos aleatórios e pode ser repetido com `python -m experimental.studio_training_run`. Os resultados de geração são auditados em traces; perda baixa nunca é tratada como prova de programação ou criação visual.
# Escala do modelo próprio e modalidades

## Política de escala
Todos os pesos começam aleatórios. Não usar pesos pré-treinados, checkpoints externos ou APIs de inferência. Aumentar escala só com dados revisados, testes independentes, throughput medido, estabilidade e orçamento aprovado. Parâmetros não provam qualidade.

## Etapas
1. Modelo minúsculo para validar arquitetura, tokenizer e pipeline.
2. 1M–10M parâmetros com corpus licenciado e split por projeto independente.
3. Dezenas/centenas de milhões apenas após avaliar qualidade de código, estabilidade e consumo.
4. Bilhões e finalmente 10B apenas em infraestrutura especializada e após decisão explícita de orçamento.

## Meta de 10B: ordem de grandeza
Uma referência compute-optimal do estudo Chinchilla usa aproximadamente 20 tokens por parâmetro e FLOPs de treino da ordem de 6 × parâmetros × tokens. Para 10B isso dá aproximadamente 200B tokens e 1,2 × 10^22 FLOPs. É uma regra histórica de planejamento, não uma lei universal nem garantia de qualidade.

Memória mínima apenas para pesos: FP32 ~40 GB; BF16/FP16 ~20 GB; 8-bit ~10 GB, com efeitos de quantização.

Treinar com AdamW requer muito mais que os pesos: gradientes, estados do otimizador, ativações, buffers e checkpoints. Uma referência aproximada para os estados do modelo em treino misto pode chegar a ~16 bytes por parâmetro (~160 GB para 10B), antes das ativações e memória de trabalho. Sharding, sequência, batch, recomputação e precisão alteram esse número. Não cabe no Galaxy S23+.

**GPU a investigar:** GPUs de datacenter de 80 GB com interconexão rápida, em cluster multi-GPU. Quatro a oito placas H100 de 80 GB são somente um cenário de planejamento para avaliação técnica; não garantem capacidade sem sharding, perfil de memória, throughput e benchmark.

## Tempo e custo (não contratados)
A duração do treino deve ser calculada como FLOPs totais divididos pela taxa sustentada medida do cluster. Ainda não existe medição de tokens/s da Apollo em H100, portanto não vou inventar dias de treino. A taxa real depende de modelo, precisão, sequência, batch, rede, checkpointing, kernel e utilização.

Referência pública do Runpod consultada em 25/12/2026: H100 PCIe 80 GB a US$2,89/GPU-h e H100 SXM 80 GB a US$4,39/GPU-h. Isso implica:
- 4× H100 PCIe: ~US$11,56/h; 24h ~US$277,44; 100h ~US$1.156.
- 8× H100 SXM: ~US$35,12/h; 24h ~US$842,88; 100h ~US$3.512.

Valores ilustrativos multiplicando a taxa publicada pelo número de GPUs e horas; antes de armazenamento, tráfego, impostos, disponibilidade e configuração de cluster. Não representam a duração de um treino, não são uma cotação e não autorizam compra. Custo total futuro = horas medidas × GPUs × taxa vigente + armazenamento, rede e tributos. Nenhum recurso pago foi iniciado.

## Opções gratuitas para experimentos menores
- Kaggle pode disponibilizar GPU gratuita sujeita à fila, quota e configuração efetiva da conta/sessão. O hardware específico e a quantidade de placas variam; não assuma uma Tesla P100 nem duas GPUs. O notebook detecta os dispositivos realmente expostos em cada sessão. É útil para smoke tests e modelos pequenos; não é infraestrutura comprovada para treinar 10B.
- Colab gratuito oferece GPU sujeita a disponibilidade, mas restringe fortemente recursos caros; limites são dinâmicos e não publicados, e sessões gratuitas podem durar até 12 horas conforme disponibilidade/uso. Não equivale a worker persistente nem a GPU garantida.
- Android/Termux é o ambiente principal para CLI e controle, não para treino 10B. O telefone não tem memória, energia, refrigeração ou GPU de datacenter.

Antes de usar Kaggle ou Colab, o usuário deve iniciar a própria sessão, ler os termos e manter dados privados/segredos fora do notebook. Não criar contas, contornar cotas ou automatizar sessões para manter compute ativo.

## Capacidades multimodais
Um Transformer de texto não gera automaticamente imagem, vídeo ou malha 3D.
- Imagem/pintura: modelo visual próprio (difusão/autorregressivo), encoder/decoder, dados licenciados e métricas visuais.
- Vídeo/edição: arquitetura temporal, vídeo/áudio autorizado, armazenamento, decodificação e avaliação temporal.
- 3D: representação geométrica própria (malha, voxels, splats ou implícita), corpus licenciado, topologia/UV/rig e métricas geométricas.
- Voz/áudio: modelo de áudio próprio e dados licenciados/consentidos.

O Apollo Studio experimental agora conecta três papéis ao mesmo checkpoint de texto ApolloLM:
- Programação: o modelo pode escrever HTML/JavaScript WebGL; o Studio só faz análise estática/sintática e entrega o arquivo para revisão. Não executa o código nem fornece sandbox, portanto jogabilidade não foi comprovada.
- Imagem: o modelo pode escrever SVG como texto. O validador XML/allowlist verifica formato e referências; não existe encoder visual, difusão ou outro modelo neural de imagem. A capacidade real depende do texto útil que o checkpoint conseguir produzir.
- Vídeo: o modelo pode escrever um storyboard JSON; Pillow/FFmpeg podem renderizar esse storyboard em MP4. O vídeo é desenhado/codificado por ferramenta local, não sintetizado por um modelo temporal. Se o modelo não escrever storyboard válido, nenhum vídeo é inventado.

Esses três papéis compartilham os mesmos pesos textuais; não são três modelos especializados. Nenhum modelo neural dedicado de imagem, vídeo ou 3D está implementado. Não há gerador de malha 3D ou editor temporal treinado. O estado atual é uma integração experimental de saídas textuais com validadores/renderizadores locais, não uma capacidade multimodal comprovada.

Inferência Android futura pode ser investigada com ExecuTorch AAR e XNNPACK em arm64-v8a, mas isso é runtime, não pesos: o modelo Apollo terá de ser exportado e validado por operadores, memória e qualidade antes de integrar.


## Evidência do primeiro Studio ligado ao modelo
O teste CI de 30/12/2026 chamou os três papéis com um checkpoint do próprio projeto (7.064 parâmetros, 12 passos). Ele gerou tokens, mas as saídas continham texto inválido ou repetitivo; programação, SVG e storyboard falharam na validação. Isso confirma integração de inferência, não competência. Nenhum jogo, imagem, storyboard ou vídeo utilizável foi criado por esse checkpoint.
