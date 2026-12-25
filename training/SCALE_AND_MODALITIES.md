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

GPUs: 10B exige várias GPUs de datacenter com memória agregada alta e interconexão rápida; 4–8 placas de classe 80 GB são uma plataforma de planejamento para investigar, não recomendação garantida. Medir uso máximo e throughput no modelo menor vem antes.

Tempo: duração ideal seria 1,2 × 10^22 FLOPs dividido pela taxa efetiva sustentada do cluster. Não temos medida de tokens/s/FLOPs na infraestrutura do usuário, então não há duração ou preço confiável. Custo total = horas de GPU × quantidade × preço/hora + armazenamento, tráfego e impostos. Nenhum treino 10B ou gasto foi iniciado.

## Capacidades multimodais
Um Transformer de texto não gera automaticamente imagem, vídeo ou malha 3D.
- Imagem/pintura: modelo visual próprio (difusão/autorregressivo), encoder/decoder, dados licenciados e métricas visuais.
- Vídeo/edição: arquitetura temporal, vídeo/áudio autorizado, armazenamento, decodificação e avaliação temporal.
- 3D: representação geométrica própria (malha, voxels, splats ou implícita), corpus licenciado, topologia/UV/rig e métricas geométricas.
- Voz/áudio: modelo de áudio próprio e dados licenciados/consentidos.

Nenhum gerador visual, vídeo ou 3D está implementado. Esses papéis são organizacionais.
