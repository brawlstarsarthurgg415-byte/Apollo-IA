# Apollo IA — desenvolvimento por etapas

## Objetivo
Construir um assistente de programação com modelo próprio, pesos aleatórios e treino do zero. Android/Termux é a plataforma de controle prioritária; servidor configurado pelo usuário é complementar. Sem pesos pré-treinados e sem APIs de inferência de terceiros.

## O que existe nesta branch
- [x] Decoder Transformer causal pequeno e tokenizer byte-BPE próprios.
- [x] Treino PyTorch com checkpoint/retomada e validação em split independente.
- [x] Manifests obrigatórios por arquivo, hash SHA-256 e filtro heurístico de quase-duplicatas.
- [x] Coletor público opt-in para arquivo de código individual, quarentena e revisão humana antes do treino.
- [x] CLI Apollo // Orbit em Python padrão para Termux, com instalador Android sem PyTorch.
- [x] Perfil local editável do agente chefe (nome, tratamento, tom e instruções).
- [x] Catálogo extensível, até 200 perfis, 250 papéis e concorrência configurável até 100.
- [x] Planos por regra, aprovação explícita, fila e dependências; execução permanece bloqueada.
- [x] Testes reais PyTorch, Worker, CLI Android, instalador, concorrência e dados.
- [ ] Validar instalação e UX diretamente no Galaxy S23+ com Termux (ainda não testado no aparelho).
- [ ] Treinar com corpus real, licenciado, revisado e grande.
- [ ] Implementar inferência própria Android e conectar ao agente chefe.
- [ ] Fazer benchmark independente por linguagem (Kotlin, Java, Flutter/Dart, React Native/TypeScript, Python etc.).
- [ ] Implementar executores/sandbox realmente isolados por ambiente; ferramentas continuam desativadas.
- [x] MVP de worker POSIX local para um treino por vez, em processo separado, com status, log, pausa/continuação, parada e retomada por checkpoint (sem garantia de serviço permanente no Android).

## Limites explícitos
- Agentes de IA funcionais: **0**. Perfis/slots e filas não são agentes inteligentes.
- O chefe ainda não conversa como LLM; roteamento de planos é heurística de palavras-chave.
- Os planos aprovados entram na fila, mas não executam nem criam arquivos.
- Ferramentas de leitura/escrita, comandos, rede genérica e Git estão desativadas. O Gate de aprovação é protótipo, não segurança.
- O modo /persist da sessão armazena estado; separadamente, /train tem um worker POSIX MVP que inicia um processo filho local. Isso não é daemon Android nem garante sobrevivência à suspensão, encerramento ou reinicialização do aparelho.
- Termux CLI usa biblioteca padrão Python. PyTorch no Android ARM64 não está confirmado.
- O teto de 100 não representa capacidade do telefone; limite prático depende de CPU/RAM/energia/temperatura.

## Sequência de evolução
1. Validar Termux e manter a CLI de baixo consumo.
2. Obter corpus revisado e reproduzível, com licença/proveniência por arquivo e splits por projeto.
3. Treinar modelos pequenos e medir qualidade de código com testes inéditos por linguagem.
4. Exportar e avaliar inferência própria no Android (ExecuTorch/XNNPACK é uma rota candidata, ainda não integrada).
5. Criar agente chefe LLM e só então ativar colaboração real entre agentes.
6. Implementar ferramentas em executor isolado verificado, com escopo mínimo, diffs, aprovação por ação e logs.
7. Escalar parâmetros e modalidades (imagem, vídeo, 3D/áudio) somente após arquitetura própria, dados autorizados e benchmarks.

## Computação
Consulte `training/SCALE_AND_MODALITIES.md`. Kaggle/Colab são experimentos interativos com recursos/cotas variáveis, não workers permanentes. Treino 10B está fora do telefone e não será iniciado sem autorização.
Nenhuma conta, GPU paga, serviço, deploy ou gasto foi iniciado.

## Aprendizado supervisionado — estado honesto

- [x] Modelo decoder próprio e tokenizer byte-BPE treináveis desde pesos aleatórios, sem pesos pré-treinados ou API de inferência terceirizada.
- [x] Memória local de recuperação, adicionada/removida explicitamente, separada dos pesos e sem captura automática do chat.
- [x] Fila separada de exemplos ensinados: origem, autoria e licença obrigatórias; edição enquanto pendente; aprovação explícita; exclusão; exportação manual para um único split.
- [x] Validação estrita de manifesto, hash, split, licença, autoria revisada e origem; recuperação conservadora de arquivos órfãos, sem aprovação silenciosa.
- [x] Checkpoints/retomada e validação independente já fazem parte do treino experimental.
- [x] Retomada estrita por padrão e opção explícita `--resume-data-policy update` para continuar pesos/optimizer com uma nova revisão de datasets aprovados, preservando uma cópia anterior do checkpoint.

- [x] Worker MVP de treinamento em background: processo filho com limite de threads, um treino ativo, log/estado persistentes, pausa/continuação/parada e retomada do último checkpoint. Ainda não é daemon Android e depende de POSIX/process groups.
- [ ] Registro automático de resultados/versionamento integrado, promoção após benchmark funcional independente e rollback automático baseado em regressão/esquecimento.
- [ ] Benchmark funcional com execução apenas em sandbox descartável comprovadamente isolada. Nenhum código gerado é executado atualmente.

Memória é contexto recuperado; não altera pesos. A fila de exemplos não usa conversas automaticamente. Um item precisa ser revisado, aprovado e exportado explicitamente antes de poder integrar um dataset. Não use conteúdo cuja autoria/licença/origem não possa ser confirmada; o scanner de segredos é heurístico e não substitui revisão humana.

O teto de 10B refere-se ao total combinado de parâmetros únicos ativos, contando pesos compartilhados apenas uma vez. Até 100 agentes ativos e 200 perfis aguardando/cadastrados continuam metas sujeitas a CPU, RAM/VRAM, armazenamento, energia e isolamento disponíveis. A IA divisora continua heurística, e perfis não equivalem a agentes LLM funcionais.
