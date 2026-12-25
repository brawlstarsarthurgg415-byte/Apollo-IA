# Apollo IA — plano por etapas

## Norte
Construir um assistente de programação com modelo próprio, inicializado e treinado do zero. Não usar pesos prontos nem APIs de inferência de terceiros. A meta é ampliar linguagens gradualmente, com testes por linguagem e sem prometer cobertura universal.

## Estado desta PR
- [x] Corrigir treino/validação para exigir conjuntos separados e independentes.
- [x] Checkpoints retomáveis com fingerprint dos dois conjuntos.
- [x] Testes reais de PyTorch: forward, máscara causal, gradientes, checkpoint e avaliação.
- [x] Coletor conservador de arquivos públicos, com allowlist, licença revisada, robots, rate limit e varredura de marcadores de segredo/dados pessoais.
- [x] Revisão humana individual antes de mover arquivo da caixa de entrada para treino ou validação.
- [x] CLI de terminal própria, setup local/servidor, estado persistente e limites configuráveis.
- [x] Orquestrador com limite explícito de concorrência, telemetria de tarefas e consolidação.
- [x] Documentar diferença entre tarefas coordenadas e agentes de IA reais.
- [ ] Criar corpus real, licenciado e revisado; nenhum dado externo é incluído nesta PR.
- [ ] Treinar um modelo útil em escala, medir benchmarks de programação e comparar linguagens.
- [ ] Implementar inferência própria e conectar a conversa a um checkpoint validado.
- [ ] Implementar executor isolado, permissões granulares e revisão de diffs antes de habilitar ferramentas.
- [ ] Implementar worker persistente supervisionado e recuperação após reinício/indisponibilidade.

## Fases seguintes
1. **Dados:** selecionar projetos e arquivos com licença, atribuição e origem confirmadas; manter projeto inteiro em apenas um split; revisão manual dos dados coletados.
2. **Treino:** validar baseline e recursos, treinar primeiro em CPU/GPU disponível, guardar checkpoint e logs fora do Git.
3. **Avaliação:** loss/perplexity em validação independente e benchmarks próprios com testes executáveis; revisão humana e segurança.
4. **Inferência:** serviço local ou servidor configurado pelo usuário; nenhuma API de inferência terceirizada.
5. **Agentes e ferramentas:** somente depois de modelo e sandbox verificados; permissões específicas, diff, confirmação e auditoria.
6. **Persistência:** serviço supervisionado com limites reais, watchdog, checkpoint e parada segura; não prometer disponibilidade contínua.

## Ambientes
- **Termux:** interface Python pode funcionar se Python estiver disponível; PyTorch em Android ARM64 pode não ter wheel compatível e o aparelho pode encerrar processos/suspender execução. Não presumir namespaces, Docker, bubblewrap ou sandbox funcional.
- **Servidor/nuvem própria:** requer acesso SSH/configuração pelo usuário, Python/PyTorch compatíveis, RAM/CPU/GPU e armazenamento; disponibilidade, preço e quotas dependem do provedor. Não provisionar nem contratar automaticamente.
- **Kaggle/Colab:** úteis para experimento manual, mas GPU, cotas e tempo de sessão não são garantidos. Sessões não equivalem a worker persistente.

Nenhuma conta, instância paga, deploy ou serviço foi criado nesta etapa.
