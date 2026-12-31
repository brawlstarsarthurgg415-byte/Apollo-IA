# Arquitetura-alvo da Apollo: principal, divisora e agentes

Este documento registra a visão e uma sequência de implementação. **Não descreve funcionalidades já prontas** e não fixa uma distribuição de parâmetros sem aprovação do responsável pelo projeto.

## Três partes lógicas

### 1. IA principal (conversa e visão da equipe)

Responsabilidades propostas:
- Conversar com o usuário com baixa latência.
- Manter um resumo compacto e atualizado do estado da equipe: tarefas, agentes responsáveis, estado, progresso, bloqueios, decisões e resultados.
- Responder sobre o trabalho em andamento sem precisar carregar todo o histórico de cada agente.
- Pedir esclarecimentos e aprovação humana para decisões relevantes.

A principal pode ser um modelo pequeno ou uma interface leve sobre um estado estruturado. Não deve inventar progresso: cada afirmação sobre tarefas precisa apontar para eventos ou resultados registrados.

### 2. IA divisora (planejamento e despacho)

Responsabilidades propostas:
- Interpretar o pedido e produzir tarefas pequenas, verificáveis e com critérios de aceite.
- Identificar especialidade, dependências, prioridade, riscos e recursos necessários.
- Distribuir tarefas elegíveis, limitar concorrência e replanejar quando houver falhas.
- Consolidar resultados e solicitar aprovação quando uma tarefa exceder as permissões.

O primeiro protótipo pode usar regras determinísticas e um esquema explícito de tarefas. Isso deve ser rotulado como orquestração heurística, não como um modelo divisor inteligente.

### 3. Agentes executores (trabalho especializado)

Especialidades futuras incluem programação, testes, revisão, pesquisa autorizada, modelagem 3D, pintura, imagens e vídeo. Cada agente precisa de:
- Um modelo/capacidade real ou uma ferramenta executora identificada.
- Entrada de tarefa, limites e critérios de aceite.
- Workspace e permissões isolados.
- Eventos de progresso, logs e artefatos de saída.
- Resultado verificável, estado final e motivo de bloqueio/falha.

Um perfil cadastrado, uma vaga na equipe ou um papel no catálogo **não é um agente de IA funcional**. Até haver inferência e execução reais integradas, a contagem de agentes funcionais deve permanecer zero.

## Contrato de comunicação sugerido

Cada tarefa deve carregar task_id, parent_task_id, goal, specialty, inputs, acceptance_criteria, dependencies, resource_budget, permissions e status.

Eventos padronizados:
- task.accepted
- task.started
- task.progress (etapa atual, evidência e timestamp; percentual opcional)
- task.blocked (motivo e dependência)
- task.artifact (caminho, tipo e hash)
- task.completed (critérios verificados)
- task.failed / task.cancelled

A IA principal consome um resumo derivado desses eventos. O agente não deve declarar sucesso sem anexar evidência de conclusão.

## Crescimento por etapas

1. **Fundação:** definir os contratos de tarefa/evento, persistência, estados, aprovação humana e painel de progresso. Sem execução autônoma.
2. **Primeiro fluxo real:** conectar um modelo Apollo pequeno à conversa principal; medir latência e qualidade. Criar um executor de programação restrito a uma tarefa por vez, com testes e workspace descartável.
3. **Divisão supervisionada:** implementar a divisora, inicialmente com regras + validação de esquema; depois avaliar um modelo próprio para decomposição. O usuário aprova o plano antes da execução.
4. **Especialidades:** adicionar uma capacidade de cada vez (por exemplo, testes, depois geração visual), somente quando houver runtime, modelo/ferramenta, dados e avaliação adequados.
5. **Paralelismo:** fila limitada, isolamento, cancelamento, timeout, recuperação e controle de contenção. Começar com poucos trabalhos simultâneos e medir.
6. **Escala:** aumentar o limite gradualmente com base em benchmarks, nunca apenas por cadastro. Cem agentes ativos é um teto-alvo de arquitetura, não uma promessa de execução simultânea. Até 200 perfis cadastrados ou aguardando também é meta futura de catálogo/fila; perfis não contam como agentes funcionais e ambos os limites dependem de benchmarks de recursos e isolamento.

## Orçamento global de parâmetros

A meta informada é **até 10 bilhões de parâmetros únicos no total da Apollo ativada**: principal + divisora + todos os agentes. Não significa 10B por agente.

Não há alocação definida neste documento. Antes de escolher tamanhos, medir alternativas e submeter a divisão para aprovação.

O teto local de **20.000.000 de parâmetros únicos é por instância/modelo Apollo**. A validação de `ApolloConfig` e `ApolloLM` limita cada modelo individualmente; ela não implementa a soma de principal + divisora + agentes nem o orçamento global de 10B. O inventário combinado descrito acima permanece um controle arquitetural futuro e precisa deduplicar os mesmos pesos/checkpoints compartilhados entre componentes. Se vários papéis usam o mesmo backbone/pesos, contar esses parâmetros uma única vez no total. Adaptadores ou cabeças adicionais devem ser contabilizados separadamente, e pesos distintos devem ser somados.

Um inventário futuro deve informar:
- Identificador do componente e checkpoint/hash.
- Número de parâmetros únicos próprios.
- Pesos compartilhados e seus IDs de armazenamento (sem duplicar a contagem).
- Parâmetros adicionais de adaptadores/cabeças.
- Total global deduplicado e precisão de armazenamento.

## Parâmetros não são memória nem processamento

Manter relatórios separados:
- **Parâmetros:** quantidade de valores treináveis/armazenados.
- **Memória:** pesos residentes, cache KV por conversa, ativações, gradientes, estados do otimizador, buffers, workspaces e memória do runtime.
- **Processamento:** tokens/s, FLOPs, latência, largura de banda, concorrência e custo de sincronização.
- **Armazenamento/rede:** checkpoints, datasets, artefatos e transferência entre processos/dispositivos.

Dez bilhões de parâmetros podem exigir dezenas de GB só para pesos, dependendo da precisão. Treino exige muito mais memória por causa de gradientes, estados do otimizador e ativações. Cada conversa ou tarefa simultânea pode acrescentar cache e memória de trabalho. Compartilhar pesos reduz duplicação de armazenamento e memória de parâmetros, mas não elimina o custo de cache, ativações ou computação por requisição.

Não prometer 10B, 100 agentes simultâneos ou execução gratuita. Qualquer estimativa de capacidade deve ser medida no hardware efetivamente disponível, com limites de memória, temperatura, energia e custo explícitos.

## Estado atual e critérios de honestidade

A implementação existente possui CLI, perfis, fila e roteamento heurístico. Isso é infraestrutura inicial, não a arquitetura completa. A documentação do projeto atualmente registra zero agentes LLM funcionais e nenhum executor de produção. A primeira meta técnica é fechar um fluxo ponta a ponta pequeno e verificável antes de aumentar o número de agentes.
