# Arquitetura multiagente e permissões

Esta fase define o contrato, não habilita execução de comandos, edição de arquivos ou acesso a contas.

## Orquestração
O orquestrador divide objetivo em tarefas com entradas/saídas explícitas. Papéis previstos: planejador, pesquisador, implementador, revisor e testador. Agentes reportam queued/running/blocked/completed/failed e entregam artefatos ao orquestrador. O orquestrador detecta conflitos e apresenta o plano/diff antes de agir.

## Limites
Concorrência padrão 2; máximo configurável 20. São tarefas lógicas, não 20 GPUs nem modelos independentes. Limitar contexto/tokens, CPU, RAM/VRAM, tempo, tamanho de saída, processos e armazenamento. Sem modelo Apollo treinado/carregado, agentes ficam indisponíveis e não simulam inteligência.

## Executor futuro
- Executor em container/VM descartável, não-root, sem socket Docker, sem montagem do host e sem acesso a segredos.
- Rede negada por padrão; allowlist e aprovação separada por destino.
- Limites duros de CPU, RAM, disco, processos, tempo e saída; destruir ambiente após uso.
- Leitura de arquivos exige seleção/aprovação de escopo; escrita, execução, push, deploy, ações externas, operações destrutivas e custos exigem confirmação explícita com resumo dos efeitos.
- Segredos nunca são enviados a agentes, prompts, logs ou ao código executado.
- Nunca executar comandos arbitrários dentro do Worker web ou diretamente no celular do usuário.
