# Decisões técnicas — Apollo IA

## Modelo próprio
O protótipo é um decoder Transformer causal em PyTorch com pesos aleatórios e tokenizer byte-BPE do projeto. Não carrega pesos pré-treinados e não chama APIs de inferência externas. A configuração padrão é pequena; não representa um modelo de programação capaz. O Worker web serve a interface e autenticação, não hospeda o treino nem a inferência do Transformer.

## Dados: entrada não significa autorização para treino
`training/data/sources.jsonl` registra origem, URL, revisão, licença SPDX, atribuição e aprovações humanas para termos, robots, privacidade e licença. `prepare_data.py collect` baixa um arquivo específico, em host permitido, com HTTPS, robots.txt, limite de tamanho, rate limit e sem contornar CAPTCHA, login, paywall ou bloqueio. Não é crawler. A caixa `data/inbox/` é ignorada pelo Git.

O download apenas cria um item pendente. A pessoa revisa o conteúdo e escolhe explicitamente `train` ou `validation`; o processo calcula SHA-256, registra proveniência e verifica marcadores comuns de credenciais, e-mails e telefones. O scanner é heurístico e não garante anonimização: revisão humana continua obrigatória. Um projeto/source_id não pode aparecer nos dois splits. Não inserir conteúdo privado, segredos ou dados pessoais.

A lista SPDX aceita é conservadora, não um parecer jurídico. Confirmar os termos do repositório e do arquivo, preservar copyright/NOTICE/atribuição e cumprir condições de ShareAlike quando aplicável. Dados públicos não são automaticamente livres para treino. Não coletar de páginas que proíbam a coleta; se robots ou bloqueios não permitirem, parar.

## Validação e treino
Treino e validação são diretórios diferentes. Sem validação independente e suficiente, o treino termina com erro; não reaproveita trechos de treino. A separação deve ocorrer por projeto/fonte, não apenas por linhas aleatórias. Fingerprints dos dois conjuntos são armazenados no checkpoint e impedem retomada com dados diferentes. O tokenizer é aprendido somente no conjunto de treino.

Checkpoints guardam estado do modelo, otimizador, passo e RNG. O treino experimental testa a mecânica, não a competência. Loss e perplexity medem predição de tokens, não se o código compila, passa testes, é seguro ou funciona. Precisamos de benchmark independente por linguagem.

## CLI, ambientes e persistência
`python -m apollo.cli` oferece um terminal próprio. O setup registra a escolha Termux ou servidor configurado pelo usuário; não cria servidor, conta nem recurso de nuvem. Termux pode não ter wheel PyTorch adequado para Android ARM64 e não deve ser tratado como Linux com isolamento completo. Docker/Podman/bwrap detectado não é prova de sandbox.

Modo persistente guarda preferências, tarefas e checkpoints, com pausa/retomada/parada registradas e reabertura segura de tarefa interrompida como pausada. **Não existe worker autônomo contínuo nesta etapa.** Dormir o aparelho, matar o processo, reiniciar ou perder conectividade interrompe qualquer trabalho em andamento.

## Agentes e ferramentas
O orquestrador distribui tarefas assíncronas, limita concorrência, recebe progresso e consolida resultados. Sem um modelo Apollo carregado, há zero agentes de IA funcionais: tarefas podem ser coordenadas por runners de teste, mas isso não é raciocínio multiagente. Ferramentas de leitura/escrita/execução/rede/repositório estão desativadas. `ApprovalGate` é protótipo em memória, não mecanismo de segurança de produção. Nenhum comando arbitrário é executado.

Antes de ativar ferramentas reais: sandbox isolada descartável no ambiente confirmado, identidade de processo não-root, sem mount de host ou socket Docker, sem segredos, rede negada por padrão, allowlist, limites duros de CPU/RAM/disco/processos/tempo/saída, logs auditáveis e confirmação específica antes de ler, editar, executar ou acessar serviços. Exibir diff antes de gravar e confirmação final para destruir, publicar ou gastar.

## Próximos marcos
1. Corpus real aprovado e benchmark reproduzível.
2. Treino maior, com limite de recursos e medição de throughput/custo.
3. Inferência própria local/servidor e avaliação antes de ligar ao chat.
4. Sandbox testada por ambiente; ferramentas por escopo e aprovação.
5. Worker persistente supervisionado com checkpoints, watchdog e limites, sem promessa de 24/7.
