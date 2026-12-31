# Treinamento Apollo — experimento do zero

## Requisitos e limites
O treino requer Python 3.10+ e PyTorch compatível com o sistema: `python -m pip install -r requirements.txt`. CPU é suficiente para smoke tests, mas o treino útil depende de dados e computação muito maiores.

**Android/Termux:** a CLI não exige PyTorch. PyTorch em Android ARM64 não é presumido compatível; o pacote desktop não deve ser instalado às cegas. Execute o instalador na raiz do repositório: `bash termux-install.sh`. Ele instala somente Python via `pkg`, se necessário. Não instala container ou sandbox.

Não assuma que Docker, namespaces, bubblewrap ou isolamento de processos funcionam no Android. Nenhum executor de comandos/arquivos está habilitado no Termux.

## Divisão obrigatória e manifestos
Coloque exemplos de treino em `data/corpus/` e validação independente em `data/validation/`. Diretórios precisam ser distintos, não aninhados e conter textos UTF-8 suficientemente longos para o contexto escolhido.

**Todo arquivo de ambos os conjuntos precisa de uma linha correspondente em `manifest.jsonl`** com `source_id`, `project`, `split`, `license`, `attribution`, `url`, `revision`, `sha256`, `file` e `human_reviewed: true`. A licença precisa pertencer ao allowlist conservador Apollo. O treino recusa manifesto ausente, vazio, incompleto, hash divergente ou arquivos sem registro. Não use o mesmo conteúdo, `source_id` ou projeto entre treino e validação. O treino também sinaliza possíveis quase-duplicatas por SimHash; é um filtro heurístico, com falsos positivos e negativos, não garantia contra vazamento.

A coleta calcula o SHA-256 sobre os bytes recebidos, a revisão relê e confere exatamente esses mesmos bytes, e a promoção copia os bytes sem decodificar/regravar o arquivo. CRLF/LF não são intercambiáveis para a proveniência: alterar finais de linha depois da coleta causa rejeição.

O carregador recusa symlinks e abre arquivos relativamente a descritores de diretório com `O_NOFOLLOW`, comparando o inode aberto com a entrada inspecionada. Isso fecha a troca simples por symlink entre verificação e abertura. A implementação exige `O_NOFOLLOW`, `O_DIRECTORY` e suporte a `dir_fd`; quando ausentes, falha fechada. O suporte exato depende da build Python/Android e ainda não foi testado em Termux real. A triagem `risk_findings` é aplicada diretamente aos dois splits do treino e mostra apenas categorias, nunca valores; revisão humana continua obrigatória.

O tokenizer BPE é ajustado apenas no treino. Validação ausente/insuficiente nunca é substituída por amostras de treino.

## Comandos de treinamento
A partir de `training/`:

```bash
python train.py --data data/corpus --validation-data data/validation --steps 200 --batch-size 8 --context 128 --gpu-mode auto
python evaluate.py --data data/corpus --validation-data data/validation --checkpoint runs/apollo-small/checkpoint.pt --gpu-mode auto
python train.py --data data/corpus --validation-data data/validation --steps 200 --resume
```

A retomada adiciona os passos solicitados ao checkpoint, verifica os hashes SHA-256 dos bytes originais dos dois conjuntos e a arquitetura, e restaura também os estados AdamW (`step`, `exp_avg` e `exp_avg_sq`), o passo e o RNG. A política de LR padrão é `--resume-lr-policy checkpoint`: preserva a taxa salva no optimizer do checkpoint. Use `--resume-lr-policy requested` para aplicar explicitamente o valor passado em `--lr`. Se houver divergência, a CLI registra LR solicitada, LR do checkpoint, política e LR efetiva; o resumo e o checkpoint guardam os mesmos dados. Taxas divergentes entre grupos do optimizer são recusadas como ambíguas. A gravação cria arquivo temporário exclusivo com `O_EXCL|O_NOFOLLOW`, no mesmo diretório, verifica o destino e recusa mudanças inesperadas antes da substituição atômica. Nunca envie checkpoints, corpus ou segredos ao Git.

### GPU e precisão

- Preferência persistida da CLI: `/gpu auto [ÍNDICE]`, `/gpu one [ÍNDICE]`, `/gpu two [ÍNDICE]` ou `/gpu status`. Por exemplo, `/gpu one 1` seleciona somente a GPU 1; `/gpu two 1` torna a GPU 1 principal e acrescenta uma outra disponível. O índice padrão é 0. O modo e índice ficam em `~/.apollo/config.json`.
- Scripts `train.py`, `evaluate.py` e `generate.py` aceitam `--gpu-mode auto|one|two` e `--gpu-index N`; sem opções explícitas, usam as preferências salvas. No treino, `two` e `auto` usam `DataParallel` com a GPU escolhida primeiro e uma outra placa quando houver pelo menos duas e `batch-size >= 2`. A VRAM **não é somada automaticamente**.
- Se o índice não existir, o script não escolhe silenciosamente outra placa: informa o problema e usa CPU. Se houver só uma GPU, `two` informa o fallback e usa a placa disponível. Avaliação e geração de uma única sequência usam somente a GPU principal; duas GPUs não são usadas para dividir as camadas do modelo nessas operações.
- Geração autoregressiva de uma única sequência usa uma GPU. O paralelismo em duas GPUs não foi implementado para distribuir camadas/modelo na geração; `--gpu-mode two` avisa e usa uma GPU. O modo `--precision int8-weight-only` realmente substitui camadas `Linear` elegíveis por armazenamento `qweight` em `torch.int8` por canal; a execução faz dequantização para FP32 a cada cálculo em CPU e pode ficar mais lenta. A opção `int8-dynamic` foi removida: Apollo não implementa quantização dinâmica de ativações.
- Para comparar o modelo próprio FP32 e INT8 weight-only na mesma validação: `python benchmark_quantization.py --data data/corpus --validation-data data/validation --checkpoint runs/apollo-small/checkpoint.pt`. O JSON registra bytes serializados, tokens/s e loss/perplexity para ambos. A quantização cobre camadas `Linear` não compartilhadas; a embedding/head amarrada permanece FP32. Os pesos INT8 são desquantizados a FP32 em cada chamada porque o Transformer atual não aceita um módulo Linear quantizado do backend nas verificações internas; isso reduz armazenamento persistente, mas pode ser mais lento. A geração verifica o número de camadas convertidas e recusa continuar se nenhuma camada virar INT8, em vez de cair silenciosamente para FP32. O relatório mede bytes serializados, memória persistente de tensores, tokens/s e loss/perplexity. Não suponha ganho de velocidade/qualidade antes da medição.
- Gerar com INT8 na CPU: `python generate.py --checkpoint runs/apollo-small/checkpoint.pt --prompt "def soma(a, b):" --precision int8-weight-only`. O modo FP32 pode usar GPU: `--precision fp32 --gpu-mode auto`.

## Apollo // Orbit
`python -m apollo.cli` abre a CLI local. No primeiro uso interativo, Enter escolhe Termux se detectado. Preferências, perfis e fila ficam em `~/.apollo/` (ou `APOLLO_HOME`).

Comandos: `/profile name TEXTO`, `/profile calls TEXTO`, `/profile tone TEXTO`, `/profile instructions TEXTO`; `/roles`; `/role add ID descrição`; `/agent add PAPEL NOME --instructions TEXTO`; `/agents 1..100`; `/plan draft TAREFA`; `/plan approve ID`; `/plan reject ID`; `/team`; `/persist on 24h`; `/persist on indefinido`; `/persist off`.

Sem checkpoint carregado, a inferência fica inativa. Com um checkpoint próprio carregado, a conversa principal e um agente programming podem gerar propostas pelo mesmo objeto de modelo. O agente salva um artefato e eventos de progresso, mas não executa o código nem afirma que passou em testes; permanece aguardando revisão humana e validação isolada. A fila de planos continua bloqueada e perfis cadastrados não são agentes executores.


## Contexto curto da conversa
O contexto padrão do modelo é 128 tokens. O prompt do chat usa instruções essenciais compactas e a tarefa atual explícita. Quando o contexto fica cheio, a inferência remove primeiro todo o histórico (inclusive múltiplos turnos/marcadores repetidos) e depois o estado/resumo da equipe. Não remove instruções essenciais nem a tarefa atual em silêncio: se ainda não couber, informa os tokens necessários e o limite configurado. Instruções personalizadas longas também podem exceder um contexto pequeno; nesse caso, reduza o texto ou treine/configure um modelo com contexto maior.

## Testes e métricas
`python -m unittest discover -s tests -v` executa testes de tensores PyTorch, causalidade, gradientes, manifests, deduplicação heurística, checkpoint, avaliação, CLI e orquestração. O smoke training usa snippets sintéticos próprios; não é treinamento representativo e não demonstra habilidade de programação.

`runs/` é local e ignorado pelo Git. Loss e perplexity são métricas de modelagem de linguagem, não benchmarks de programação. Avaliar programação exige tarefas inéditas, compilação/testes funcionais por linguagem, revisão humana e medição de segurança.


## Smoke sintético CPU, sem custo de GPU

O workflow da branch `feat/apollo-web-v1` também executa uma experiência pequena com snippets sintéticos originais, inicialização aleatória, avaliação independente e retomada real do checkpoint. O script `python synthetic_smoke.py --workspace /tmp/apollo-synthetic-smoke` pode ser repetido localmente com PyTorch CPU. Ele não usa fontes de terceiros, pesos pré-treinados, APIs de inferência ou GPUs pagas. O pacote de execução contém checkpoint, tokenizer, manifesto e os dois splits sintéticos; esses arquivos são gerados fora do Git. Este smoke test valida o pipeline, não a capacidade de programar.

## Conversa principal e primeiro agente de programação (experimental)

A CLI continua Python padrão e não importa PyTorch até o carregamento explícito do modelo. Em ambiente Python/PyTorch compatível, inicie:

```bash
python -m apollo.cli
```

Comandos dentro da CLI:
- /model load CAMINHO_DO_CHECKPOINT (aceita o diretório com checkpoint.pt + tokenizer.json ou o arquivo checkpoint.pt)
- /model status
- /chat TEXTO
- /agent run programming "TAREFA"
- /team
- /model unload

A conversa principal e o agente programming compartilham a mesma instância do checkpoint; pesos compartilhados são contados uma única vez. O agente gera uma proposta em ~/.apollo/agent_runs/ID/proposal.md (ou $APOLLO_HOME/agent_runs/ID/) e persiste estado/eventos em run.json. Respostas úteis ficam awaiting_review_and_isolated_validation; ausência de texto útil é registrada como no_useful_response e falhas de runtime como generation_failed. Não há executor de código habilitado. A validação do texto aceita respostas curtas e snippets mínimos (por exemplo, `42` e `x=1`); rejeita texto vazio/branco, caracteres inválidos/não imprimíveis e padrões claramente repetitivos. A resposta vazia é registrada como `no_useful_response`, não como uma proposta aguardando revisão.

## Avaliação separada de código

evaluation/code_tasks.jsonl contém tarefas sintéticas originais num projeto separado dos fixtures de treino. Rode a partir de training/:

```bash
python evaluate_code_tasks.py --checkpoint runs/apollo-small/checkpoint.pt --tasks evaluation/code_tasks.jsonl --output runs/code-evaluation/results.json --gpu-mode auto
```

O avaliador grava as respostas e pode analisar sintaxe Python via ast.parse sem executar o candidato. Isso não prova comportamento funcional. functional_tests_run permanece zero até configurar e validar isolamento apropriado. Não foram incluídas tarefas reais de benchmark nem corpus externo.


## Revisão de inferência, checkpoint e avaliação
- O contexto descarta histórico primeiro e resumo da equipe depois. Instruções essenciais e tarefa atual não são cortadas em silêncio: se não couberem, a chamada é recusada com indicação para reduzir o pedido.
- Tokens estruturais que não representam texto são mascarados. Saída vazia ou somente espaços é relatada como ausência de resposta útil; isso não promete qualidade de um modelo ainda não treinado.
- O carregador compartilhado por chat, agente e generate.py mantém torch.load com weights_only=True e limita tamanho do checkpoint/tokenizer, dimensões da configuração, quantidade de tensores e tamanho do state_dict. Isso não é sandbox: arquivos desconhecidos ainda podem consumir memória excessiva durante a desserialização, antes das verificações do state_dict. Carregue somente artefatos de origem conhecida.
- O smoke CPU treina um checkpoint do zero por 8 passos, retoma por 4 e executa os comandos de carga, chat e agente com o checkpoint efetivo de passo 12. O artefato registra transcrição, dispositivo, passo, proposta e metadados. Isso verifica integração, não capacidade de programação.
- As cinco tarefas de evaluation/code_tasks.jsonl verificam texto gerado e sintaxe Python opcional via ast.parse; não verificam correção funcional. Código candidato não é executado. functional_tests_run permanece zero sem sandbox descartável comprovadamente isolada.

## Dados de avaliação e sobreposição
O conjunto público contém cinco tarefas sintéticas do projeto apollo-code-evaluation-v1. Atualmente não há corpus real de treino ou validação cadastrado: data/sources.jsonl está vazio e as pastas contêm apenas README. Portanto, não existe material futuro contra o qual comprovar ausência de vazamento. O treinamento compara os arquivos futuros de treino e validação com as cinco tarefas por texto exato e sobreposição de shingles, além de revisão semântica humana. A comparação textual é heurística: não garante ausência de vazamento semântico, de soluções equivalentes ou de paráfrases.

## Candidatos de corpus original — NÃO APROVADOS
Lista preliminar para revisão do titular, ainda sem autorização de treino:
- training/apollo/model.py e training/apollo/tokenizer.py — arquitetura e tokenizer próprios.
- training/apollo/inference.py e training/apollo/agent_runtime.py — inferência e agente local.
- training/apollo/cli.py e training/train.py — interface e treino.
- training/tests/ — testes e fixtures, sujeitos a revisão do conteúdo.

Antes de incluir qualquer arquivo, conferir autoria/titularidade, licença e avisos, procedência de cada trecho, privacidade, dados pessoais, segredos/chaves e conteúdo de terceiros. Treino e validação precisam vir de projetos diferentes; o projeto de avaliação continua fora dos splits. Nenhum candidato foi copiado para o corpus ou usado em treinamento. A lista final e os arquivos precisam de aprovação explícita do usuário.


## Triagem de segredos e dados pessoais
A triagem automática de risk_findings sinaliza alguns formatos comuns de chaves privadas, tokens isolados de provedores (incluindo GitHub, OpenAI, Stripe, Hugging Face, PyPI, Telegram e Discord), JWT, cabeçalhos Bearer, credenciais em URLs de banco, variáveis de ambiente/JSON/YAML, e-mails e telefones. O detector retorna somente categorias de achados, nunca o valor encontrado. O filtro é somente um auxílio heurístico: pode produzir falsos positivos e falsos negativos, inclusive para formatos desconhecidos, segredos fragmentados ou codificados. **Revisão humana continua obrigatória** para cada arquivo, inclusive após a triagem automática. Não coloque segredos reais nos testes ou no repositório.

## Segurança adicional de arquivos locais e da retomada

A gravação do tokenizer, dos artefatos do agente e dos arquivos produzidos pelo notebook usa temporários aleatórios no mesmo diretório, criados com `O_CREAT|O_EXCL|O_NOFOLLOW`, permissões privadas e descritor já aberto. A leitura do checkpoint de retomada, tokenizer e manifesto usa descritores de diretório fixados, abertura final com `O_NOFOLLOW`, comparação de identidade/inode com `fstat()` e conferência de estabilidade após a leitura. Componentes de caminho simbólicos são recusados. Se o runtime não oferecer POSIX `O_NOFOLLOW`, `O_DIRECTORY` e `dir_fd`, a operação falha fechada.

**Limite da substituição do checkpoint:** antes de publicar, a rotina compara a entrada de destino com o estado observado no início da gravação. A verificação ocorre imediatamente antes de `rename`, que publica o novo arquivo atomicamente. POSIX não oferece compare-and-swap de nome de arquivo nessa interface: permanece uma janela muito pequena entre a verificação final e o `rename`. Um processo concorrente com permissão de escrita no mesmo diretório pode alterar a entrada nesse intervalo e ter sua entrada substituída. O `rename` substitui a entrada final, não segue um symlink final para gravar no arquivo apontado; ainda assim, isso **não é uma garantia contra escritores concorrentes hostis**. Mantenha o diretório de saída privado e não o compartilhe com processos não confiáveis. Mudanças detectadas antes do `rename` são recusadas e o checkpoint anterior é preservado.

A proteção também depende das primitivas POSIX fornecidas pela build do Python/Android. A disponibilidade e o comportamento exato no Termux/S23+ ainda não foram testados fisicamente. Os testes sintéticos em Linux não equivalem a validação Android.

O detector `risk_findings` e a detecção de quase-duplicatas são **heurísticas**: podem deixar passar segredos/dados pessoais (falsos negativos) ou sinalizar texto legítimo (falsos positivos). A cobertura não contempla todos os formatos, ofuscações, codificações ou contextos semânticos. A triagem automática **não substitui revisão humana** de cada arquivo, proveniência, licença, privacidade e conteúdo antes de qualquer promoção ou treino.


## Proteção da coleta e da aprovação

A coleta grava cada arquivo da inbox e seus metadados em arquivos novos publicados por temporário aleatório, com `O_CREAT|O_EXCL|O_NOFOLLOW`, permissões `0600`, descritores já abertos e limite de tamanho. Um nome de destino já existente — inclusive symlink — nunca é reutilizado. Se a gravação do sidecar de metadados falhar após o arquivo de conteúdo ser publicado, o arquivo fica sem metadados e a revisão o ignora; ele não é automaticamente aprovado.

A aprovação abre o conteúdo e os metadados sem seguir symlinks. Antes de publicar, valida o manifesto atual. A promoção escreve o conteúdo em arquivo novo e somente então substitui o manifesto completo por uma gravação atômica, também com temporário aleatório e verificação de destino. Um manifesto com symlink, JSON inválido ou última linha incompleta interrompe a aprovação sem alterar o manifesto.

Um lock consultivo POSIX `flock` em `data/.promotion.lock` serializa instâncias da Apollo que usam este mesmo protocolo. A comparação de projetos é compartilhada com o treinador e usa `project.strip().casefold()`, portanto diferenças apenas de espaços externos ou caixa não criam projetos distintos. Tanto a promoção via `review` quanto a reconciliação de órfãos via `recover` verificam o estado completo dos dois splits e bloqueiam projetos já presentes no split oposto, conteúdo idêntico preexistente e conteúdo idêntico do novo candidato (hash dos bytes originais ou do texto UTF-8 decodificado), examinando os arquivos `.txt` inclusive em subdiretórios. O treinador aplica os mesmos helpers ao validar os conjuntos. O estado do lock é aberto sem seguir symlinks, validado como arquivo regular e restringido a `0600`.

**Diretórios compartilhados não são suportados como fronteira de segurança.** Use um diretório local, privado ao usuário e não gravável por processos não confiáveis. O lock é consultivo: outro programa que ignore o lock, remova/recrie o arquivo de lock ou tenha permissão para alterar o diretório pode concorrer com a operação. Sistemas de arquivos de rede/remotos podem ter semântica de `flock` diferente e não foram validados. A substituição atômica também mantém a janela POSIX documentada entre a checagem final do destino e `rename`; ela não é compare-and-swap.

A publicação do conteúdo e a atualização do manifesto são duas operações de filesystem, não uma transação única. Se o conteúdo for publicado e a atualização atômica do manifesto falhar ou o processo for interrompido, pode sobrar um arquivo sem entrada no manifesto. Isso é fail-closed: o treino recusa arquivos não cobertos pelo manifesto. O operador deve revisar e remover/reconciliar manualmente esse órfão antes de retomar; não edite o manifesto à mão em diretório compartilhado.

## Memória e ciclo de exemplos ensinados

A memória local (/memory add, /memory list, /memory search, /memory delete, /memory on|off) é **recuperação de contexto**, não treinamento. Somente textos adicionados explicitamente entram nela. A conversa não é gravada automaticamente. Os itens ficam em ~/.apollo/memory.json com permissão privada; não há criptografia em repouso, portanto não guarde senhas, tokens, chaves ou dados sensíveis. O detector de dados pessoais/segredos é heurístico e pode errar.

Exemplos destinados a futuros pesos usam uma fila separada. Cada exemplo exige um identificador estável de projeto (`--project`), por exemplo `owner/repository`. Use exatamente o mesmo ID para todos os exemplos do mesmo projeto; o identificador é normalizado sem diferenciar maiúsculas/minúsculas e gravado no campo `project` do manifesto. A exportação permite vários exemplos de um projeto no mesmo split, mas bloqueia o mesmo projeto em treino e validação. Também recusa conteúdo com SHA-256 idêntico já presente no split oposto; `train.py` repete as verificações de projeto e conteúdo ao carregar os datasets.
```text
/learn add --project apollocode/blocktech --license MIT --author "Autoria própria confirmada" --source "Exemplo escrito para Apollo" --text "def soma(a, b): return a + b"
/learn list
/learn show ID
/learn revise ID --text "versão corrigida"
/learn approve ID
/learn delete ID
/learn export ID --split train
/learn export ID --split validation
```
Use somente uma licença que realmente tenha direito de aplicar; a CLI não escolhe uma licença pelo usuário. A aprovação exige confirmação humana de autoria, origem, licença e privacidade. Exportar é outra ação explícita e escolhe exatamente um split. Nada da fila é exportado ou treinado automaticamente. O manifesto registra a origem como user_provided; o treino ainda aplica validação de formato, hash, separação e scan heurístico. A exclusão continua disponível depois da exportação: `/learn delete ID` remove o arquivo e a linha exata do manifesto usando hash/identidade e lock cooperativo; também procura os estados parciais de uma exportação interrompida antes de a fila registrar o destino. Se o arquivo/manifesto divergir do hash registrado, a exclusão é recusada. **Excluir um exemplo não apaga sua influência de checkpoints já treinados.** A exclusão só impede que a amostra participe de treinos futuros; para remover sua influência dos pesos, carregue um checkpoint preservado de antes dessa amostra ou treine uma nova versão sem ela. Não sobrescreva sua única cópia anterior.

Para fontes públicas opt-in, python prepare_data.py review aceita treino [t], validação [v], exclusão [d] ou ignorar. python prepare_data.py recover --manifest data/sources.jsonl tenta reconstruir sidecars ausentes da inbox apenas com uma fonte já revisada e nome/hash correspondente; esses itens continuam pendentes. Para arquivos já publicados sem linha no manifesto, a recuperação exige os bytes e metadados originais da inbox e confirmação humana. Sem proveniência verificável, não inventa metadados nem altera o manifesto.

## Treino em segundo plano, versões e rollback

A CLI agora tem um MVP de worker local separado do processo de conversa. Ele não importa PyTorch na CLI: inicia o `training/train.py` em um processo POSIX separado, com argumentos sem shell, log privado, diretório de saída versionado e limites de threads. Só existe **um treino ativo por vez**. Nada é iniciado automaticamente ao abrir a Apollo.

Exemplo, depois de revisar, aprovar e exportar exemplos manualmente:
```text
/train start --data data/corpus --validation-data data/validation --out runs/apollo-v001 --steps 200 --checkpoint-every 10 --cpu-threads 1 --cpu-only
/train status
/train pause ID
/train continue ID
/train stop ID
/train resume ID --steps 200
```
`start` retorna imediatamente e deixa a conversa CLI disponível. `pause`/ `continue` enviam SIGSTOP/SIGCONT ao grupo do processo. `stop` envia SIGTERM; o checkpoint atômico mais recente permanece preservado. Com `--checkpoint-every 10`, passos posteriores ao último checkpoint podem ser perdidos; diminua o intervalo para reduzir essa janela, à custa de mais gravações. Depois de uma interrupção, `/train resume` exige checkpoint e tokenizer regulares e inicia outro processo com `--resume`. O histórico, comando, PID, log e eventos ficam em `~/.apollo/training-worker.json` e `~/.apollo/training_jobs/`, com permissões privadas.

**Limites deste MVP:** depende de POSIX/process groups e inspeção do próprio PID; se o runtime não conseguir verificar o processo com segurança, marca o job como desconhecido e bloqueia outro start. Não é daemon de sistema, serviço de inicialização, nem garantia de sobrevivência à suspensão/encerramento pelo Android, reinicialização ou falta de memória. O teste de processo sintético em Linux não substitui teste físico no Termux/S23+. Um treino em background ainda pode disputar CPU/RAM com a conversa; por padrão o worker limita threads a 1. Não executa código gerado.

Para preservar versões, use um diretório de saída diferente em cada experimento (por exemplo `runs/apollo-v001`, `runs/apollo-v002`); não sobrescreva o único checkpoint que pretende manter como rollback. Avalie cada versão com `data/validation` independente e tarefas inéditas; compare métricas e faça revisão humana antes de carregá-la. Para voltar manualmente, use `/model load runs/apollo-v001/checkpoint.pt`. Ainda não há promoção automática, detecção confiável de esquecimento nem rollback automático baseado em benchmark de programação. Loss e perplexity não provam competência em código.

A retomada mantém a política estrita por padrão: qualquer alteração no conteúdo ou manifesto de treino/validação bloqueia `--resume`. Depois de revisar e aprovar novos exemplos, crie uma nova versão copiando checkpoint e tokenizer anteriores e declare explicitamente a revisão do dataset:
```bash
mkdir -p runs/apollo-v002
cp runs/apollo-v001/checkpoint.pt runs/apollo-v002/checkpoint.pt
cp runs/apollo-v001/tokenizer.json runs/apollo-v002/tokenizer.json
python train.py --data data/corpus --validation-data data/validation --out runs/apollo-v002 --resume --resume-data-policy update --steps 200
```
A opção `update` mantém pesos, tokenizer e estado do optimizer, treina com os datasets atualizados após validar novamente a separação treino/validação e registra fingerprints antigos/novos no checkpoint e no resumo. Ela **não** adiciona conversas ao dataset, não aprova dados e não mistura os splits. Use apenas depois de aprovar manualmente os novos exemplos; mantenha `apollo-v001` intacto para rollback. Sem a flag, a política continua `strict`.

O modelo é inicializado aleatoriamente e o treino implementado não carrega pesos pré-treinados nem usa APIs de inferência de terceiros. A CLI básica, memória e fila de exemplos não importam PyTorch; treino e inferência experimental continuam dependendo de PyTorch. O limite de 10B parâmetros únicos combinados, 100 agentes ativos e 200 cadastrados/aguardando é uma meta arquitetural condicionada a hardware e medições, não capacidade comprovada.

## Teto de parâmetros do modelo

O limite de **20.000.000 de parâmetros únicos é aplicado individualmente a cada instância/modelo Apollo** por `ApolloConfig` e é revalidado por `ApolloLM` antes da alocação de tensores. A estimativa inclui o LayerNorm final e conta pesos compartilhados, como embedding/output, uma única vez.

Esse teto local **não representa o orçamento combinado da arquitetura futura**. Ele não soma principal, divisora e agentes, não deduplica checkpoints compartilhados entre modelos distintos e não implementa o inventário/orçamento global de até 10B parâmetros únicos. Esse orçamento combinado precisará de um controle separado, que contabilize IDs de pesos compartilhados uma única vez em todo o sistema.


## Mapa do projeto e contexto efetivo do modelo

`/graph map [CAMINHO]` cria o mapa local AST e `/graph update` o atualiza. O provedor nesta branch é `apollo-local-ast-fallback`, não o Graphify oficial. Antes de qualquer uso, a CLI recalcula o fingerprint do projeto e bloqueia mapas desatualizados; depois de mudar o código, execute `/graph update`.

O campo `code_graph` é uma seção própria de `ApolloInference.prepare_prompt()` e seus tokens fazem parte da entrada efetiva do modelo. `last_prompt.code_graph_status` informa `included`, `removed_for_context`, `unavailable`, `empty` ou `not_provided`. Quando o limite é excedido, o contexto é removido na ordem: histórico, estado da equipe, grafo e memória salva. O chat e o agente exibem quando o grafo foi removido. Isso confirma apenas a presença do contexto nos tokens, não uma melhora de qualidade.

Relações `EXTRACTED` vêm da sintaxe observada. `INFERRED` são hipóteses por nome/alvo; inclusive `from . import helper` é registrado como submódulo provável (não confirmado semanticamente, pois `__init__.py` pode reexportar esse nome). Confira no arquivo e na linha antes de tratar como fato. `/graph impact core.py` não combina resultados quando vários arquivos têm esse nome; informe o caminho relativo completo.

**Graphify oficial:** a tentativa de indexação retornou que o GitHub App do Graphify está suspenso ou desinstalado para a conta deste repositório. O titular precisa reativar/reinstalar o App na página Repositories do Graphify e habilitar o Apollo-IA. O conector Graphify disponível nesta sessão do ChatGPT também não é, por si só, uma API/MCP endpoint utilizável pelo processo da Apollo CLI. Até o App estar reconectado e uma interface de runtime oficial estar acessível, a CLI usa o fallback AST local e informa isso sem alegar que consultou o Graphify.


A CI da branch `feat/apollo-web-v1` também executa `evaluate_code_tasks.py` **depois** do smoke sintético de 12 passos, usando as cinco tarefas independentes em `evaluation/code_tasks.jsonl`. O JSON de avaliação é anexado ao artefato temporário por 7 dias. A saída registra respostas e, quando há bloco Python, apenas sintaxe estática; código candidato não é executado, testes funcionais permanecem em zero e o checkpoint treinado em snippets sintéticos não constitui evidência de competência de programação.



## Experimento Apollo Studio v4 — seleção pela validação, não pelo resultado criativo

Plano pré-fixado para a rodada iniciada pelo commit de experimento:

- Inicialização aleatória; nenhum peso pré-treinado e nenhuma API externa de inferência.
- CPU gratuita do runner público GitHub Actions; sem GPU ou serviço pago.
- Arquitetura prevista: largura 96, 4 camadas, 4 cabeças, contexto 768, vocabulário 1024. A contagem efetiva será lida do checkpoint salvo.
- Máximo de 1.600 passos; batch 4; LR 0,00015; dropout 0,22; weight decay 0,05.
- Validação completa, determinística e token-weighted em todos os documentos. Seleção pelo menor loss de validação, patience 400 e min_delta 0,0015.
- Salvar tanto `checkpoint.pt` (último) quanto `best_checkpoint.pt` (selecionado pela validação), com tokenizer, histórico e relatório.
- Tarefas finais novas: Jardim Aurora 3D, Flappy Bird 3D e cinco tarefas de programação. Seus prompts são lidos antes apenas pelo scanner de sobreposição; só são enviados à Apollo depois da seleção do checkpoint. Seus resultados não alteram duração, hiperparâmetros ou seleção.
- Cada projeto recebe uma tentativa inicial e uma revisão com a saída bruta anterior do mesmo agente, sem truncar essa saída. Se ela não couber no contexto, o pipeline registra uma falha explícita.
- Relatório separa formato, pistas estáticas, funcionalidade e qualidade. Código gerado nunca é executado; jogo não será declarado jogável sem sandbox descartável comprovada e testes funcionais.
- O renderer de vídeo continua sendo Pillow/FFmpeg e primitivas 2D fixas. Isso não é geração neural de vídeo. O agente escolhe o storyboard e os campos; o relatório distingue as decisões do modelo das operações do renderer.

**Critério de avanço:** um checkpoint mais recente, uma loss menor ou CI verde não demonstram criatividade. A prontidão depende de resultados inéditos, formatos válidos, testes funcionais isolados e revisão humana independente.


## Apollo Studio — piloto SFT v5 (31/12/2026)
A rodada experimental atual usa `studio_curriculum_v5/` e grava os pares de pedido/resposta em `data_v5/corpus` e `data_v5/validation`. São 9 projetos de treino e 9 projetos diferentes de validação. Cada exemplo usa o texto de sistema do papel real do Studio, `Pedido do usuário:` e `Saída completa:`.

O objetivo de aprendizagem é diferente do treino de texto bruto:
- O modelo continua prevendo o próximo token de forma causal.
- BOS, prompt e pedido são fornecidos como contexto.
- A loss é calculada somente nos tokens da resposta e no EOS; os rótulos do prompt são `-100`.
- A validação completa e determinística também mede somente respostas/EOS, e é a única métrica usada para escolher checkpoint e early stopping.
- Os exemplos usam o tokenizer BPE ajustado apenas nos documentos de treino. As tarefas de avaliação não entram no tokenizer.

O currículo ainda é pequeno, AI-assisted e não revisado linha a linha (`human_reviewed=false`). Os exemplos WebGL são majoritariamente 2D e não ensinam um jogo 3D com física e colisões. Esse piloto **não é** treinamento suficiente para declarar capacidade de Flappy Bird 3D.

Executar a partir da raiz do repositório:

```bash
REVISION="$(git rev-parse HEAD)"
python -m experimental.studio_training_run \
  --revision "$REVISION" \
  --workspace training/runs/studio-sft-v5 \
  --max-steps 120
```

O limite inicial é 120 passos, com checkpoint e validação a cada 10 passos e early stopping guiado somente pela validação. Após a seleção do checkpoint, o runner executa uma tarefa inédita simples (Jardim Aurora), registra baseline e refinamento com a saída bruta anterior realmente incluída no novo prompt e não usa esse resultado para alterar os parâmetros/duração da rodada. O Flappy Bird 3D fica adiado até revisão do resultado simples. A opção `--include-flappy` existe para uma rodada separada, mas não deve ser usada no primeiro piloto.

O pacote gerado chama-se `apollo-studio-sft-v5-small-experiment.zip` e inclui checkpoints melhor/mais recente, tokenizer, currículo, manifests, hashes, métricas, prompts, saídas brutas, traces e artefatos somente quando produzidos. Nenhum HTML/JS gerado é executado. Os validadores de formato não são sandbox.

O workflow roda em runner padrão Linux do repositório público. GitHub declara que runners hospedados padrão são gratuitos para repositórios públicos; não são usados runners maiores, GPU paga ou APIs de inferência. [Política de cobrança do GitHub Actions](https://docs.github.com/en/billing/concepts/product-billing/github-actions).
