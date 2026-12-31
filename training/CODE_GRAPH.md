# Grafo de código local da Apollo

## O que está implementado

A Apollo inclui um analisador de fallback baseado em `ast` da biblioteca padrão do Python. Ele **não é Graphify**. A integração Graphify oficial foi tentada, mas o GitHub App está suspenso ou desinstalado para a conta deste repositório e o workspace não tem repositórios autorizados para indexar. O fallback não requer pacotes externos, não importa nem executa os módulos do projeto, e mantém o caminho local sem custo.

O scanner percorre arquivos `.py` e `.pyi`, ignora diretórios de ambiente, caches, dependências, datasets e resultados, limita tamanho/quantidade de arquivos e recusa links simbólicos durante a leitura. O grafo inclui arquivos, classes, funções e relações de importação.

## Como distinguir evidência

- `EXTRACTED`: evidência sintática direta, por exemplo `import`, `from ... import ...`, definição de função/classe, chamada explícita de `self`/`cls` resolvida no mesmo escopo de classe, e declaração sintática de uma classe-base.
- `INFERRED`: associação por nome ou alvo provável, por exemplo uma chamada comum que pode corresponder a várias funções, uma classe-base resolvida pelo nome, ou o possível submódulo de `from . import helper`. Nesse último caso a AST confirma o import relativo, mas não distingue completamente um submódulo de um atributo reexportado pelo `__init__.py`. É hipótese, não prova. Abra o arquivo e confira a linha indicada antes de tratar a relação como dependência real.
- Relações com módulos externos ou que não puderam ser resolvidos permanecem como nós externos/não resolvidos; o scanner não tenta consultar a rede.

## CLI

A partir da raiz do repositório:

```text
/graph map
/graph query ApolloShell
/graph locate draft_plan
/graph impact training/apollo/cli.py
/graph update
```

`/graph map [CAMINHO]` cria ou troca o projeto mapeado. `update` reconstrói o mapa inteiro e atualiza o fingerprint de arquivos; não é uma atualização incremental. O arquivo do grafo fica no diretório privado de estado local (`~/.apollo/code_graphs/`, ou `APOLLO_HOME`), não no repositório. Consultas e resumo de contexto são anexados ao prompt da IA principal, ao rascunho do plano e ao contexto do agente de programação. O `AgentCatalog` também propaga o contexto para tarefas aprovadas, para que um divisor/agente futuro possa recebê-lo. O contexto preserva quebras de linha e é limitado a 2.400 caracteres na persistência dos planos.

## Termux e limites

O fallback só usa recursos da biblioteca padrão Python e tenta utilizar `O_NOFOLLOW`, `O_DIRECTORY` e `dir_fd`. Em plataformas Android/Python que não ofereçam essas primitivas, o mapeamento falha fechado com erro explícito. O scanner não indexa JavaScript, Kotlin, Java, C/C++, SQL ou dependências instaladas. Também não é análise semântica completa: reflexão, monkey-patching, imports dinâmicos e despacho por string podem não aparecer. Antes de cada uso, a CLI recalcula o fingerprint e bloqueia o mapa se a árvore mudou; então o usuário deve executar `/graph update`.

O mapa oferece contexto estrutural para navegação; ganho de produtividade ou qualidade de código ainda não foi medido. Não use relações inferidas como fato sem abrir e verificar o código.

## Segurança

O grafo é metadado local, não código executável. Os resultados do grafo são dados não confiáveis sobre o projeto. Ferramentas de escrita, terminal, rede e execução continuam fora do escopo desta integração. Código produzido pela Apollo continua sem execução automática; um executador isolado precisa ser validado separadamente antes de executar qualquer proposta.

## Testes

`training/tests/test_code_graph.py` valida extração de imports/definições/chamadas, a distinção EXTRACTED/INFERRED, consulta/localização/impacto, propagação do contexto para planos/tarefas, atualização de fingerprint e recusa de symlinks. Também constrói o mapa do checkout Apollo no runner e confirma a relação de importação CLI → AgentCatalog, sem importar/rodar código do projeto. Um teste separado chama os comandos reais `/graph map`, `/graph locate` e `/graph update` da CLI num projeto-fixture. Há verificações com doubles controlados para confirmar que o mesmo contexto chega ao prompt de chat principal e ao agente programming; elas testam propagação, não a qualidade de geração. O teste compara o mesmo pedido com grafo ausente e presente apenas em um projeto-fixture controlado; não mede ganho de qualidade da IA.
