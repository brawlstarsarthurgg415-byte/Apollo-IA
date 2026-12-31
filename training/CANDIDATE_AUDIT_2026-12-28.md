# Auditoria de candidatos Apollo — revisão ampliada

Data: 2026-12-28  
Estado: triagem de código-fonte dos snapshots fixos; **não aprovado para treinamento**.  
Método: GitHub Git Trees + leitura de blobs individuais nos SHAs abaixo. Não foi consultado histórico Git, branches atuais, tags posteriores ou commits anteriores.

## 1. Snapshots fixos e licença declarada

| Projeto | Snapshot | Licença declarada | Arquivos de licença |
|---|---|---|---|
| Requests | \`psf/requests@c184a0aa7339f34552864ca8adcd1b9b5191e9ea\` | Apache-2.0 | \`LICENSE\`, \`NOTICE\` |
| Click | \`pallets/click@fb0a8e1a6283e5267478120a6cc0a01909fff3b0\` | BSD-3-Clause | \`LICENSE.txt\` |
| pytest | \`pytest-dev/pytest@4d8466c895b2fb71976c5b3c263d0bdc64fdb3e2\` | MIT | \`LICENSE\` |
| Flask | \`pallets/flask@49943b5a94413a530761350f04e896f76e8d620e\` | BSD-3-Clause | \`LICENSE.txt\` |
| HTTPX | \`encode/httpx@e347fb5e93b91f7cf63a575f595f33db8d90fe20\` | BSD-3-Clause | \`LICENSE.md\` |

Evidências secundárias em \`pyproject.toml\` declaram os mesmos identificadores SPDX, exceto Requests que usa \`license = {text = "Apache-2.0"}\`. O \`pyproject.toml\` de Requests também referencia \`NOTICE\`; esse aviso atribui copyright de 2019 a Kenneth Reitz. Na redistribuição de qualquer parte de Requests, é necessário preservar os avisos, a licença e as atribuições pertinentes.

**Limite jurídico:** a leitura confirma os identificadores de licença declarados pelo projeto, não prova titularidade de cada contribuição nem resolve por si só se cada modalidade pretendida de treinamento de ML é permitida. Não é parecer jurídico. É necessária revisão humana de termos aplicáveis, proveniência e obrigações de atribuição antes da aprovação.

Links fixos:
- https://github.com/psf/requests/tree/c184a0aa7339f34552864ca8adcd1b9b5191e9ea
- https://github.com/pallets/click/tree/fb0a8e1a6283e5267478120a6cc0a01909fff3b0
- https://github.com/pytest-dev/pytest/tree/4d8466c895b2fb71976c5b3c263d0bdc64fdb3e2
- https://github.com/pallets/flask/tree/49943b5a94413a530761350f04e896f76e8d620e
- https://github.com/encode/httpx/tree/e347fb5e93b91f7cf63a575f595f33db8d90fe20

## 2. Escopo do conteúdo examinado

As árvores de todos os snapshots retornaram completas (\`truncated=false\`). Para a seleção inicial foram considerados apenas os módulos Python do pacote principal:

| Projeto | Módulos Python do pacote | Excluídos | Candidatos preliminares | Bytes candidatos |
|---|---:|---:|---:|---:|
| Requests | 19 | 5 | 14 | 105.519 |
| Click | 17 | 1 | 16 | 434.028 |
| pytest | 81 | 7 | 74 | 1.382.482 |
| Flask | 24 | 1 | 23 | 310.814 |
| HTTPX | 23 | 4 | 19 | 169.606 |
| **Total** | **164** | **18** | **146** | **2.402.449** |

Os bytes são os tamanhos declarados nos Git Trees para os arquivos candidatos, não o tamanho de um dataset normalizado. Os módulos foram acessados individualmente por blob. Não foi criado clone/arquivo completo no disco local.

### Exclusões conservadoras

**Requests**
- \`src/requests/__version__.py\`: contém e-mail de autor no módulo de metadados.
- \`adapters.py\`, \`auth.py\`, \`sessions.py\`, \`utils.py\`: detectores genéricos sinalizaram usos de identificadores \`username/password\`, operações de senha e strings de IP de exemplo. A inspeção dos trechos sinalizados apontou falsos positivos prováveis, não uma credencial confirmada. Foram excluídos, em vez de modificar o código ou relaxar o detector.

**Click**
- \`src/click/_winconsole.py\`: cabeçalho atribui parte do trabalho a Adam Bartoš / Python bug tracker. Excluído até a proveniência e termos dessa contribuição serem revisados separadamente.

**pytest**
- \`src/_pytest/_io/pprint.py\`: cabeçalho declara origem no CPython, com adaptação.
- \`src/_pytest/junitxml.py\`: cabeçalho atribui código inicial a Ross Lawley.
- \`src/_pytest/_io/wcwidth.py\`: proveniência independente não confirmada nesta revisão.
- \`src/_pytest/_py/__init__.py\`, \`error.py\`, \`path.py\`: subpacote legado de compatibilidade; licença/proveniência específica não confirmada.
- \`src/py.py\`: shim de compatibilidade da camada \`py\`; excluído junto com o código legado.

**Flask**
- \`src/flask/sansio/app.py\`: o scanner genérico sinalizou um trecho relacionado a senha/segredo. O contexto parece ser um falso positivo de código, mas foi excluído conservadoramente.

**HTTPX**
- \`httpx/_auth.py\`: e-mail de teste/documentação fictício detectado.
- \`httpx/_client.py\`, \`httpx/_main.py\`: detectores genéricos marcaram identificadores de senha e seu uso no fluxo de autenticação; não foi confirmado segredo embutido. Excluídos conservadoramente.
- \`httpx/_urls.py\`: endereços de e-mail ilustrativos em exemplos/doctests.

O restante do código-fonte principal não acionou os indicadores examinados para chaves privadas PEM, tokens conhecidos, chaves de serviço, JWT, credenciais em URLs de banco, atribuições genéricas suspeitas ou endereços de e-mail. Essa constatação é apenas o resultado dos padrões utilizados; não demonstra ausência absoluta de dados pessoais ou segredos.

## 3. Duplicação e sobreposição

- **Duplicação exata entre projetos:** comparação dos Git blob IDs dos 146 arquivos candidatos; nenhum blob ID foi compartilhado por dois projetos. O Git blob ID é usado aqui como triagem de identidade exata; o futuro manifesto do dataset ainda deve calcular SHA-256 sobre os bytes efetivamente coletados.
- **Quase-duplicatas:** não verificadas de forma conclusiva. Não foi executada comparação SimHash/MinHash ou revisão de trechos repetidos em todos os 146 módulos.
- **Sobreposição temática:** Requests e HTTPX implementam clientes HTTP; Flask integra Click na experiência de CLI. Isso não é prova de cópia, mas deve ser considerado na divisão por projeto e na avaliação de generalização.
- **Dependências declaradas:** não foram incluídas. Requests lista charset-normalizer, idna, urllib3 e certifi; Flask lista Blinker, Click, ItsDangerous, Jinja2, MarkupSafe e Werkzeug; HTTPX lista httpcore, anyio, certifi e idna. Esses projetos têm licenças/proveniências próprias.

## 4. Privacidade, segredos e o que falta

A triagem foi aplicada ao código-fonte principal, e os arquivos que acionaram indicadores foram retirados da seleção. O detector é heurístico: pode gerar falsos positivos e falsos negativos. E-mails de autores em metadados de projeto foram excluídos; nenhum arquivo de metadados, lockfile, certificado, chave, documentação, fixture ou exemplo foi selecionado para treino.

Ainda falta a revisão humana item a item dos 146 arquivos elegíveis, termos do host, atribuição para o uso específico, análise de quase-duplicatas e confirmação de que não há dados pessoais/segredos não cobertos pelos padrões. Os testes, fixtures, exemplos e ativos não foram auditados integralmente e permanecem excluídos. Não se afirma que os cinco repositórios inteiros passaram por auditoria.

## 5. Estado da seleção e divisão

A seleção atual é somente uma **lista de candidatos**: 146 arquivos Python, 2.402.449 bytes de conteúdo original, organizados logicamente por repositório. Não foram promovidos para \`data/corpus\` nem \`data/validation\`; não há manifestos aprovados correspondentes.

A divisão 3/1/1 continua preliminar. Antes da alocação é necessário concluir quase-duplicatas, sobreposição temática, revisão humana e definir se o quinto projeto será reserva independente ou avaliação de fonte. Não misturar arquivos do mesmo projeto em splits diferentes.

O arquivo \`apollo_eval_holdout_v1.jsonl\` contém cinco tarefas inéditas (\`AP-EVAL-001\` a \`AP-EVAL-005\`), todas marcadas \`independent_evaluation_only\`. Elas não foram inseridas neste conjunto, não foram exportadas para treino/validação e devem permanecer fora de qualquer tokenizer, treino, ajuste ou seleção de hiperparâmetros. A amostra de cinco tarefas é pequena e não é um benchmark abrangente.

## 6. Preparação, upload e treinamento

O coletor da Apollo suporta apenas fontes individuais explicitamente cadastradas, URL HTTPS em host permitido, revisão de licença/termos/robots/privacidade e marcações humanas. A promoção para splits requer aprovação humana no fluxo atual. Essa etapa ainda não aconteceu.

Não houve upload de corpus real, sessão Kaggle, sessão GPU, treino com estes repositórios ou uso de dados privados. A validação de infraestrutura realizada pela CI utilizou exclusivamente fixtures sintéticas originais.

**Decisão:** licenças declaradas e código-fonte principal estão suficientemente identificados para manter a lista como candidata; a seleção não está aprovada para treinamento. Não criar manifestos com \`approved=true\` nem preencher \`human_reviewed=true\` até a revisão humana real.
