# Candidatos de dados para uma próxima rodada — não incluídos no treino atual

Auditoria documental: 2026-12-30. Este arquivo registra metadados públicos e critérios de admissão. Nenhum dos conjuntos abaixo foi baixado ou incorporado à execução 52881407224.

## CodeSearchNet — candidato condicional prioritário para programação

- Projeto oficial: https://github.com/github/CodeSearchNet
- Repositório de preparação/metadata: https://github.com/github/CodeSearchNet/tree/master/resources
- Estado: repositório arquivado em 2023-04-11; tratar como snapshot legado e verificar a revisão exata antes de qualquer uso.
- Descrição pública: aproximadamente 2 milhões de pares comentário/função de código; linguagens incluem Python, JavaScript, Ruby, Go, Java e PHP.
- Formato/proveniência: os recursos documentam arquivos JSONL separados em train/valid/test e arquivos `*_licenses.pkl`; cada mapa guarda owner/repository, caminho do arquivo de licença e conteúdo da licença do repositório.
- Licenciamento: **misto por repositório**, não uma licença única para todo o conjunto. O exemplo no README mostra BSD 3-Clause; a licença real precisa ser lida por amostra/repositório. O README não justifica assumir MIT/Apache para todos.
- Decisão: não admitir o corpus bruto. Um piloto futuro pode selecionar apenas repositórios cuja licença e arquivo exato sejam encontrados e verificados, começando por permissões explícitas (por exemplo MIT, BSD-2-Clause, BSD-3-Clause ou Apache-2.0). Guardar repositório, commit, caminho, hash, SPDX normalizado, texto da licença e atribuição para cada exemplo.
- Risco: o projeto está arquivado; repositórios de origem e metadados podem estar indisponíveis ou desatualizados. É necessário rever remoções/opt-outs, duplicações e conteúdo gerado automaticamente antes do uso.
- Fonte de verificação: `resources/README.md`, seção Directory structure, explica o mapa `*_licenses.pkl`, o owner/name, o caminho e o texto integral da licença.

## Nan-Do/code-search-net-javascript — candidato derivado, condicionado à licença de origem

- Página do conjunto: https://huggingface.co/datasets/Nan-Do/code-search-net-javascript
- Cartão público declara Apache-2.0 para a distribuição do dataset e descreve uma versão JavaScript do CodeSearchNet com uma coluna de resumo.
- O cartão também identifica CodeSearchNet como fonte dos exemplos; os campos expostos incluem `repo`, `path`, `code`, `docstring`, `sha`, `url` e `summary`. O cartão descreve 138.155 exemplos de treino.
- Decisão: não admitir só com base no rótulo Apache-2.0 do dataset. Exigir, por registro, licença original do repositório/caminho e conservar a atribuição original. Tratar os resumos como anotações derivadas de modelo T5, sujeitas a ruído; validar antes de transformar em pares de instrução/resposta.
- Uso potencial: uma amostra pequena de JavaScript, separada por repositório/projeto, depois da auditoria individual. Não misturar repositórios do mesmo projeto entre treino, validação e avaliação final.

## BigCode — The Stack v1 — metadados bons, escala impraticável para este piloto

- Documentação: https://www.bigcode-project.org/docs/about/the-stack/
- Cartão: https://huggingface.co/datasets/bigcode/the-stack
- O projeto descreve código de 358 linguagens e versões filtradas por licenças permissivas; a v1.1 declara excluir MPL/EPL/LGPL do conjunto e aplicar opt-outs conhecidos até uma data indicada.
- O conjunto contém fontes sob licenças diversas. A própria documentação exige cumprir a licença original de cada trecho, incluindo atribuição, e descreve processos de remoção/atualização.
- Decisão: não baixar nem usar no S23+/runner gratuito. O volume descrito é de vários terabytes. Mesmo uma amostra futura exigiria provenance por arquivo, licença original, atribuição, deduplicação e filtro de remoções atualizado.

## BigCode — The Stack v2 — não elegível para este piloto sem acesso e acordo

- Cartão: https://huggingface.co/datasets/bigcode/the-stack-v2-dedup
- Termos públicos informam que acesso ao conteúdo requer aceitar condições; download em massa exige acordo com Software Heritage e INRIA; o uso para treino deve seguir os princípios do Software Heritage.
- O conteúdo conserva licenças originais dos repositórios e exige acompanhar versões atuais com pedidos validados de remoção.
- Decisão: não admitir ou descarregar nesta etapa; o acesso e as obrigações adicionais não se ajustam ao experimento gratuito simplificado.

## Regras de admissão para qualquer dataset futuro

1. Fazer inventário de metadados antes de baixar conteúdo: origem, revisão, licença, titular, caminho, tamanho, idioma, data e restrições.
2. Só baixar após o filtro de licença ser definido; nunca inferir a licença de um arquivo apenas pelo nome do dataset.
3. Guardar provenance por exemplo e preservar avisos/atribuições exigidos.
4. Excluir dados pessoais, segredos, binários, arquivos gerados, dependências vendorizadas, exemplos duplicados, código malicioso e conteúdo de licença desconhecida.
5. Fazer split por repositório/projeto antes da tokenização. Não deixar funções do mesmo repositório em treino e validação.
6. Reservar tarefas inéditas por projeto para avaliação final; não usar resultados finais para ajustar treino ou hiperparâmetros.
7. Fazer revisão humana de uma amostra representativa antes de treinar. A triagem heurística não substitui revisão.
8. Registrar hash dos arquivos, versão do dataset e versão da lista de remoções/opt-outs no manifesto.

**Estado atual:** apenas o currículo Apollo original assistido por IA desta branch está no treino desta rodada. Os candidatos externos acima são metadados de pesquisa, não dados de treino aprovados ou usados.
