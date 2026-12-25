# Política e processo de dados Apollo

Nenhum corpus externo é incluído nesta PR. O coletor é opt-in e não faz crawl. Baixar um arquivo público **não** autoriza seu uso em treinamento; cada item fica em `data/inbox/` e só entra em `data/corpus/` ou `data/validation/` após revisão humana.

## 1. Selecionar a fonte
Priorize código original da equipe ou repositórios com licença explícita e compatível. Para esta primeira etapa o allowlist técnico é conservador: MIT, Apache-2.0, BSD-2-Clause, BSD-3-Clause, CC-BY-4.0 e CC-BY-SA-4.0. CC-BY-SA exige atenção a atribuição e ShareAlike; obtenha análise jurídica antes de incorporá-lo a um produto. Outras licenças ficam fora até revisão específica. Código público não significa código livre.

Antes de cadastrar uma origem:
- confira licença no repositório e no arquivo/commit; registre SPDX, revisão/tag/commit e titular/atribuição;
- leia os termos do site e confirme que a cópia/uso pretendido é permitido;
- confira `robots.txt`; o coletor verifica novamente e interrompe em caso de bloqueio/erro;
- descarte conteúdo com dados pessoais, segredos, credenciais, arquivos gerados/binaries, malware ou material sem proveniência;
- registre projeto e `source_id` para impedir que um mesmo projeto contamine treino e validação.

## 2. Cadastrar uma fonte para coleta
Edite `data/sources.jsonl`, uma linha JSON por arquivo. Todos os campos de revisão precisam ser conscientemente confirmados por uma pessoa. Exemplo de formato (valores fictícios/placeholder; não é uma fonte aprovada):

```json
{"source_id":"ID-UNICO-DA-FONTE","project":"NOME-DO-PROJETO","url":"https://raw.githubusercontent.com/ORG/REPO/COMMIT/src/arquivo.py","revision":"COMMIT-SHA","license":"MIT","attribution":"Aviso de copyright e atribuição exigidos pelo projeto","license_verified":true,"terms_reviewed":true,"robots_reviewed":true,"privacy_reviewed":true,"approved":true}
```

O coletor aceita somente HTTPS e arquivos individuais de código nos hosts `raw.githubusercontent.com`, `gitlab.com` e `codeberg.org`, com limite de 1 MB, timeout, User-Agent identificável, validação de redirects para o mesmo host e verificação de robots. Ele não percorre links, não clona repositórios inteiros e não tenta contornar bloqueios. HTTP 401/403, robots disallow, falha de robots ou redirect externo encerram a coleta. O uso deve respeitar rate limits e termos do host; execute uma fonte por vez.

## 3. Baixar para inbox
A partir de `training/`:

```bash
python prepare_data.py collect --source-id ID-UNICO-DA-FONTE
```

O coletor verifica marcadores comuns de chaves privadas, tokens, senhas, e-mails e números de telefone. É uma triagem heurística: pode gerar falsos positivos e não detecta tudo. Um achado rejeita o arquivo; não tente remover filtros para forçar inclusão. Todo arquivo baixado permanece fora do conjunto de treinamento.

## 4. Revisar e aprovar
```bash
python prepare_data.py review
```

Leia a origem, atribuição, hash e prévia. Escolha `t` para treino, `v` para validação ou Enter para ignorar. Cada `source_id`/projeto só pode estar em um split. Use **projetos diferentes** para validação independente. A promoção gera `manifest.jsonl` dentro do split. Faça revisão manual adicional antes de usar; filtros automáticos não substituem uma revisão de licença, privacidade e qualidade.

## 5. Preparar e treinar
`data/corpus/` e `data/validation/` precisam de arquivos `.txt` independentes, UTF-8, aprovados e com tamanho suficiente. O treino:
- recusa diretórios ausentes, vazios, aninhados ou iguais;
- recusa conteúdo idêntico entre splits e o mesmo source_id/projeto nos dois;
- exige pelo menos `context + 1` tokens em cada split após tokenização;
- ajusta o tokenizer exclusivamente no treino;
- nunca usa treino como fallback para validação;
- grava hashes do conteúdo no checkpoint e recusa retomada se os dados mudarem.

Use:

```bash
python train.py --data data/corpus --validation-data data/validation --steps 200
python evaluate.py --data data/corpus --validation-data data/validation --checkpoint runs/apollo-small/checkpoint.pt
```

## 6. Direitos e proveniência
- Preservar arquivos de licença, avisos de copyright e atribuição.
- The Stack/BigCode reúne repositórios e licenças originais variados; não é uma licença universal. Verifique a versão, filtros, provenance e condições de cada release antes de considerar uso.
- Contribuições do Stack Exchange podem estar em CC BY-SA 2.5/3.0/4.0 conforme a data; revisar a licença correta e obrigações de atribuição/ShareAlike.
- Não armazenar nomes/e-mails pessoais, dados de conta, segredos, logs privados ou conversas privadas.
- Se uma fonte for removida, tiver licença questionada ou for solicitada remoção pelo titular, bloquear novos usos e localizar amostras/artefatos derivados para análise.
- Manter manifestos, hashes, revisão e justificativa de cada item. Não misturar dados de treino e avaliação.

O coletor é um começo conservador, não uma garantia legal nem um detector completo de dados sensíveis. A responsabilidade por licença/termos permanece em revisão humana.
