# Política e processo de dados Apollo

Nenhum corpus externo é incluído nesta PR. O coletor é opt-in e não faz crawl. Baixar um arquivo público **não** autoriza seu uso em treinamento; cada item fica em `data/inbox/` e só entra em `data/corpus/` ou `data/validation/` após revisão humana.

## 1. Selecionar a fonte
Priorize código original da equipe ou repositórios com licença explícita e compatível. O allowlist técnico inicial é conservador: MIT, Apache-2.0, BSD-2-Clause, BSD-3-Clause, CC-BY-4.0 e CC-BY-SA-4.0. CC-BY-SA exige atribuição e ShareAlike; procure análise jurídica antes de uso comercial. Outras licenças ficam fora até revisão específica. Código público não significa código livre.

Antes de cadastrar uma origem:
- confira licença no repositório e no arquivo/commit; registre SPDX, revisão/tag/commit e titular/atribuição;
- leia termos do site e confirme que a cópia/uso pretendido é permitido;
- confira `robots.txt`; o coletor verifica novamente e interrompe em caso de bloqueio ou erro;
- descarte dados pessoais, segredos, credenciais, arquivos gerados/binaries, malware ou material sem proveniência;
- atribua projeto e `source_id` para evitar contaminação entre treino e validação.

## 2. Cadastrar uma fonte
Edite `data/sources.jsonl`, uma linha JSON por arquivo. Todos os campos de revisão precisam ser conscientemente confirmados por uma pessoa. Exemplo fictício:

```json
{"source_id":"ID-UNICO-DA-FONTE","project":"NOME-DO-PROJETO","url":"https://raw.githubusercontent.com/ORG/REPO/COMMIT/src/arquivo.py","revision":"COMMIT-SHA","license":"MIT","attribution":"Aviso de copyright e atribuição exigidos pelo projeto","license_verified":true,"terms_reviewed":true,"robots_reviewed":true,"privacy_reviewed":true,"approved":true}
```

O coletor aceita HTTPS e arquivos individuais de código nos hosts `raw.githubusercontent.com`, `gitlab.com` e `codeberg.org`, com limite de 1 MB, timeout, User-Agent identificável, redirects apenas para o mesmo host e verificação de robots. Não percorre links, não clona repositórios e não tenta contornar bloqueios. HTTP 401/403, robots disallow, falha de robots ou redirect externo encerram a coleta. Respeite limites/termos do host e execute uma fonte por vez.

## 3. Baixar para quarentena
A partir de `training/`:

```bash
python prepare_data.py collect --source-id ID-UNICO-DA-FONTE
```

O coletor sinaliza chaves privadas, tokens, senhas, e-mails e telefones comuns. Essa triagem é heurística, gera falsos positivos e não detecta tudo. Um achado rejeita o arquivo; não remova filtros para forçar inclusão. O arquivo baixado permanece fora dos conjuntos de treinamento.

## 4. Revisar e aprovar
```bash
python prepare_data.py review
```

Leia origem, atribuição, hash e prévia. Escolha `t` para treino, `v` para validação ou Enter para ignorar. Cada `source_id`/projeto só pode estar em um split. Use **projetos diferentes** para validação independente. A promoção gera manifesto por item. Revisão humana adicional continua obrigatória.

## 5. Manifesto obrigatório e preparação
Cada arquivo `.txt` dos dois conjuntos precisa de linha em `manifest.jsonl` com estes campos obrigatórios: `source_id`, `project`, `split`, `license`, `attribution`, `url`, `revision`, `sha256`, `file` e `human_reviewed: true`. A licença deve estar no allowlist Apollo (MIT, Apache-2.0, BSD-2-Clause, BSD-3-Clause, CC-BY-4.0, CC-BY-SA-4.0). O treino recusa manifesto ausente, vazio, malformado, incompleto, hashes divergentes, caminhos inválidos e arquivos não cobertos pelo manifesto.

O treino também:
- recusa diretórios ausentes, vazios, iguais, aninhados ou um dentro do outro;
- recusa conteúdo idêntico e mesmo `source_id`/projeto entre splits;
- exige tokens suficientes em ambos;
- aprende o tokenizer exclusivamente no treino;
- usa um filtro SimHash para sinalizar quase-duplicatas. É heurístico e pode ter falsos positivos/negativos; revisar manualmente.

Com dados aprovados:

```bash
python train.py --data data/corpus --validation-data data/validation --steps 200
python evaluate.py --data data/corpus --validation-data data/validation --checkpoint runs/apollo-small/checkpoint.pt
```

## 6. Direitos e proveniência
- Preserve licenças, copyright, NOTICE e atribuição.
- The Stack/BigCode reúne projetos/licenças variadas; não é uma licença universal. Verifique release, filtros, proveniência e condições por item.
- Contribuições Stack Exchange podem estar em CC BY-SA 2.5/3.0/4.0 conforme a data; revise atribuição e ShareAlike.
- Não armazenar nomes/e-mails pessoais, dados de conta, segredos, logs privados ou conversas privadas.
- Se a fonte for removida ou tiver licença questionada, bloquear novos usos e localizar amostras/artefatos derivados para análise.
- Pesquisar, ler ou baixar não significa que a Apollo aprendeu. Treinamento e avaliação verificáveis são necessários.

O coletor é uma primeira proteção, não parecer jurídico nem detector completo de dados sensíveis. A responsabilidade por licença/termos continua na revisão humana.
