# Apollo IA

> Apollo IA é um projeto da marca **Apollo Code**.

Apollo é um projeto experimental para desenvolver um assistente de programação com **modelo próprio**, pesos inicializados aleatoriamente e treinamento do zero. Não usa modelos pré-treinados nem APIs de inferência de terceiros.

## Alvo principal: Android
A CLI Apollo // Orbit é Python puro e foi desenhada para Termux. Com o repositório clonado na branch `feat/apollo-web-v1`, execute na raiz:

```bash
bash termux-install.sh
```

O script instala apenas Python por `pkg`, se necessário, e não instala PyTorch, containers, modelos ou serviços. A instalação precisa ser validada diretamente no Galaxy S23+; os testes do CI ainda são executados em Linux e simulam a deteção do Termux.

## Estado real
- Tokenizer byte-BPE e Transformer causal em PyTorch, com pesos aleatórios.
- Treino next-token com checkpoint/retomada, validação independente e manifestos obrigatórios por arquivo.
- CLI local com setup guiado, preferências do agente chefe, papéis extensíveis, catálogo até 200 perfis e concorrência configurável até 100.
- Planos por regras de palavras-chave, com aprovação humana, fila, dependências e workspaces exclusivos. **Isso ainda não é um agente chefe LLM.**
- Sem checkpoint carregado, a inferência fica inativa. Com um checkpoint próprio, a conversa principal e um agente programming de geração de propostas usam o mesmo modelo; o código gerado aguarda revisão humana e validação isolada.
- Ferramentas de leitura/escrita, comandos, Git e rede genérica desativadas; nenhum executor/sandbox de produção.
- Sem corpus externo nesta PR. O modelo não tem competência de programação demonstrada.
- Nenhuma conta, GPU paga, serviço publicado ou despesa foi criada.

## Configuração e equipe
Na CLI: `/profile name TEXTO`, `/profile calls TEXTO`, `/profile tone TEXTO`, `/profile instructions TEXTO`; `/roles`; `/role add ID descrição`; `/agent add PAPEL NOME --instructions TEXTO`; `/agents 1..100`; `/plan draft TAREFA`; `/plan approve ID`; `/plan reject ID`; `/team`; `/persist on 24h`; `/persist on indefinido`; `/persist off`.

A equipe de 100 representa apenas limite de software. Capacidade estimada por CPU/RAM do Android será muito menor; agentes permanecem inativos até existir modelo e executor. Persistência guarda estado e recuperação, não cria serviço background.

## Arquitetura-alvo
A visão de IA principal + IA divisora + agentes executores, o plano incremental, o contrato de tarefas/progresso e a contagem global compartilhada de até 10B parâmetros estão documentados em [training/ARCHITECTURE_TEAM.md](training/ARCHITECTURE_TEAM.md). Essa arquitetura é uma meta, não uma funcionalidade pronta; não há alocação fixa de parâmetros nem promessa de 100 agentes simultâneos.

## Agentes funcionais
Leia training/README.md. Em ambiente Python/PyTorch compatível, carregue um checkpoint com /model load CAMINHO; use /chat TEXTO para conversar e /agent run programming "TAREFA" para gerar uma proposta local. O agente não executa o código; ele aguarda revisão e validação isolada.

## Dados e treinamento
Leia `training/DATA_SOURCES.md`. Coleta é opt-in, um arquivo individual por vez, em hosts/HTTPS permitidos, respeitando robots/termos/limites. Download não autoriza treino: cada arquivo precisa revisão e promoção explícita. Todo arquivo precisa de manifesto com hash e proveniência; sem manifesto completo, o treinamento falha.

## Modelo 10B e multimodalidade
Leia `training/SCALE_AND_MODALITIES.md`. 10B está fora do telefone e exige infraestrutura especializada. O Studio experimental oferece apenas saídas textuais SVG e storyboard via o mesmo ApolloLM; Pillow/FFmpeg renderizam o storyboard. Não há modelo neural especializado de imagem, vídeo, pintura ou 3D, nem gerador de malha 3D treinado.

## Obscura
Leia `training/BROWSER_RESEARCH.md`. Não foi integrado por falta de build/runtime Termux/Android documentado e necessidade de isolamento de sistema operacional. WebView/Custom Tabs são alternativas futuras para leitura assistida.

Nenhum servidor será criado e nenhum recurso será pago ou publicado sem autorização.

## Apollo Studio AI experimental (computador)

O Studio agora chama o checkpoint Apollo local em três etapas reais: programação, arte vetorial SVG e direção/storyboard de vídeo. Os três papéis compartilham o mesmo ApolloLM treinado do zero; ainda não existem pesos especializados de imagem ou vídeo. Cada etapa grava prompt, texto bruto do modelo, métricas, ferramentas, validação e hash. Não há fallback para o antigo gerador de templates.

Inicie com um checkpoint que já exista no computador:

```bash
python -m experimental.studio_server --checkpoint caminho/para/checkpoint.pt
```

Ou defina `APOLLO_CHECKPOINT`. O servidor usa localhost:8765. Requer PyTorch compatível com seu checkpoint, Python 3.10+, Pillow e FFmpeg para renderizar o storyboard em MP4. Node.js é opcional e, quando presente, `node --check` apenas analisa sintaxe; não executa código. Veja [experimental/README.md](experimental/README.md).

**Limite atual:** o checkpoint sintético de CI tem somente 12 passos e foi treinado para validar o pipeline, não para aprender geração de jogos, SVG ou anúncios. O Studio se recusa a inventar os artefatos quando o modelo não produz texto válido. O MP4 é desenhado por Pillow/FFmpeg a partir de um storyboard que precisa vir do modelo; isso não é um modelo de vídeo. A jogabilidade não é executada nem validada pelo Studio.

## Treinar no Kaggle (gratuito)
O notebook autocontido training/kaggle/Apollo_Kaggle_Zero_Cost.ipynb treina e avalia um modelo pequeno iniciado do zero, usa GPU gratuita quando disponível (ou CPU), salva checkpoints retomáveis e não baixa pesos/pacotes nem usa APIs de inferência. Guia: training/KAGGLE.md. A GPU gratuita depende de disponibilidade e quota; nenhum recurso pago é utilizado ou provisionado.


## Evidência de capacidade atual
A CI executa o Studio contra um checkpoint real criado no próprio job, iniciado do zero. No probe registrado em 30/12/2026, o checkpoint tinha 7.064 parâmetros e 12 passos; as três chamadas (programação, SVG e storyboard) retornaram tokens, mas todas foram recusadas como texto inútil (substituição UTF-8/repetição). Resultado: **zero artefatos criativos válidos**. O probe comprova que o Studio carrega o ApolloLM e chama cada papel, não que o modelo saiba programar ou criar mídia. O relatório completo fica no artifact `apollo-studio-ai-trace` da GitHub Actions.


## Treino experimental do Apollo Studio — Flappy Bird 3D

A versão experimental tem um treino adicional, separado do smoke test de 12 passos. Ele prepara um currículo original AI-assisted da Apollo sob MIT (sem trechos copiados de terceiros), gera manifestos com hashes e commit de origem fixado, declara `human_reviewed=false`, cria treino e validação com projetos separados e preserva tarefas inéditas e treina o modelo aleatório no CPU gratuito do runner público do GitHub Actions. A primeira tentativa real expôs prompt maior que contexto 256; a configuração seguinte amplia o contexto para 512 e repete a avaliação com o checkpoint final. O job também chama o próprio Apollo Studio no pedido Flappy Bird 3D, guarda saídas brutas, IDs de tokens, ferramentas, validações e artefatos que realmente surgirem.

Para reproduzir em computador com Python 3.11, PyTorch e Pillow instalados, FFmpeg disponível e checkout da branch experimental:

```bash
REVISION="$(git rev-parse HEAD)"
python -m experimental.studio_training_run \\
  --revision "$REVISION" \\
  --workspace training/runs/studio-flappy \\
  --first-steps 1200 \\
  --extra-steps 800
```

O runner atual usa o currículo prompt/resposta v5, com loss somente sobre tokens da resposta e EOS, checkpoints/validação a cada 10 passos e limite inicial de 120 passos. O primeiro piloto executa apenas a tarefa inédita simples Jardim Aurora depois de selecionar o checkpoint; Flappy fica adiado até revisarmos esse resultado. Para Flappy numa rodada posterior, não habilite `--include-flappy` antes dessa revisão.

O arquivo resultante será `training/runs/studio-sft-v5/apollo-studio-sft-v5-small-experiment.zip`; ele contém checkpoint melhor/mais recente, tokenizer, currículo e manifests, validação, traces e saídas realmente geradas. Não use loss de validação como prova de capacidade criativa.

Para abrir o Studio com o checkpoint final:

```bash
python -m experimental.studio_server \\
  --checkpoint training/runs/studio-flappy/training/apollo-studio-model/checkpoint.pt
```

O servidor só aceita POSTs da própria origem em loopback e não emite CORS. O HTML gerado é entregue como download; análise estática e `node --check` não são sandbox e o código não é executado.


### Resultado observado em 30/12/2026 — primeira rodada de aprendizado real

O runner gratuito CPU concluiu 1.200 passos e retomou o mesmo checkpoint por mais 800 (2.000 no total), com inicialização aleatória, sem pesos pré-treinados e sem API de inferência externa. Arquitetura: 165.632 parâmetros únicos, width 64, 2 camadas, 4 cabeças, contexto 512. O corpus AI-assisted tinha apenas 3 documentos de treino/29.972 bytes e 3 projetos separados de validação/10.334 bytes; o pedido Flappy ficou em avaliação inédita.

- Perda independente de validação: 2,496 no passo 1.200 e 1,749 no passo 2.000; perplexidade final 7,58. Esses números não demonstram habilidade criativa.
- Cinco tarefas inéditas de programação: 5 respostas de texto, 0 blocos Python com sintaxe válida, 0 testes funcionais executados.
- Flappy: duas tentativas (passos 1.200 e 2.000); programação produziu texto incoerente e falhou na estrutura HTML; imagem não produziu SVG completo; vídeo não produziu JSON válido. Zero de três artefatos válidos; nenhum MP4 foi renderizado.
- O contexto agora foi suficiente: os prompts efetivos tiveram 438–487 tokens dentro da janela de 512, sem truncamento. Portanto o segundo fracasso não foi o overflow da primeira rodada; foi qualidade/coerência da geração.
- Os rastros mantêm texto bruto, IDs dos tokens, prompts, métricas e erros. Os traces deste run antecedem a correção do registro de ferramentas: a lista `tools` aparece vazia nas falhas, mas os erros identificam o gate que foi chamado. O código atual já registra o gate tentado e tem teste de regressão para isso.

O pacote ZIP dessa execução contém o checkpoint e tokenizer, fontes e manifestos, validação, duas avaliações inéditas, duas tentativas e saídas brutas. Não contém um jogo, capa, storyboard ou anúncio final, pois a Apollo ainda não conseguiu criá-los.
