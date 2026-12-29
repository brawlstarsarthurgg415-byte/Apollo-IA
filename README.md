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
Leia `training/SCALE_AND_MODALITIES.md`. 10B está fora do telefone e exige infraestrutura especializada. Imagem, vídeo, pintura e 3D precisam de modelos e datasets próprios; nenhum gerador visual está implementado.

## Obscura
Leia `training/BROWSER_RESEARCH.md`. Não foi integrado por falta de build/runtime Termux/Android documentado e necessidade de isolamento de sistema operacional. WebView/Custom Tabs são alternativas futuras para leitura assistida.

Nenhum servidor será criado e nenhum recurso será pago ou publicado sem autorização.

## Apollo Studio experimental (computador)

Para testar um fluxo prático que gera um pequeno jogo arcade WebGL, capa vetorial e anúncio MP4 local, sem depender do checkpoint Apollo:

    python -m experimental.studio_server

Abra http://127.0.0.1:8765/ se o navegador não iniciar sozinho. Requer Python 3.10+ e FFmpeg para o MP4; não exige PyTorch, npm, chaves ou APIs externas. O Studio fica em localhost e grava em experimental/outputs/. Veja [experimental/README.md](experimental/README.md).

**Proveniência:** o jogo vem de um template paramétrico local, a capa é SVG por regras e o vídeo é renderizado em quadros PPM e codificado pelo FFmpeg. Nenhum dos três é gerado pelo modelo Apollo; não há ainda agentes de programação, imagem ou vídeo baseados em modelos treinados.

## Treinar no Kaggle (gratuito)
O notebook autocontido training/kaggle/Apollo_Kaggle_Zero_Cost.ipynb treina e avalia um modelo pequeno iniciado do zero, usa GPU gratuita quando disponível (ou CPU), salva checkpoints retomáveis e não baixa pesos/pacotes nem usa APIs de inferência. Guia: training/KAGGLE.md. A GPU gratuita depende de disponibilidade e quota; nenhum recurso pago é utilizado ou provisionado.
