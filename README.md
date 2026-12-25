# Apollo IA

Apollo é um projeto experimental para desenvolver um assistente de programação com **modelo próprio**, pesos inicializados aleatoriamente e treinamento do zero. Não usa modelos pré-treinados nem APIs de inferência de terceiros.

## Estado real desta branch
- Tokenizer byte-BPE e Transformer causal em PyTorch.
- Treino next-token com checkpoints retomáveis e validação em diretório independente.
- CLI própria em `training/apollo/cli.py`, com configuração guiada e estado local persistente.
- Pipeline de ingestão controlada de fontes públicas: um arquivo exato por vez, revisão de licença/termos/robots e triagem de segredos/dados pessoais.
- **O modelo não tem competência de programação demonstrada.** Um treino de fumaça pequeno valida o pipeline, não a qualidade das respostas.
- Agentes de IA, inferência própria conectada e ferramentas de leitura/escrita/comandos/repositórios permanecem desativados.
- Nenhuma conta, instância, serviço publicado ou recurso pago é criado pela Apollo.

## Requisitos
Python 3.10+ e PyTorch compatível com o sistema. No Termux ARM64, a disponibilidade do PyTorch depende da versão do Android, Python e wheels disponíveis; não é garantida. Termux não oferece automaticamente namespaces, containers ou sandbox de segurança.
Servidor próprio: Linux suportado, memória/CPU/GPU suficiente e isolamento de container/VM realmente testado. Ter Docker/Podman instalado, por si só, não prova isolamento.

## Terminal
No diretório do projeto:

```bash
cd training
python -m apollo.cli
```

Primeiro uso: escolha Termux ou servidor/nuvem que você mesmo configurará. O setup grava apenas uma preferência local. Comandos principais: `/status`, `/agents 1`, `/agents 10`, `/agents 20`, `/persist on 24h`, `/persist on indefinido`, `/persist off`, `/task texto`, `/pause`, `/resume`, `/stop`, `/tools`.

A contagem configura slots solicitados; não cria modelos/agentes funcionais. Até existir inferência Apollo e executor isolado, agentes funcionais e ferramentas reais são zero. A persistência atual guarda configuração, tarefas e pontos de retomada, mas não executa trabalho autônomo em background.

## Dados e treinamento
Leia `training/DATA_SOURCES.md`. A coleta externa é explícita, limitada a URLs HTTPS de arquivos individuais em hosts permitidos e nunca contorna robots.txt, autenticação, paywall, CAPTCHA ou bloqueios. Baixar não autoriza treinamento: use a revisão humana para promover arquivos para treino ou validação independente.

Com arquivos aprovados, separados por projetos/fontes:

```bash
cd training
python -m pip install -r requirements.txt
python prepare_data.py collect --source-id ID-DA-FONTE
python prepare_data.py review
python train.py --data data/corpus --validation-data data/validation --steps 200
python evaluate.py --data data/corpus --validation-data data/validation --checkpoint runs/apollo-small/checkpoint.pt
```

O treino recusa validação ausente, pequena demais, duplicada ou da mesma fonte/projeto. O tokenizer é ajustado somente no treino. Não use os exemplos de teste como corpus de produção.

## Segurança e execução contínua
Aprovações na CLI são apenas intenção/controle de interface, não uma fronteira de segurança. Ferramentas reais só devem ser ligadas depois de sandbox descartável verificada, privilégios mínimos, rede negada por padrão, proteção de segredos e limites duros de CPU/RAM/disco/processos/tempo. Essa infraestrutura não está implementada nesta etapa.

Nem Termux nem nuvem garantem execução ininterrupta: o Android pode suspender ou encerrar o processo, e um servidor pode reiniciar ou ficar indisponível. O modo persistente atual salva estado e recupera registros interrompidos; não faz o modelo trabalhar sem um worker real.

Consulte `training/README.md`, `training/AGENTS.md` e `training/DATA_SOURCES.md`.


## Android primeiro

A CLI Apollo // Orbit usa a biblioteca padrão do Python e foi desenhada para rodar no Termux sem instalar PyTorch. Veja training/ANDROID.md. O perfil e o catálogo da equipe ficam em ~/.apollo/, separados das tarefas.

Comandos novos: /profile name TEXTO, /profile calls TEXTO, /profile tone TEXTO, /profile instructions TEXTO; /roles; /role add ID descrição; /agent add PAPEL NOME; /agents 1..100; /plan draft TAREFA; /plan approve ID; /plan reject ID; /team.

Os planos são sugestões determinísticas por palavras-chave e exigem aprovação. Não há agente chefe LLM: inferência própria permanece indisponível. Até haver modelo e executor seguro, agentes funcionais continuam em zero; planos aprovados apenas entram na fila, sem execução simulada.

Consulte training/SCALE_AND_MODALITIES.md e training/BROWSER_RESEARCH.md.
