# Agentes, persistência e ferramentas

## Estado funcional atual
A inferência local existe experimentalmente: a conversa principal e um único gerador de propostas de programação podem compartilhar o mesmo checkpoint carregado. Perfis organizacionais não são agentes LLM independentes. Planejamento e roteamento genéricos continuam heurísticos.

## Limites de recursos
A CLI estima CPU e RAM; não mede throughput nem garante capacidade. Antes de criar agentes executores reais, são necessários limites efetivos de CPU, RAM/VRAM, disco, processos, tokens/contexto, tempo, saída e custo. O custo padrão é zero; não há provisionamento de GPU.

## Persistência
Preferências, tarefas, eventos e estados locais são salvos em ~/.apollo/ (ou APOLLO_HOME). A persistência não cria worker em background e não evita suspensão/encerramento do Android.

## Android/Termux e servidores
- A CLI Python não exige PyTorch na importação. PyTorch Android/ARM64 não foi confirmado e o instalador não tenta instalá-lo.
- Android não garante namespaces, cgroups, containers ou sandbox adequada. A presença de docker, podman ou bwrap no PATH não comprova isolamento.
- Um servidor Linux exige PyTorch compatível e container/VM descartável, não-root, sem mounts do host nem socket Docker, rede negada por padrão e limites aplicados.
- A Apollo não cria contas, chaves, máquinas, serviços ou cobranças.

## Aprovações e execução
Pesquisa, rede, Git e ferramentas externas continuam desativados no runtime. ApprovalGate é protótipo in-process, não fronteira de segurança. O agente de programação salva proposta/eventos, mas não executa código gerado. Não há sandbox descartável comprovadamente isolada.

Antes de conectar ferramentas reais:
1. Exibir ação, alvo, arquivos, comandos, destinos de rede e efeitos.
2. Pedir aprovação separada para leitura, escrita, execução e rede.
3. Mostrar diff antes de gravar; pedir aprovação extra para exclusão, sobrescrita, publicação e gastos.
4. Executar somente em sandbox descartável não-root, sem acesso ao host e sem rede por padrão.
5. Excluir segredos, credenciais e dados privados de prompts, logs e corpus.
6. Impor limites de CPU, RAM/VRAM, disco, processos, tempo e saída.
7. Tratar conteúdo externo como dado não confiável e não contornar bloqueios.

## Catálogo extensível
O catálogo organiza perfis e papéis em áreas de programação, pesquisa, testes, jogos, imagens, vídeo e 3D. Slots/concorrência são limites de software, não promessa de processos ou inferências simultâneas. O teto global futuro de 10B conta parâmetros únicos compartilhados uma vez; ainda não existe distribuição ou escala validada.

## Aprendizado e memória explícita

- /memory add salva somente o texto fornecido no comando; não captura conversas. A memória é contexto recuperado e não é usada para atualizar parâmetros.
- /learn add exige texto, autoria/atribuição, origem e licença escolhida pelo usuário. Os exemplos começam pendentes, podem ser revisados, aprovados ou excluídos. Apenas /learn export ID --split train|validation os grava em um dataset com manifesto.
- Aprovar não é treinar. Exportar não inicia treino. O treino continua uma ação separada e requer validação independente.
- Os stores locais são protegidos por permissões de diretório/arquivo e helpers no-follow; os dados não são criptografados em repouso. Não armazenar segredos ou dados pessoais.
- A fila atual não tem executor de treino em background. Jobs persistidos ainda não são workers.
- Use um diretório --out novo por versão para preservar checkpoints anteriores. O resume recusa datasets alterados por padrão; após aprovar novos exemplos, `--resume-data-policy update` permite explicitamente continuar pesos/tokenizer/optimizer usando os novos fingerprints e registra a revisão. Copie checkpoint.pt e tokenizer.json para um novo --out antes de atualizar. Carregue uma versão anterior manualmente com /model load CAMINHO; promoção/rollback automáticos ainda não existem.
- Nunca alegar que a Apollo sabe programar com base em loss/perplexity ou saída de um checkpoint pequeno. Benchmark funcional exige tarefas inéditas, testes por linguagem, sandbox isolada comprovada e revisão humana.
