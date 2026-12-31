# Decisões técnicas — Apollo IA

## Modelo próprio
O protótipo é um decoder Transformer causal em PyTorch com pesos aleatórios e tokenizer byte-BPE do projeto. Não carrega pesos pré-treinados e não chama APIs de inferência externas. A configuração padrão é pequena e não demonstra competência de programação. O Worker web serve a interface/autenticação, não hospeda o treino ou inferência pesada.

## Android/Termux primeiro
A CLI `Apollo // Orbit` usa Python padrão e não importa PyTorch. O instalador `bash termux-install.sh` instala somente Python via `pkg`, se necessário, e abre a CLI. Preferências e catálogo ficam em `~/.apollo/`. O CI testa sintaxe do instalador, import da CLI sem PyTorch e testes com deteção Termux simulada; a instalação no Galaxy S23+ ainda precisa de teste físico.
PyTorch para Android/Termux ARM64 não é presumido compatível. Para inferência Android futura, ExecuTorch AAR com ABI arm64-v8a e XNNPACK pode ser investigado; bindings Java/Kotlin têm partes experimentais, e export/operators/memória/desempenho do modelo Apollo precisam ser validados. Não está integrado.

## Dados: entrada não significa autorização para treino
`training/data/sources.jsonl` registra origem, URL, revisão, licença SPDX, atribuição e aprovações humanas. `prepare_data.py collect` baixa um arquivo específico em host permitido, com HTTPS, robots.txt, limite de tamanho, rate limit e sem contornar bloqueios. Não é crawler. A caixa `data/inbox/` é ignorada pelo Git.

Download cria item pendente. Promoção para treino/validação exige revisão humana. Cada arquivo dos splits precisa de manifesto com origem, projeto, licença allowlisted, atribuição, URL, revisão, hash, arquivo e human_reviewed true. O treino recusa manifesto ausente/incompleto, hash divergente, arquivo sem registro, mesmo projeto/source_id entre splits, duplicatas exatas e possíveis quase-duplicatas via SimHash. O filtro é heurístico, não prova ausência de vazamento; revisão humana permanece necessária. O tokenizer é treinado exclusivamente no split de treino.

## Validação e treino
Sem validação independente suficiente, o treino termina com erro; não recicla trechos de treino. Checkpoint guarda hashes dos dois splits e estado do modelo/otimizador/RNG. Loss/perplexity medem modelagem de linguagem, não qualidade de código; precisamos de benchmark independente, compilação/testes por linguagem e revisão humana.

## Agente chefe, papéis e equipe
Preferências do chefe (nome, forma de tratamento, tom e instruções) ficam no config local e não concedem permissões. Catálogo suporta 200 perfis e 250 papéis; concorrência configurável até 100, reduzida pela estimativa de CPU/RAM. Papéis iniciais cobrem programação, pesquisa, ideias, game design, testes, revisão, IA, 3D, imagens, pintura, vídeo e edição. Instruções por perfil e ferramenta habilitada permanecem vazias até executor seguro.

O chefe ainda não é LLM. O roteador de plano por palavras-chave é uma heurística explícita; o usuário aprova o plano e tarefas são enfileiradas com dependências e workspaces exclusivos. **Agentes IA ativos = 0**. Não há execução de tarefas nem consolidação de resultados reais enquanto não existir inferência e executor.

## Browser e pesquisa
Obscura tem licença Apache-2.0 e atividade recente, mas release consultada entrega Linux AArch64 e não Android/Termux. Executa JS não confiável e requer isolamento do sistema operacional; não foi integrado. Alternativas Android futuras: WebView para exibição controlada ou Custom Tabs para navegação pelo browser do usuário. Coletor atual é apenas de arquivos de código individuais, não browser/pesquisa geral. Nunca contornar login, paywall, CAPTCHA, robots, rate limits ou bloqueios.

## Segurança e persistência
Leitura/escrita de arquivos, shell, Git, pesquisa web genérica e rede permanecem desligadas. ApprovalGate é protótipo em memória e não é uma fronteira de segurança. Não executar no aparelho antes de sandbox Android apropriada e testada; não supor namespaces/Docker/cgroups no Termux. Servidor exigiria VM/container descartável, não-root, sem host mounts/Docker socket/segredos, rede negada por padrão e limites duros.

Persistência grava preferências/tarefas/checkpoints; não cria serviço Android ou worker background. Termux pode suspender/encerrar; servidores podem reiniciar/ficar offline. Não prometer 24/7.

## Escala e custos
Ver `training/SCALE_AND_MODALITIES.md` para 10B, memória, H100, preços de referência, Kaggle e Colab. Não há treino 10B, GPU paga ou provisionamento sem aprovação.
