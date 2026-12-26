# Apollo IA — desenvolvimento por etapas

## Objetivo
Construir um assistente de programação com modelo próprio, pesos aleatórios e treino do zero. Android/Termux é a plataforma de controle prioritária; servidor configurado pelo usuário é complementar. Sem pesos pré-treinados e sem APIs de inferência de terceiros.

## O que existe nesta branch
- [x] Decoder Transformer causal pequeno e tokenizer byte-BPE próprios.
- [x] Treino PyTorch com checkpoint/retomada e validação em split independente.
- [x] Manifests obrigatórios por arquivo, hash SHA-256 e filtro heurístico de quase-duplicatas.
- [x] Coletor público opt-in para arquivo de código individual, quarentena e revisão humana antes do treino.
- [x] CLI Apollo // Orbit em Python padrão para Termux, com instalador Android sem PyTorch.
- [x] Perfil local editável do agente chefe (nome, tratamento, tom e instruções).
- [x] Catálogo extensível, até 200 perfis, 250 papéis e concorrência configurável até 100.
- [x] Planos por regra, aprovação explícita, fila e dependências; execução permanece bloqueada.
- [x] Testes reais PyTorch, Worker, CLI Android, instalador, concorrência e dados.
- [ ] Validar instalação e UX diretamente no Galaxy S23+ com Termux (ainda não testado no aparelho).
- [ ] Treinar com corpus real, licenciado, revisado e grande.
- [ ] Implementar inferência própria Android e conectar ao agente chefe.
- [ ] Fazer benchmark independente por linguagem (Kotlin, Java, Flutter/Dart, React Native/TypeScript, Python etc.).
- [ ] Implementar executores/sandbox realmente isolados por ambiente; ferramentas continuam desativadas.
- [ ] Worker persistente supervisionado no Android e recuperação com execução real.

## Limites explícitos
- Agentes de IA funcionais: **0**. Perfis/slots e filas não são agentes inteligentes.
- O chefe ainda não conversa como LLM; roteamento de planos é heurística de palavras-chave.
- Os planos aprovados entram na fila, mas não executam nem criam arquivos.
- Ferramentas de leitura/escrita, comandos, rede genérica e Git estão desativadas. O Gate de aprovação é protótipo, não segurança.
- O modo persistente armazena estado, não mantém serviço em background. Android pode suspender/encerrar; servidores também podem ficar indisponíveis.
- Termux CLI usa biblioteca padrão Python. PyTorch no Android ARM64 não está confirmado.
- O teto de 100 não representa capacidade do telefone; limite prático depende de CPU/RAM/energia/temperatura.

## Sequência de evolução
1. Validar Termux e manter a CLI de baixo consumo.
2. Obter corpus revisado e reproduzível, com licença/proveniência por arquivo e splits por projeto.
3. Treinar modelos pequenos e medir qualidade de código com testes inéditos por linguagem.
4. Exportar e avaliar inferência própria no Android (ExecuTorch/XNNPACK é uma rota candidata, ainda não integrada).
5. Criar agente chefe LLM e só então ativar colaboração real entre agentes.
6. Implementar ferramentas em executor isolado verificado, com escopo mínimo, diffs, aprovação por ação e logs.
7. Escalar parâmetros e modalidades (imagem, vídeo, 3D/áudio) somente após arquitetura própria, dados autorizados e benchmarks.

## Computação
Consulte `training/SCALE_AND_MODALITIES.md`. Kaggle/Colab são experimentos interativos com recursos/cotas variáveis, não workers permanentes. Treino 10B está fora do telefone e não será iniciado sem autorização.
Nenhuma conta, GPU paga, serviço, deploy ou gasto foi iniciado.
