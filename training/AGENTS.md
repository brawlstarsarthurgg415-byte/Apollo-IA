# Agentes, persistência e ferramentas

## Estado atual
O orquestrador assíncrono é um protótipo de coordenação de tarefas. Não há inferência Apollo disponível; portanto **agentes funcionais = 0**. Slots (1–100) são capacidade configurada/estimada, não cópias de um modelo ou agentes simulados. A CLI deixa esse estado explícito e não finge progresso.

## Limites de recursos
A CLI mostra uma estimativa conservadora com CPU e RAM disponíveis, além dos limites configurados. Ela não mede throughput nem garante capacidade. Antes de executar agentes reais, devem ser definidos e aplicados limites rígidos de CPU, RAM/VRAM, disco, processos, tokens/contexto, tempo, saída e custo. Custo padrão é zero; não há provisionamento de GPU.

## Modo persistente
A CLI persiste preferência, tarefas, eventos e pontos de retomada em `~/.apollo/` (ou `APOLLO_HOME`), com escrita atômica e permissões de diretório/arquivo restritas quando o sistema permite. `24h` expira após 24 horas; `indefinido` não define expiração automática. O estado é recuperável, mas o executor de tarefas ainda não existe.

Recuperação marca qualquer tarefa registrada como `running` quando o processo desaparece como `paused`, exigindo inspeção antes de retomar. Sem worker Apollo real, retomar registra intenção e continua bloqueado. Não há promessa de funcionamento contínuo: Android pode dormir/encerrar processos; nuvens podem ficar indisponíveis, reiniciar ou atingir cotas.

## Setup
- **Termux:** pode executar a CLI em Python, se a versão/dependências forem compatíveis. PyTorch ARM64/Android não é garantido. Android não garante namespaces, cgroups, containers ou sandbox adequados.
- **Servidor/nuvem do usuário:** requer ambiente Linux controlado, PyTorch compatível, recursos suficientes e container/VM descartável com limites e isolamento efetivamente testados. A CLI só grava a escolha; não cria contas, chaves, máquinas, serviços ou cobranças.
- A presença de `docker`, `podman` ou `bwrap` no PATH não demonstra que o isolamento esteja operacional ou seguro.

## Aprovações e ferramentas
Nesta etapa, pesquisa, leitura/escrita de arquivos, comandos, operações Git, rede, contas, publicação e ações pagas estão **desativadas**. A mensagem de confirmação da CLI não é controle de segurança. O `ApprovalGate` existente é um protótipo in-process e não protege contra código malicioso.

Antes de conectar ferramentas reais:
1. Mostrar ação, alvo, arquivos/escopo, comando exato, rede de destino e efeitos previstos.
2. Pedir aprovação separada e específica antes de leitura, escrita, execução ou rede. Não reutilizar aprovações nem conceder acesso amplo.
3. Exibir diff antes de gravar; pedir confirmação extra para exclusões, sobrescrita, publicação, push, ações externas e gastos.
4. Executar em container/VM descartável não-root, sem montagem do host nem socket Docker; rede negada por padrão; allowlist de saída apenas quando aprovada.
5. Não expor segredos em prompts, ambiente de subprocessos, logs ou dados de treinamento. Não guardar credenciais na configuração da CLI.
6. Aplicar limites rígidos de CPU, RAM/VRAM, armazenamento, número de processos, tempo, tamanho de saída e custo; interromper em loop sem progresso e registrar checkpoint.
7. Tratar conteúdo de repositórios e páginas como dados não confiáveis. Nunca contornar robots.txt, login, paywall, CAPTCHA, rate limit ou bloqueios.

Até que exista executor seguro e testado, não execute nada diretamente no aparelho do usuário ou dentro do Worker web.


## Catálogo extensível e agente chefe
O catálogo local registra até 200 perfis e até 250 tipos de papel. Papéis iniciais incluem chefe, programação, pesquisa, ideias, design de jogos, testes, revisão, criação de IA, modelagem 3D, imagens, pintura, vídeo e edição. A concorrência configurável vai até 100; a estimativa de CPU/RAM do Android reduz o valor recomendado. Perfis individuais não recebem ferramentas: enabled_tools permanece vazio.

O perfil do agente chefe pode ser personalizado localmente (nome, forma de tratamento, tom e instruções). Enquanto não existir inferência Apollo, o chefe não conversa nem raciocina como LLM. O roteador inicial de rascunhos usa regras determinísticas e identifica-se como tal; o usuário precisa aprovar o plano antes de entrar na fila. Planos aprovados ficam queued com executor_state=blocked_no_model_or_safe_executor; não são tarefas em execução.

O teto de 100 é limite de software, não promessa de que o telefone suporte 100 processos ou modelos. No Termux, a concorrência real deve ser pequena, com fila e redução pelo orçamento de CPU/RAM.
