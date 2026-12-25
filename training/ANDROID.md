# Apollo no Android — Termux primeiro

## Alvo
A CLI Apollo // Orbit é Python puro e roda no Termux sem PyTorch. Terminal, preferências, catálogo de papéis/agentes e fila local ficam em ~/.apollo/. Não é necessário servidor para controlar essa parte.

## Instalação
Com o repositório clonado na branch feat/apollo-web-v1, execute na raiz:
    bash termux-install.sh

O script verifica Termux e instala apenas Python pelo `pkg` se necessário. Não instala PyTorch, containers ou sandbox.

O instalador não instala containers, não baixa modelos, não cria contas e não configura servidor.

## Compatibilidade
- CLI, perfil, papéis, perfis e rascunhos: biblioteca padrão Python.
- Treino PyTorch em Termux ARM64: não verificado/não presumido. PyTorch desktop não fornece automaticamente wheels Android.
- Inferência nativa futura: avaliar ExecuTorch e AAR Java/Kotlin arm64-v8a com XNNPACK CPU. Exige app Android, export do modelo e testes de operadores/desempenho; não está integrado.
- Treino 10B: não cabe na memória/energia/térmica do telefone.
- Sandbox: Termux não é presumido como Linux com namespaces, Docker, cgroups ou VM. Ferramentas shell/edição Git permanecem desativadas.

## Persistência
O estado local é salvo e tarefas interrompidas podem ser retomadas como pendentes/pausadas, mas não existe serviço Android/worker autônomo. Bateria, Doze, encerramento do processo e reinicialização podem parar o trabalho. Nuvem também pode reiniciar, atingir cotas ou ficar indisponível.

## Servidor complementar
Um servidor só é opção futura e deve ser configurado manualmente. Requer Linux suportado, CPU/RAM/GPU suficientes, armazenamento, acesso remoto e isolamento container/VM com testes próprios. A CLI não provisiona nem contrata nada.
