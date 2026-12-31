"""Apollo // Orbit terminal. A local control panel, not a running AI agent."""
import argparse
import shlex
import sys
from pathlib import Path
from apollo.profile import get_profile, update_profile
from apollo.learning import LocalMemoryStore, TrainingExampleStore
from apollo.training_worker import TrainingBackgroundWorker
from apollo.dataset import ALLOWED_LICENSES
from apollo.team import AgentCatalog
from apollo.agent_runtime import ProgrammingAgent
from apollo.code_graph import (
    build_graph, save_graph, load_graph, query_graph, locate_files,
    impact_analysis, task_context, graph_file_for, ensure_graph_current, GraphStaleError,
)

from apollo.devices import detect_accelerators, optional_torch, resolve_device_plan, print_device_plan
from apollo.runtime import (
    PersistentJobStore, estimate_worker_slots, inspect_environment, is_termux,
    load_config, persistence_state, save_config, set_persistence,
)

CYAN = "\033[96m"
BLUE = "\033[94m"
RESET = "\033[0m"


def styled(value, color, enabled):
    return f"{color}{value}{RESET}" if enabled else value


class ApolloShell:
    def __init__(self, color=True):
        self.color = color and sys.stdout.isatty()
        self.config = load_config()
        self.env = inspect_environment()
        self.jobs = PersistentJobStore()
        self.team = AgentCatalog(self.jobs.directory)
        self.memory = LocalMemoryStore(self.jobs.directory)
        self.learning_examples = TrainingExampleStore(self.jobs.directory)
        self.training_worker = TrainingBackgroundWorker(
            home=self.jobs.directory, training_dir=Path(__file__).resolve().parents[1]
        )
        self.inference = None
        self.chat_history = []
        self.last_failed_chat = None

    def banner(self):
        print(styled(r"""
   /\\   APOLLO // ORBIT
  /  \\  TERMINAL WORKSPACE
 / /\\ \\ modelo próprio • permissões explícitas
/_/  \\_\\ estado experimental
""", CYAN, self.color))

    def setup(self):
        print("\nPrimeiro uso — onde a Apollo deverá funcionar?")
        print("  1) Termux neste Android")
        print("  2) Servidor/nuvem que você mesmo configurará")
        print("  3) Sair sem configurar")
        choice = input("Apollo setup [Enter=Termux]> ").strip() or ("1" if is_termux() else "")
        if choice == "3":
            print("Configuração adiada. Nenhuma conta ou serviço foi criado.")
            return
        if choice == "1":
            if not is_termux():
                print("Aviso: este processo não parece estar no Termux.")
            print("Termux requer Python; PyTorch ARM64/Android pode não ter wheel compatível.")
            print("Android não garante namespaces, containers ou isolamento adequado.")
            self.config["runtime_mode"] = "termux"
        elif choice == "2":
            print("Servidor requer Linux suportado, Python/PyTorch e recursos sob seu controle.")
            print("Container/VM descartável, não-root, rede negada e limites devem ser testados.")
            print("Encontrar Docker/Podman instalado não comprova isolamento.")
            print("A Apollo não criará contas, chaves, máquinas, serviços ou cobranças.")
            self.config["runtime_mode"] = "server"
        else:
            print("Escolha inválida.")
            return
        if input("Salvar somente essa preferência local? [s/N] ").strip().lower() == "s":
            self.config["setup_completed"] = True
            save_config(self.config)
            print("Preferência salva localmente.")
        else:
            print("Preferência descartada.")

    def status(self):
        _, persistence = persistence_state(self.config)
        slots, reason = estimate_worker_slots(self.config, self.env)
        print("\nAPOLLO // STATUS")
        print(f"Ambiente: {'Termux' if self.env['termux_detected'] else self.config.get('runtime_mode') or 'não configurado'}")
        print(f"CPU: {self.env['cpu_count']} | RAM disponível estimada: {self.env['available_memory_mb'] or 'indisponível'} MB")
        print(f"Isolamento: {self.env['isolation']} — binários detectados não são validação")
        print("IA principal: " + ("ativa (checkpoint local carregado)" if self.inference else "inativa (use /model load)."))
        if self.config.get("model_checkpoint"):
            print("Checkpoint configurado: " + str(self.config["model_checkpoint"]))
        team = self.team.snapshot()
        functional = 1 if self.inference is not None else 0
        print(f"Agentes IA funcionais nesta sessão: {functional} | perfis: {team['registered_agents']}/200 | concorrência configurada: {team['concurrency_limit']}/100 | capacidade estimada: {slots}")
        print("Agente programming: " + ("gerador de propostas ativo; execução ainda bloqueada" if functional else "inativo; requer checkpoint local carregado."))
        print(f"Planos aguardando aprovação: {team['pending_plans']} | tarefas na fila sem executor: {team['queued_tasks']}")
        print(reason)
        print("Ferramentas reais: desativadas | rede: desativada")
        print(f"Persistência: {persistence} | execução contínua: não garantida")
        print(f"Limites: RAM={self.config.get('memory_budget_mb', 1024)} MB; CPU={self.config.get('cpu_budget', self.env['cpu_count'])}; tempo={self.config.get('max_runtime_seconds', 3600)}s; teto de gasto: $" + f"{self.config.get('max_cost_usd', 0):.2f}")
        print(f"Tarefas salvas: {len(self.jobs.state['jobs'])}")
        self.gpu(["status"])

    def agents(self, args):
        if len(args) != 1:
            raise ValueError("Uso: /agents 1..100")
        count = int(args[0])
        if not 1 <= count <= 100:
            raise ValueError("Escolha de 1 a 100 slots.")
        self.config["requested_agents"] = count
        self.config["max_worker_slots"] = count
        save_config(self.config)
        self.team.set_concurrency(count)
        capacity, reason = estimate_worker_slots(self.config, self.env)
        print(f"Concorrência configurada: {count}; capacidade estimada neste Android: {min(count, capacity)}.")
        print("Agente programming: " + ("gerador de propostas ativo; sem execução/testes" if self.inference is not None else "inativo; carregue um checkpoint."))
        print(reason)

    def profile(self, args):
        current = get_profile(self.config)
        if not args or args[0].lower() == "show":
            print("Perfil local do agente chefe:")
            for key, value in current.items():
                print(f"  {key}: {value or '(vazio)'}")
            print("Uso: /profile name|calls|tone|instructions TEXTO")
            return
        if len(args) < 2:
            raise ValueError("Informe campo e texto.")
        update_profile(self.config, args[0].lower(), " ".join(args[1:]))
        save_config(self.config)
        print("Preferências salvas em ~/.apollo/config.json.")
        print("Elas não alteram permissões, aprovações, ferramentas ou limites.")

    def roles(self):
        print("Papéis cadastrados:")
        for key, value in sorted(self.team.state["roles"].items()):
            print(f"  {key}: {value}")
        print("Novo papel: /role add ID descrição")

    def agent(self, args):
        if len(args) < 3 or args[0].lower() != "add":
            raise ValueError("Uso: /agent add PAPEL NOME [--instructions TEXTO]")
        role = args[1]
        remaining = args[2:]
        instructions = ""
        if "--instructions" in remaining:
            marker = remaining.index("--instructions")
            instructions = " ".join(remaining[marker + 1:])
            remaining = remaining[:marker]
        name = " ".join(remaining)
        if not name:
            raise ValueError("Informe um nome para o perfil.")
        agent = self.team.register_agent(role, name, instructions)
        print(f"Perfil {agent['id']} ({agent['role']}) cadastrado.")
        print("Ainda não é um agente de IA ativo; ferramentas disponíveis: nenhuma.")

    def role(self, args):
        if len(args) < 3 or args[0].lower() != "add":
            raise ValueError("Uso: /role add ID descrição")
        self.team.register_role(args[1], " ".join(args[2:]))
        print(f"Papel {args[1]} cadastrado.")

    def _graph_root(self):
        configured = self.config.get("code_graph_project_root")
        return Path(configured).expanduser() if configured else Path(__file__).resolve().parents[2]

    def _graph_path(self, root=None):
        return graph_file_for(self.jobs.directory, root or self._graph_root())

    def _load_code_graph(self):
        path = self._graph_path()
        if not path.exists():
            return None
        graph = load_graph(path)
        return ensure_graph_current(graph, self._graph_root())

    def _code_graph_context(self, task):
        try:
            return task_context(self._load_code_graph(), str(task), limit=1800)
        except GraphStaleError as exc:
            return f"Mapa desatualizado ({exc}); contexto do mapa bloqueado. Execute /graph update."
        except (OSError, ValueError, TypeError) as exc:
            return f"Grafo local indisponível ({type(exc).__name__}); use leitura direta dos arquivos e não assuma relações."

    def _report_graph_prompt(self):
        details = getattr(self.inference, "last_prompt", {})
        if not isinstance(details, dict):
            return
        status = details.get("code_graph_status")
        if status == "included":
            print("Contexto do grafo incluído no prompt do modelo; isso não comprova melhora de qualidade.")
        elif status == "removed_for_context":
            print("Contexto do grafo REMOVIDO por falta de espaço; o modelo não o recebeu.")
        elif status == "unavailable":
            print("Grafo não utilizado: mapa ausente ou desatualizado; consulte os arquivos diretamente.")
        elif status == "empty":
            print("Nenhum contexto de grafo foi fornecido.")
        elif status == "not_provided":
            print("Esta chamada não recebeu contexto de grafo.")

    def graph_command(self, args):
        if not args:
            raise ValueError("Uso: /graph map [CAMINHO] | update | query TEXTO | locate TEXTO | impact ARQUIVO")
        action = args[0].lower()
        if action in {"map", "update"}:
            root = Path(" ".join(args[1:])).expanduser() if len(args) > 1 else self._graph_root()
            graph = build_graph(root)
            path = save_graph(graph, graph_file_for(self.jobs.directory, root))
            self.config["code_graph_project_root"] = str(Path(root).resolve())
            save_config(self.config)
            print(f"Grafo atualizado: {path}")
            print(f"Arquivos={graph['file_count']} | nós={graph['node_count']} | relações={graph['edge_count']}")
            print(f"Fingerprint={graph['project_fingerprint']}")
            print(f"Fonte: {graph.get('generator', 'gerador desconhecido')}.")
            print("Graphify oficial indisponível neste runtime; /graph usa o fallback AST local.")
            print("EXTRACTED vem da sintaxe; INFERRED são hipóteses e exigem conferência no arquivo e na linha.")
            if graph["warnings"]:
                print(f"Avisos/arquivos ignorados: {len(graph['warnings'])}; use /graph query para consultar o mapa.")
            return
        try:
            graph = self._load_code_graph()
        except GraphStaleError as exc:
            print(f"Mapa desatualizado: {exc}. Execute /graph update; nenhuma relação antiga foi exibida.")
            return
        if graph is None:
            raise FileNotFoundError("Mapa ausente. Execute /graph map [CAMINHO] primeiro.")
        query = " ".join(args[1:]).strip()
        if not query:
            raise ValueError("Informe um termo ou caminho para a consulta.")
        if action == "query":
            result = query_graph(graph, query)
            for node in result["matches"]:
                print(f"{node['kind']}: {node.get('qualified_name') or node.get('path')} — {node.get('path')}:{node.get('line', 1)}")
            for edge in result["edges"]:
                print(f"{edge['status']} {edge['relation']}: {edge['source']} -> {edge['target']} [{edge['evidence']}]")
        elif action == "locate":
            paths = locate_files(graph, query)
            print("\n".join(paths) if paths else "Nenhum arquivo correspondente no grafo.")
        elif action == "impact":
            impact = impact_analysis(graph, query)
            if not impact["found"]:
                print("Arquivo não encontrado no grafo.")
                return
            if impact.get("ambiguous"):
                print("Caminho ambíguo; nenhum impacto foi combinado. Informe o caminho relativo completo:")
                for candidate in impact.get("matched_paths", []):
                    print(f"  {candidate}")
                return
            print("Relações extraídas:")
            for edge in impact["extracted"]:
                print(f"  {edge['relation']}: {edge['source']} -> {edge['target']} [{edge['evidence']}]")
            print("Relações inferidas (não confirmadas):")
            for edge in impact["inferred"]:
                print(f"  {edge['relation']}: {edge['source']} -> {edge['target']} [{edge['evidence']}]")
            print("Confira cada relação inferida abrindo o código antes de tratá-la como dependência real.")
        else:
            raise ValueError("Ações aceitas: map, update, query, locate, impact.")

    def plan(self, args):
        if len(args) < 2:
            raise ValueError("Uso: /plan draft TAREFA | /plan approve ID | /plan reject ID")
        action = args[0].lower()
        plan_id = args[1]
        if action == "draft":
            task_text = " ".join(args[1:])
            graph_context = self._code_graph_context(task_text)
            plan = self.team.draft_plan(task_text, code_graph_context=graph_context)
            print(f"Rascunho {plan['id']} criado. Papéis sugeridos: {', '.join(plan['roles'])}.")
            print("Roteamento por regras simples, não por agente chefe IA.")
            print("Contexto do grafo anexado ao plano; relações inferidas exigem revisão no código.")
            print("Revise e aprove com /plan approve " + plan["id"] + " ou descarte com /plan reject " + plan["id"] + ".")
        elif action == "approve":
            tasks = self.team.approve_plan(plan_id)
            print(f"Plano aprovado; {len(tasks)} tarefas entraram na fila.")
            print("Execução permanece bloqueada até haver modelo próprio e executor Android seguro.")
        elif action == "reject":
            self.team.reject_plan(plan_id)
            print("Plano recusado; nenhuma tarefa foi enfileirada.")
        else:
            raise ValueError("Ações aceitas: draft, approve, reject.")

    def team_status(self):
        snapshot = self.team.snapshot()
        print("EQUIPE APOLLO")
        print(f"Perfis: {snapshot['registered_agents']}/200 | concorrência: {snapshot['concurrency_limit']}/100")
        active = 1 if self.inference is not None else 0
        print(f"Ativos por inferência local: {active} | perfis cadastrados: {snapshot['registered_agents']}")
        print(f"Agente programming: {'geração de propostas ativa' if active else 'inativo; modelo não carregado'}")
        print(f"Planos pendentes: {snapshot['pending_plans']} | tarefas enfileiradas: {snapshot['queued_tasks']}")
        for task in self.team.state["tasks"][-20:]:
            print(f"  [{task['status']}] {task['role']} / {task['id']} — {task['progress']}")
        for item in self.recent_agent_runs():
            print(f"  [agente:{item['status']}] {item['role']} / {item['task_id']} — {item['task']}")
            print(f"    artefato: {item['artifact']}")
            if item.get("generation_error"):
                print(f"    falha original ({item.get('generation_error_type') or 'Exception'}): {item['generation_error']}")

    def persist(self, args):
        if not args or args[0].lower() == "off":
            set_persistence(self.config, False)
            print("Persistência desativada.")
            return
        if args[0].lower() != "on" or len(args) != 2 or args[1] not in ("24h", "indefinido"):
            raise ValueError("Use /persist on 24h, /persist on indefinido ou /persist off.")
        set_persistence(self.config, True, 86400 if args[1] == "24h" else None)
        print(f"Estado local persistente ativado: {args[1]}.")
        print("Isso não inicia trabalho em background; não há worker Apollo ativo.")
        print("Sono do Android, encerramento do processo e indisponibilidade do servidor interrompem execução.")

    def gpu(self, args):
        """Set and display accelerator preference without requiring PyTorch."""
        if not args or args[0].lower() == "status":
            if len(args) > 1:
                raise ValueError("Uso: /gpu status")
            mode = self.config.get("gpu_mode", "auto")
            gpu_index = int(self.config.get("gpu_index", 0))
        else:
            mode = args[0].lower()
            if mode not in {"auto", "one", "two"} or len(args) > 2:
                raise ValueError("Uso: /gpu auto [ÍNDICE] | /gpu one [ÍNDICE] | /gpu two [ÍNDICE] | /gpu status")
            try:
                gpu_index = int(args[1]) if len(args) == 2 else int(self.config.get("gpu_index", 0))
            except ValueError as exc:
                raise ValueError("O índice da GPU precisa ser um inteiro não negativo.") from exc
            if gpu_index < 0:
                raise ValueError("O índice da GPU precisa ser um inteiro não negativo.")
            self.config["gpu_mode"] = mode
            self.config["gpu_index"] = gpu_index
            save_config(self.config)
            print(f"Preferência GPU salva em ~/.apollo/config.json: modo={mode}, índice principal={gpu_index}")

        torch_module = optional_torch()
        report = detect_accelerators(torch_module)
        print(f"Preferência GPU: {mode} | índice principal solicitado: {gpu_index}")
        print("GPUs compatíveis detectadas: " + ("; ".join(report["devices"]) if report["devices"] else "nenhuma"))
        print("Backend: " + report["backend"])
        if not report["torch_available"]:
            print(report["note"])
        train_plan = resolve_device_plan(
            torch_module, mode, "training", batch_size=8, gpu_index=gpu_index
        )
        print("Plano de treino:")
        print_device_plan(train_plan, "treino (configuração; não iniciou treino)")
        generation_plan = resolve_device_plan(
            torch_module, mode, "generation", batch_size=1, gpu_index=gpu_index
        )
        print("Plano de geração:")
        print_device_plan(generation_plan, "geração (configuração; não iniciou geração)")
        print("A CLI Android ainda não tem LLM carregado automaticamente; use /model load CAMINHO para carregar um checkpoint local.")
        print("Preferência GPU usada pelos scripts de treino/geração; a conversa local usa uma GPU por sequência. PyTorch continua opcional na CLI.")



    def memory_command(self, args):
        if not args or args[0].lower() == "list":
            items = self.memory.list()
            if not items:
                print("Memória vazia. Adicione algo explicitamente com /memory add TEXTO.")
                return
            for item in items:
                print(f"{item['id']}: {item['text']}")
            print("Memórias são consultadas como contexto; não alteram os pesos.")
            return
        action = args[0].lower()
        if action == "add":
            if len(args) < 2:
                raise ValueError("Uso: /memory add TEXTO")
            item = self.memory.add(" ".join(args[1:]))
            print(f"Memória local salva: {item['id']}. Não foi adicionada ao treino.")
        elif action == "delete":
            if len(args) != 2:
                raise ValueError("Uso: /memory delete ID")
            if not self.memory.delete(args[1]):
                raise KeyError("Memória não encontrada.")
            print("Memória removida.")
        elif action in {"on", "off"}:
            self.config["memory_recall_enabled"] = action == "on"
            save_config(self.config)
            print("Consulta de memórias " + ("ativada." if action == "on" else "desativada."))
        elif action == "search":
            if len(args) < 2:
                raise ValueError("Uso: /memory search TEXTO")
            items = self.memory.search(" ".join(args[1:]))
            for item in items:
                print(f"{item['id']}: {item['text']}")
            if not items:
                print("Nenhuma memória relacionada foi encontrada.")
        else:
            raise ValueError("Uso: /memory add TEXTO | list | search TEXTO | delete ID | on | off")

    def learn(self, args):
        parser = argparse.ArgumentParser(prog="/learn", add_help=False)
        commands = parser.add_subparsers(dest="action", required=True)
        add = commands.add_parser("add")
        add.add_argument("--license", required=True, choices=sorted(ALLOWED_LICENSES))
        add.add_argument("--author", required=True)
        add.add_argument("--source", required=True)
        add.add_argument("--project", required=True, help="ID estável do projeto, por exemplo owner/repository.")
        add.add_argument("--text", required=True)
        revise = commands.add_parser("revise")
        revise.add_argument("id")
        revise.add_argument("--text", required=True)
        for action in ("approve", "delete", "show"):
            command = commands.add_parser(action)
            command.add_argument("id")
        export = commands.add_parser("export")
        export.add_argument("id")
        export.add_argument("--split", choices=("train", "validation"), required=True)
        commands.add_parser("list")
        parsed = parser.parse_args(args)

        if parsed.action == "add":
            item = self.learning_examples.add(
                parsed.text, source=parsed.source, author=parsed.author,
                license_name=parsed.license, project_id=parsed.project,
            )
            print(f"Exemplo {item['id']} entrou como pending_review; ainda não faz parte do dataset.")
        elif parsed.action == "list":
            items = self.learning_examples.list()
            for item in items:
                print(
                    f"{item['id']} [{item['status']}] {item['license']} | "
                    f"{item['author']} | projeto: {item.get('project_id', 'ID antigo ausente')} | origem: {item['source']} | {item['text'][:180]}"
                )
            if not items:
                print("Nenhum exemplo cadastrado.")
        elif parsed.action == "show":
            item = self.learning_examples.get(parsed.id)
            print(f"ID: {item['id']} | estado: {item['status']}")
            print(f"Projeto: {item.get('project_id', 'ID antigo ausente')}")
            print(f"Autoria: {item['author']} | licença: {item['license']} | origem: {item['source']}")
            print(item["text"])
        elif parsed.action == "revise":
            item = self.learning_examples.revise(parsed.id, parsed.text)
            print(f"Exemplo {item['id']} revisado; continua pendente de aprovação.")
        elif parsed.action == "approve":
            item = self.learning_examples.get(parsed.id)
            print("Projeto ID: " + str(item.get("project_id", "ID antigo ausente")))
            print(f"Autoria: {item['author']} | licença: {item['license']} | origem: {item['source']}")
            print("Confirme autoria/titularidade, origem, licença e privacidade/segredos antes de aprovar.")
            if input("Aprovar este exemplo? [s/N] ").strip().lower() != "s":
                print("Aprovação cancelada.")
                return
            self.learning_examples.approve(parsed.id)
            print("Exemplo aprovado, mas ainda não exportado nem treinado.")
        elif parsed.action == "delete":
            item = self.learning_examples.get(parsed.id)
            if item.get("exported_to"):
                exported = item["exported_to"]
                print(
                    f"Este exemplo também será removido de data/{exported.get('split')}/"
                    f"{exported.get('file')} e do manifesto correspondente."
                )
                print(
                    "Isso não apaga o que um checkpoint já treinado possa ter aprendido; "
                    "para desfazer isso, carregue uma versão anterior."
                )
            if input("Excluir definitivamente este exemplo e, se exportado, seu registro/arquivo do dataset? [s/N] ").strip().lower() != "s":
                print("Exclusão cancelada.")
                return
            data_root = Path(__file__).resolve().parents[1] / "data"
            if not self.learning_examples.delete(parsed.id, data_root=data_root):
                raise KeyError("Exemplo não encontrado.")
            print("Exemplo, arquivo exportado e registro de manifesto removidos (quando aplicável).")
        elif parsed.action == "export":
            split = "corpus" if parsed.split == "train" else "validation"
            data_root = Path(__file__).resolve().parents[1] / "data"
            result = self.learning_examples.export_approved(parsed.id, data_root, split)
            print(f"Exportação: {result['status']} — data/{result['split']}/{result['file']}")
            print("Treino não iniciado. A validação independente e o comando de treino continuam explícitos.")


    def training_command(self, args):
        if not args or args[0].lower() == "status":
            jobs = self.training_worker.list_jobs()
            if not jobs:
                print("Nenhum treino em background registrado.")
                return
            for job in jobs[:10]:
                print(
                    f"{job['id']} [{job['status']}] PID={job.get('pid', '?')} | "
                    f"checkpoint={job.get('checkpoint', '?')}"
                )
                print(f"  {job.get('message', '')}")
                print(f"  log: {job.get('log', '')}")
            return

        parser = argparse.ArgumentParser(prog="/train", add_help=False)
        commands = parser.add_subparsers(dest="action", required=True)
        start = commands.add_parser("start")
        start.add_argument("--out", required=True, help="Diretório exclusivo desta versão/checkpoint.")
        start.add_argument("--data", default="data/corpus")
        start.add_argument("--validation-data", default="data/validation")
        start.add_argument("--steps", type=int, default=100)
        start.add_argument("--batch-size", type=int, default=4)
        start.add_argument("--context", type=int, default=128)
        start.add_argument("--width", type=int, default=64)
        start.add_argument("--layers", type=int, default=2)
        start.add_argument("--heads", type=int, default=2)
        start.add_argument("--vocab-size", type=int, default=512)
        start.add_argument("--lr", type=float, default=3e-4)
        start.add_argument("--checkpoint-every", type=int, default=10)
        start.add_argument("--checkpoint-reserve-mb", type=int, default=64)
        start.add_argument("--log-every", type=int, default=10)
        start.add_argument("--seed", type=int, default=42)
        start.add_argument("--gpu-mode", choices=("auto", "one", "two"), default="auto")
        start.add_argument("--gpu-index", type=int, default=0)
        start.add_argument("--resume-lr-policy", choices=("checkpoint", "requested"), default="checkpoint")
        start.add_argument("--resume-data-policy", choices=("strict", "update"), default="strict")
        start.add_argument("--cpu-threads", type=int, default=1)
        start.add_argument("--cpu-only", action="store_true")
        for action in ("pause", "continue", "stop"):
            command = commands.add_parser(action)
            command.add_argument("id")
        resume = commands.add_parser("resume")
        resume.add_argument("id")
        resume.add_argument("--steps", type=int, help="Passos adicionais a executar.")
        parsed = parser.parse_args(args)

        if parsed.action == "start":
            options = vars(parsed).copy()
            options.pop("action", None)
            job = self.training_worker.start(options)
            print(
                f"Treino {job['id']} iniciado em segundo plano (PID {job['pid']}). "
                "A conversa continua disponível."
            )
            print(f"Checkpoint: {job['checkpoint']}")
            print(f"Log: {job['log']}")
        elif parsed.action == "pause":
            job = self.training_worker.pause(parsed.id)
            print(f"{job['id']}: pausado. O checkpoint anterior permanece intacto.")
        elif parsed.action == "continue":
            job = self.training_worker.continue_job(parsed.id)
            print(f"{job['id']}: processo continuado.")
        elif parsed.action == "stop":
            job = self.training_worker.stop(parsed.id)
            print(f"{job['id']}: parada solicitada. Retome depois do último checkpoint completo.")
        elif parsed.action == "resume":
            job = self.training_worker.resume(parsed.id, additional_steps=parsed.steps)
            print(f"Treino retomado em novo processo: {job['id']} (PID {job['pid']}).")
            print(f"Checkpoint: {job['checkpoint']}")
            print(f"Log: {job['log']}")

    def model_command(self, args):
        if not args or args[0].lower() == "status":
            configured = self.config.get("model_checkpoint") or "(não configurado)"
            active = str(self.inference.checkpoint_path) if self.inference else "(não carregado)"
            print(f"Checkpoint configurado: {configured}")
            print(f"Modelo em memória: {active}")
            if self.inference:
                print(f"Parâmetros: {self.inference.parameters:,} | passo: {self.inference.checkpoint_step} | dispositivo: {self.inference.device}")
            return
        action = args[0].lower()
        if action == "unload":
            self.inference = None
            self.chat_history = []
            print("Modelo descarregado da memória. A CLI continua sem exigir PyTorch.")
            return
        if action != "load" or len(args) < 2:
            raise ValueError("Uso: /model status | /model load CAMINHO_DO_CHECKPOINT | /model unload")
        checkpoint = " ".join(args[1:])
        from apollo.inference import ApolloInference
        loaded = ApolloInference(
            checkpoint,
            gpu_mode=self.config.get("gpu_mode", "auto"),
            gpu_index=int(self.config.get("gpu_index", 0)),
        )
        self.inference = loaded
        self.config["model_checkpoint"] = str(loaded.checkpoint_path)
        save_config(self.config)
        print("Checkpoint Apollo carregado localmente.")
        print(f"Parâmetros únicos deste checkpoint: {loaded.parameters:,}")
        print(f"Passo de treino: {loaded.checkpoint_step} | dispositivo: {loaded.device}")
        if loaded.device_plan.warning:
            print("AVISO: " + loaded.device_plan.warning)
        print("O mesmo objeto de modelo será compartilhado pela conversa principal e pelo agente programming.")

    def recent_agent_runs(self, limit=5):
        import json
        root = self.jobs.directory / "agent_runs"
        if not root.is_dir():
            return []
        candidates = sorted(root.glob("*/run.json"), key=lambda path: path.stat().st_mtime, reverse=True)
        results = []
        for path in candidates[:max(1, int(limit))]:
            try:
                item = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError, TypeError):
                continue
            results.append({
                "task_id": item.get("task_id", path.parent.name),
                "role": item.get("role", "unknown"),
                "status": item.get("status", "unknown"),
                "task": item.get("task", ""),
                "artifact": item.get("artifact", ""),
                "response_status": item.get("response_status", ""),
                "generation_error": item.get("generation_error", ""),
                "generation_error_type": item.get("generation_error_type", ""),
            })
        return results

    def chat(self, message, retry=False):
        if self.inference is None:
            print("Modelo próprio não carregado. Use /model load CAMINHO_DO_CHECKPOINT.")
            return
        message = str(message)
        retrying = bool(retry and self.last_failed_chat == message)
        profile = get_profile(self.config)
        team = self.team.snapshot()
        recent_tasks = self.team.state.get("tasks", [])[-8:]
        task_lines = [
            f"- {task.get('role')} | {task.get('status')} | {task.get('progress')}"
            for task in recent_tasks
        ]
        team_context = (
            f"Perfis cadastrados: {team['registered_agents']}. "
            f"Tarefas aguardando execução: {team['queued_tasks']}. "
            "Não confunda perfis com agentes funcionais."
        )
        if task_lines:
            team_context += "\nTarefas na fila:\n" + "\n".join(task_lines)
        agent_runs = self.recent_agent_runs()
        if agent_runs:
            team_context += "\nExecuções recentes de agentes:\n" + "\n".join(
                f"- {item['role']} | {item['status']} | {item['task']} | artefato: {item['artifact']}"
                for item in agent_runs
            )
        history = self.chat_history[-6:]
        if retrying and history and history[-1] == ("Usuário", message):
            history = history[:-1]
        instructions = (
            f"{profile['assistant_name']}: pt-BR. Não invente fatos, progresso ou testes. "
            "Se não souber, diga."
            + (
                f"\nPerfil: tom={profile['tone']}; nome={profile['user_call_name']}; "
                f"instruções={profile['custom_instructions']}"
                if profile["custom_instructions"] or profile["tone"] != "natural, claro e direto em português brasileiro"
                or profile["user_call_name"] else ""
            )
        )
        prompt = {
            "instructions": instructions,
            "team_state": team_context,
            "history": history,
            "task": message,
            "code_graph": self._code_graph_context(message),
        }
        # Only explicitly saved items are retrieved. Chat turns are never added
        # to memory, the pending learning queue, or training data automatically.
        if self.config.get("memory_recall_enabled", True):
            remembered = self.memory.search(message, limit=3)
            if remembered:
                prompt["saved_memory"] = [item["text"] for item in remembered]
        from apollo.inference import NoUsefulResponseError
        try:
            response = self.inference.generate(prompt, max_new_tokens=96, temperature=0.7)
        except NoUsefulResponseError as exc:
            response = ""
            print("Sem resposta textual útil: " + str(exc))
        except Exception as exc:
            if not retrying:
                self.chat_history.append(("Usuário", message))
                self.chat_history = self.chat_history[-12:]
            self.last_failed_chat = message
            print(f"Falha na geração ({type(exc).__name__}): {exc}")
            self._report_graph_prompt()
            print("A mensagem foi preservada no histórico. Use /retry para tentar novamente; nenhuma resposta foi inventada.")
            return

        self._report_graph_prompt()
        if retrying:
            self.chat_history.append(("Apollo", response or "[sem resposta útil]"))
        else:
            self.chat_history.extend([("Usuário", message), ("Apollo", response or "[sem resposta útil]")])
        self.chat_history = self.chat_history[-12:]
        self.last_failed_chat = None
        print("Apollo (modelo local experimental):")
        if response:
            print(response)
        print("Aviso: checkpoint pequeno e não treinado para programação; qualidade não validada.")

    def retry_chat(self):
        if not self.last_failed_chat:
            print("Não há mensagem com falha para tentar novamente nesta sessão.")
            return
        print("Tentando novamente a última mensagem preservada...")
        self.chat(self.last_failed_chat, retry=True)

    def run_agent(self, args):
        if len(args) < 3 or args[0].lower() != "run" or args[1].lower() != "programming":
            raise ValueError('Uso: /agent run programming "descreva a tarefa"')
        if self.inference is None:
            raise RuntimeError("Carregue primeiro um checkpoint com /model load CAMINHO_DO_CHECKPOINT.")
        task = args[2] if len(args) == 3 else " ".join(args[2:])
        snapshot = self.team.snapshot()
        summary = (
            f"Perfis cadastrados={snapshot['registered_agents']}; "
            f"tarefas na fila={snapshot['queued_tasks']}; "
            f"tarefas recentes={self.team.state.get('tasks', [])[-5:]}"
        )
        graph_context = self._code_graph_context(task)
        result = ProgrammingAgent(self.inference).run(
            task, summary, code_graph_context=graph_context
        )
        print(f"Tarefa {result['task_id']} finalizada.")
        print(f"Estado: {result['status']}.")
        print(f"Artefato: {result['artifact']}")
        prompt_context = result.get("prompt_context", {})
        graph_status = prompt_context.get("code_graph_status") if isinstance(prompt_context, dict) else None
        if graph_status == "included":
            print("Contexto do grafo incluído no prompt do agente; qualidade não foi comprovada.")
        elif graph_status == "removed_for_context":
            print("Contexto do grafo removido por falta de espaço; o agente não o recebeu.")
        elif graph_status in {"unavailable", "empty", "not_provided"}:
            print("Agente sem contexto útil de grafo nesta chamada.")
        if result.get("status") == "awaiting_review_and_isolated_validation":
            print("Aguardando revisão humana e validação isolada.")
            if result.get("response_status") == "no_useful_response":
                print("O checkpoint não produziu uma resposta textual útil; a proposta registra essa ausência.")
        elif result.get("status") == "generation_failed":
            error_type = result.get("generation_error_type") or "Exception"
            print(f"Falha na geração ({error_type}): {result.get('generation_error', '')}")
        elif result.get("status") == "no_useful_response":
            print("Falha: o checkpoint não produziu resposta textual útil.")
        print("Código gerado NÃO foi executado; testes funcionais NÃO foram realizados.")

    def command(self, line):
        parts = shlex.split(line)
        if not parts: return True
        cmd, args = parts[0].lower(), parts[1:]
        if cmd in ("/exit", "/quit"): return False
        if cmd == "/help":
            print("/setup /status /agents N (1..100) /profile name|calls|tone|instructions TEXTO")
            print("/roles /role add ID descrição /agent add PAPEL NOME [--instructions TEXTO] /team")
            print("/plan draft TAREFA | /plan approve ID | /plan reject ID")
            print("/graph map [CAMINHO] | /graph update | /graph query TEXTO | /graph locate TEXTO | /graph impact ARQUIVO")
            print("/task TEXTO /pause [ID] /resume [ID] /stop [ID]")
            print("/budget memory MB|cpu CORES|runtime SEG|cost USD /persist on 24h|indefinido|off")
            print("/model status|load CAMINHO|unload /chat TEXTO /retry")
            print("/memory add TEXTO|list|search TEXTO|delete ID|on|off")
            print("/train start --out runs/VERSAO [opções] | status | pause ID | continue ID | stop ID | resume ID [--steps N]")
            print('/learn add --project OWNER/REPOSITORY --license LICENÇA --author AUTOR --source ORIGEM --text TEXTO')
            print("/learn list|show ID|revise ID --text TEXTO|approve ID|delete ID|export ID --split train|validation")
            print('/agent run programming "TAREFA" /gpu auto|one|two [ÍNDICE] /tools /exit')
        elif cmd == "/setup": self.setup()
        elif cmd == "/status": self.status()
        elif cmd == "/agents": self.agents(args)
        elif cmd == "/profile": self.profile(args)
        elif cmd == "/roles": self.roles()
        elif cmd == "/role": self.role(args)
        elif cmd == "/model": self.model_command(args)
        elif cmd == "/memory": self.memory_command(args)
        elif cmd == "/learn": self.learn(args)
        elif cmd == "/train": self.training_command(args)
        elif cmd == "/chat": self.chat(" ".join(args))
        elif cmd == "/retry": self.retry_chat()
        elif cmd == "/agent" and args and args[0].lower() == "run": self.run_agent(args)
        elif cmd == "/agent": self.agent(args)
        elif cmd == "/plan": self.plan(args)
        elif cmd == "/graph": self.graph_command(args)
        elif cmd == "/team": self.team_status()
        elif cmd == "/persist": self.persist(args)
        elif cmd == "/budget": self.budget(args)
        elif cmd == "/gpu": self.gpu(args)
        elif cmd == "/task":
            job = self.jobs.create(" ".join(args))
            print(f"Tarefa {job['id']} registrada como BLOCKED; nenhuma ação foi executada.")
        elif cmd in ("/pause", "/resume", "/stop"):
            job_id = args[0] if args else None
            action = {"pause": self.jobs.pause, "resume": self.jobs.resume, "stop": self.jobs.stop}[cmd[1:]]
            job = action(job_id)
            print(f"{job['id']}: {job['status']} — {job['message']}")
        elif cmd == "/tools":
            print("Pesquisa, leitura, edição, execução, rede e Git estão DESATIVADOS.")
            print("ApprovalGate é protótipo; não é uma fronteira de segurança.")
        else:
            print("Comando desconhecido. Use /help.")
        return True

    def run(self):
        self.banner()
        if not self.config.get("setup_completed"):
            self.setup()
            self.config = load_config()
            self.env = inspect_environment()
            self.jobs = PersistentJobStore()
            self.team = AgentCatalog(self.jobs.directory)
        self.status()
        while True:
            try:
                line = input(styled("apollo> ", BLUE, self.color))
                if line.startswith("/"):
                    if not self.command(line): break
                elif line.strip():
                    self.chat(line)
            except (ValueError, KeyError, RuntimeError, OSError, ImportError) as exc:
                print(f"Erro: {exc}")
            except (EOFError, KeyboardInterrupt):
                print("\nSessão encerrada. Estado salvo quando aplicável.")
                break


def main():
    parser = argparse.ArgumentParser(description="Apollo // Orbit terminal")
    parser.add_argument("--no-color", action="store_true")
    parser.add_argument("--setup", action="store_true")
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    shell = ApolloShell(color=not args.no_color)
    if args.setup: shell.setup()
    elif args.status: shell.status()
    else: shell.run()


if __name__ == "__main__":
    main()
