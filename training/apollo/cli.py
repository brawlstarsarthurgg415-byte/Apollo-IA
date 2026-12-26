"""Apollo // Orbit terminal. A local control panel, not a running AI agent."""
import argparse
import shlex
import sys
from apollo.profile import get_profile, update_profile
from apollo.team import AgentCatalog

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
        print("Modelo Apollo: indisponível; nenhum checkpoint treinado conectado.")
        team = self.team.snapshot()
        print(f"Agentes IA funcionais: 0 | perfis: {team['registered_agents']}/200 | concorrência configurada: {team['concurrency_limit']}/100 | capacidade estimada: {slots}")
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
        print("Agentes IA funcionais: 0 — não há modelo Apollo carregado nem executor.")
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

    def plan(self, args):
        if len(args) < 2:
            raise ValueError("Uso: /plan draft TAREFA | /plan approve ID | /plan reject ID")
        action = args[0].lower()
        plan_id = args[1]
        if action == "draft":
            plan = self.team.draft_plan(" ".join(args[1:]))
            print(f"Rascunho {plan['id']} criado. Papéis sugeridos: {', '.join(plan['roles'])}.")
            print("Roteamento por regras simples, não por agente chefe IA.")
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
        print(f"Ativos: {snapshot['active_agents']} | agentes IA funcionais: {snapshot['functional_ai_agents']}")
        print(f"Planos pendentes: {snapshot['pending_plans']} | tarefas enfileiradas: {snapshot['queued_tasks']}")
        for task in self.team.state["tasks"][-20:]:
            print(f"  [{task['status']}] {task['role']} / {task['id']} — {task['progress']}")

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
        print("A CLI Android ainda não tem LLM de inferência conectado; esta preferência é lida pelos scripts de treino/geração.")


    def command(self, line):
        parts = shlex.split(line)
        if not parts: return True
        cmd, args = parts[0].lower(), parts[1:]
        if cmd in ("/exit", "/quit"): return False
        if cmd == "/help":
            print("/setup /status /agents N (1..100) /profile name|calls|tone|instructions TEXTO")
            print("/roles /role add ID descrição /agent add PAPEL NOME [--instructions TEXTO] /team")
            print("/plan draft TAREFA | /plan approve ID | /plan reject ID")
            print("/task TEXTO /pause [ID] /resume [ID] /stop [ID]")
            print("/budget memory MB|cpu CORES|runtime SEG|cost USD /persist on 24h|indefinido|off")
            print("/gpu auto [ÍNDICE]|one [ÍNDICE]|two [ÍNDICE]|status /tools /exit")
        elif cmd == "/setup": self.setup()
        elif cmd == "/status": self.status()
        elif cmd == "/agents": self.agents(args)
        elif cmd == "/profile": self.profile(args)
        elif cmd == "/roles": self.roles()
        elif cmd == "/role": self.role(args)
        elif cmd == "/agent": self.agent(args)
        elif cmd == "/plan": self.plan(args)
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
                    print("Modelo próprio ainda indisponível; nenhuma resposta nem tarefa foi gerada.")
            except (ValueError, KeyError) as exc:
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
