"""Apollo // Orbit terminal. A local control panel, not a running AI agent."""
import argparse
import shlex
import sys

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
        choice = input("Apollo setup> ").strip()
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
        print(f"Agentes de IA funcionais: 0 | slots solicitados: {self.config.get('requested_agents', 1)} | capacidade estimada: {slots}")
        print(reason)
        print("Ferramentas reais: desativadas | rede: desativada")
        print(f"Persistência: {persistence} | execução contínua: não garantida")
        print(f"Limites: RAM={self.config.get('memory_budget_mb', 1024)} MB; CPU={self.config.get('cpu_budget', self.env['cpu_count'])}; tempo={self.config.get('max_runtime_seconds', 3600)}s; teto de gasto: $" + f"{self.config.get('max_cost_usd', 0):.2f}")
        print(f"Tarefas salvas: {len(self.jobs.state['jobs'])}")

    def agents(self, args):
        if len(args) != 1:
            raise ValueError("Uso: /agents 1..20")
        count = int(args[0])
        if not 1 <= count <= 20:
            raise ValueError("Escolha de 1 a 20 slots.")
        self.config["requested_agents"] = count
        save_config(self.config)
        capacity, reason = estimate_worker_slots(self.config, self.env)
        print(f"Slots solicitados: {count}; capacidade estimada: {min(count, capacity)}.")
        print("Agentes funcionais: 0 — modelo Apollo ainda não está conectado.")
        print(reason)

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

    def budget(self, args):
        if len(args) != 2:
            raise ValueError("Uso: /budget memory MB | cpu CORES | runtime SEG | cost USD")
        kind, raw = args[0], args[1]
        if kind == "memory":
            value = int(raw)
            if not 256 <= value <= 262144: raise ValueError("RAM permitida: 256–262144 MB.")
            self.config["memory_budget_mb"] = value
        elif kind == "cpu":
            value = int(raw)
            if not 1 <= value <= 256: raise ValueError("CPU permitida: 1–256 cores.")
            self.config["cpu_budget"] = value
        elif kind == "runtime":
            value = int(raw)
            if not 60 <= value <= 604800: raise ValueError("Tempo permitido: 60–604800 segundos.")
            self.config["max_runtime_seconds"] = value
        elif kind == "cost":
            value = float(raw)
            if value < 0: raise ValueError("Custo não pode ser negativo.")
            self.config["max_cost_usd"] = value
        else:
            raise ValueError("Limites aceitos: memory, cpu, runtime, cost.")
        save_config(self.config)
        print("Limite salvo localmente; nenhum recurso será comprado ou iniciado.")

    def command(self, line):
        parts = shlex.split(line)
        if not parts: return True
        cmd, args = parts[0].lower(), parts[1:]
        if cmd in ("/exit", "/quit"): return False
        if cmd == "/help":
            print("/setup /status /agents N /persist on 24h|indefinido|off")
            print("/task TEXTO /pause [ID] /resume [ID] /stop [ID]")
            print("/budget memory MB|cpu CORES|runtime SEG|cost USD /tools /exit")
        elif cmd == "/setup": self.setup()
        elif cmd == "/status": self.status()
        elif cmd == "/agents": self.agents(args)
        elif cmd == "/persist": self.persist(args)
        elif cmd == "/budget": self.budget(args)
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
