"""Bounded async task coordinator. It does not execute shell commands or edit files."""
import asyncio
from dataclasses import dataclass,field
from typing import Any,Awaitable,Callable

@dataclass
class AgentTask:
    task_id:str
    role:str
    input:dict[str,Any]
    status:str="queued"
    progress:str="Aguardando"
    result:Any=None
    error:str|None=None
    events:list[dict[str,str]]=field(default_factory=list)

class ApprovalGate:
    PROTECTED={"read_files","write_files","run_command","network","repository_write","external_account","destructive","paid_resource"}
    def __init__(self): self._approved:set[str]=set()
    def approve(self,approval_id:str): self._approved.add(approval_id)
    def require(self,action:str,approval_id:str):
        if action in self.PROTECTED and approval_id not in self._approved:
            raise PermissionError("Aprovação explícita necessária para: "+action)
        if approval_id in self._approved: self._approved.remove(approval_id)

class AgentOrchestrator:
    def __init__(self,max_agents:int=2):
        if not 1<=max_agents<=20: raise ValueError("max_agents deve ficar entre 1 e 20")
        self.max_agents=max_agents; self.tasks:dict[str,AgentTask]={}; self._sem=asyncio.Semaphore(max_agents)
    async def run(self,tasks:list[AgentTask],runner:Callable[[AgentTask,Callable[[str],None]],Awaitable[Any]]):
        for task in tasks:
            if task.task_id in self.tasks: raise ValueError("task_id duplicado")
            self.tasks[task.task_id]=task
        async def execute(task):
            async with self._sem:
                task.status="running";task.progress="Agente iniciado";task.events.append({"status":"running","message":task.progress})
                def report(message:str):
                    task.progress=str(message)[:500];task.events.append({"status":"running","message":task.progress})
                try:
                    task.result=await runner(task,report);task.status="completed";task.progress="Resultado entregue ao orquestrador";task.events.append({"status":"completed","message":task.progress})
                except Exception as exc:
                    task.status="failed";task.error=type(exc).__name__;task.events.append({"status":"failed","message":task.error})
        await asyncio.gather(*(execute(t) for t in tasks))
        return tasks
