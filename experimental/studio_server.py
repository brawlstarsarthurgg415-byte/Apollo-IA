"""Apollo Studio local: a UI uses only model-authored agent outputs."""
from __future__ import annotations
import argparse, json, mimetypes, os, threading, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

from experimental.ai_pipeline import ApolloStudioPipeline, RunManager, safe_output_file

ROOT=Path(__file__).resolve().parent
UI_FILE=ROOT/"studio.html"

def make_handler(output_root:Path,pipeline=None,manager=None,load_error=None):
    output_root=output_root.resolve()
    class Handler(BaseHTTPRequestHandler):
        server_version="ApolloAIStudio/0.2"
        def _send(self,status,body,content_type,extra_headers=None):
            self.send_response(status)
            self.send_header("Content-Type",content_type)
            self.send_header("Content-Length",str(len(body)))
            self.send_header("Cache-Control","no-store")
            self.send_header("X-Content-Type-Options","nosniff")
            self.send_header("Referrer-Policy","no-referrer")
            self.send_header("X-Frame-Options","DENY")
            self.send_header("Cross-Origin-Resource-Policy","same-origin")
            self.send_header("Content-Security-Policy","default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; media-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
            for key,value in (extra_headers or {}).items(): self.send_header(key,value)
            self.end_headers()
            self.wfile.write(body)
        def do_GET(self):
            path=urlsplit(self.path).path
            if path in ("/","/index.html"):
                self._send(200,UI_FILE.read_bytes(),"text/html; charset=utf-8"); return
            if path=="/api/health":
                info=pipeline.model_info() if pipeline else {"loaded":False}
                self._send(200,json.dumps({"ok":True,"local_only":True,"model":info,"load_error":load_error,"checkpoint_required":pipeline is None},ensure_ascii=False).encode(),"application/json; charset=utf-8"); return
            if path.startswith("/api/runs/"):
                run_id=path.rsplit("/",1)[-1]
                record=manager.get(run_id) if manager else None
                if not record:
                    self._send(404,b'{"error":"Execucao nao encontrada."}',"application/json; charset=utf-8"); return
                if record.get("result"):
                    result=record["result"]
                    output_run_id=result.get("run_id",run_id)
                    for stage in result.get("stages",[]):
                        for key,filename in (("artifact_url","artifact"),("video_url","video_artifact")):
                            value=stage.get(filename)
                            stage[key]="/output/"+output_run_id+"/"+Path(value).name if value else None
                    files=result.get("files",{})
                    for key in ("archive","trace","game","cover","storyboard","video"):
                        value=files.get(key)
                        files[key+"_url"]="/output/"+output_run_id+"/"+Path(value).name if value else None
                    result.pop("project_dir",None)
                    for stage in result.get("stages",[]): stage.pop("artifact",None); stage.pop("video_artifact",None)
                self._send(200,json.dumps(record,ensure_ascii=False).encode(),"application/json; charset=utf-8"); return
            if path.startswith("/output/"):
                relative=unquote(path[len("/output/"):])
                try: target=safe_output_file(output_root,relative); body=target.read_bytes()
                except (OSError,ValueError): self._send(404,b"Arquivo nao encontrado.","text/plain; charset=utf-8"); return
                kind=mimetypes.guess_type(target.name)[0] or "application/octet-stream"
                suffix="; charset=utf-8" if kind.startswith("text/") or kind in ("image/svg+xml","application/javascript") else ""
                headers={}
                if target.suffix.lower()==".html":
                    headers["Content-Security-Policy"]="sandbox allow-scripts; default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data: blob:; connect-src 'none'; font-src data:; media-src 'none'; object-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
                    headers["Content-Disposition"]='attachment; filename="apollo-generated-game.html"'
                self._send(200,body,kind+suffix,headers); return
            self._send(404,b"Not found","text/plain; charset=utf-8")
        def _same_origin_studio_request(self):
            import ipaddress
            expected_host = f"127.0.0.1:{self.server.server_port}"
            try:
                peer = ipaddress.ip_address(self.client_address[0])
            except ValueError:
                return False
            return (
                peer.is_loopback
                and self.headers.get("Host", "").lower() == expected_host
                and self.headers.get("Origin", "") == f"http://{expected_host}"
                and self.headers.get("Sec-Fetch-Site", "") == "same-origin"
                and self.headers.get("X-Apollo-Studio-Request", "") == "same-origin"
            )
        def do_OPTIONS(self):
            self._send(403,b"Cross-origin requests are not allowed.","text/plain; charset=utf-8")
        def do_POST(self):
            if urlsplit(self.path).path!="/api/runs":
                self._send(404,b"Not found","text/plain; charset=utf-8"); return
            if not self._same_origin_studio_request():
                self._send(403,b"Somente a interface local do Apollo Studio pode iniciar gerações.","text/plain; charset=utf-8"); return
            if self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower() != "application/json":
                self._send(415,b"Content-Type application/json é obrigatório.","text/plain; charset=utf-8"); return
            if not manager:
                self._send(409,json.dumps({"error":"Checkpoint Apollo não carregado. Inicie com --checkpoint CAMINHO/checkpoint.pt ou defina APOLLO_CHECKPOINT.","load_error":load_error},ensure_ascii=False).encode(),"application/json; charset=utf-8"); return
            try: length=int(self.headers.get("Content-Length","0"))
            except ValueError: length=0
            if length<1 or length>8000:
                self._send(413,b'{"error":"Pedido vazio ou maior que 8 KB."}',"application/json; charset=utf-8"); return
            try:
                payload=json.loads(self.rfile.read(length)); prompt=payload.get("prompt") if isinstance(payload,dict) else None
                run_id=manager.start(prompt)
                self._send(202,json.dumps({"run_id":run_id,"status":"queued"},ensure_ascii=False).encode(),"application/json; charset=utf-8")
            except (ValueError,TypeError,json.JSONDecodeError) as exc:
                self._send(400,json.dumps({"error":str(exc)},ensure_ascii=False).encode(),"application/json; charset=utf-8")
        def log_message(self,fmt,*args): return
    return Handler

def main():
    parser=argparse.ArgumentParser(description="Apollo Studio: agentes locais que chamam ApolloInference.")
    parser.add_argument("--host",default="127.0.0.1",choices=("127.0.0.1","localhost"))
    parser.add_argument("--port",type=int,default=8765)
    parser.add_argument("--out",default=str(ROOT/"outputs-ai"))
    parser.add_argument("--checkpoint",default=os.environ.get("APOLLO_CHECKPOINT"))
    parser.add_argument("--gpu-mode",choices=("auto","one","two"),default="auto")
    parser.add_argument("--gpu-index",type=int,default=0)
    parser.add_argument("--no-browser",action="store_true")
    args=parser.parse_args()
    output=Path(args.out).expanduser().resolve(); output.mkdir(parents=True,exist_ok=True)
    pipeline=None; manager=None; error=None
    if args.checkpoint:
        try:
            pipeline=ApolloStudioPipeline(args.checkpoint,gpu_mode=args.gpu_mode,gpu_index=args.gpu_index)
            manager=RunManager(pipeline,output)
        except Exception as exc:
            error=f"{type(exc).__name__}: {exc}"
            print("Checkpoint Apollo não carregado: "+error)
    else:
        error="Nenhum checkpoint informado. O Studio não usa template nem agente simulado."
        print(error)
    server=ThreadingHTTPServer((args.host,args.port),make_handler(output,pipeline,manager,error))
    url=f"http://127.0.0.1:{args.port}/"
    print("Apollo Studio AI em "+url)
    print("Modelo: "+(pipeline.checkpoint if pipeline else "INATIVO"))
    print("Saídas: "+str(output))
    print("Servidor local somente; Ctrl+C para encerrar.")
    if not args.no_browser: threading.Timer(.6,lambda:webbrowser.open(url)).start()
    try: server.serve_forever()
    except KeyboardInterrupt: print("\nEncerrando Apollo Studio.")
    finally: server.server_close()

if __name__=="__main__": main()
