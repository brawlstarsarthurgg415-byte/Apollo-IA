"""Servidor local do Apollo Studio. Escuta apenas na interface de loopback."""
from __future__ import annotations
import argparse
import json
import mimetypes
import shutil
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit
from experimental.project_generator import generate_project

ROOT=Path(__file__).resolve().parent
UI_FILE=ROOT/"studio.html"

def make_handler(output_root: Path):
    output_root=output_root.resolve()
    class Handler(BaseHTTPRequestHandler):
        server_version="ApolloStudio/0.1"
        def _send(self,status,body,content_type):
            self.send_response(status)
            self.send_header("Content-Type",content_type)
            self.send_header("Content-Length",str(len(body)))
            self.send_header("Cache-Control","no-store")
            self.send_header("X-Content-Type-Options","nosniff")
            self.send_header("X-Frame-Options","DENY")
            self.send_header("Referrer-Policy","no-referrer")
            self.send_header("Content-Security-Policy","default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; media-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)
        def do_GET(self):
            path=urlsplit(self.path).path
            if path in ("/","/index.html"):
                self._send(200,UI_FILE.read_bytes(),"text/html; charset=utf-8");return
            if path=="/api/health":
                body=json.dumps({"ok":True,"local_only":True,"apollo_model_used":False,
                  "external_inference_api":False,"ffmpeg_available":bool(shutil.which("ffmpeg"))}).encode()
                self._send(200,body,"application/json; charset=utf-8");return
            if path.startswith("/output/"):
                relative=unquote(path[len("/output/"):])
                try:
                    target=(output_root/relative).resolve(strict=True)
                    if not target.is_relative_to(output_root) or not target.is_file():raise FileNotFoundError
                    body=target.read_bytes()
                except (OSError,ValueError):
                    self._send(404,b"Arquivo nao encontrado.","text/plain; charset=utf-8");return
                kind=mimetypes.guess_type(target.name)[0] or "application/octet-stream"
                suffix="; charset=utf-8" if kind.startswith("text/") or kind in ("image/svg+xml","application/javascript") else ""
                self._send(200,body,kind+suffix);return
            self._send(404,b"Not found","text/plain; charset=utf-8")
        def do_POST(self):
            if urlsplit(self.path).path!="/api/generate":
                self._send(404,b"Not found","text/plain; charset=utf-8");return
            try:length=int(self.headers.get("Content-Length","0"))
            except ValueError:length=0
            if length<1 or length>8000:
                self._send(413,b'{"error":"Pedido vazio ou maior que 8 KB."}',"application/json; charset=utf-8");return
            try:
                payload=json.loads(self.rfile.read(length))
                prompt=payload.get("prompt") if isinstance(payload,dict) else None
                result=generate_project(prompt,output_root)
                result["files"]={key:"/output/"+value for key,value in result["files"].items()}
                body=json.dumps(result,ensure_ascii=False).encode()
                self._send(200,body,"application/json; charset=utf-8")
            except (ValueError,TypeError,json.JSONDecodeError) as exc:
                self._send(400,json.dumps({"error":str(exc)},ensure_ascii=False).encode(),"application/json; charset=utf-8")
            except Exception as exc:
                self._send(500,json.dumps({"error":"Falha local: "+type(exc).__name__},ensure_ascii=False).encode(),"application/json; charset=utf-8")
        def log_message(self,fmt,*args):
            return
    return Handler

def main():
    parser=argparse.ArgumentParser(description="Apollo Studio experimental para computador")
    parser.add_argument("--host",default="127.0.0.1",choices=["127.0.0.1","localhost"])
    parser.add_argument("--port",type=int,default=8765)
    parser.add_argument("--out",default=str(ROOT/"outputs"))
    parser.add_argument("--no-browser",action="store_true")
    args=parser.parse_args()
    output=Path(args.out).expanduser().resolve();output.mkdir(parents=True,exist_ok=True)
    server=ThreadingHTTPServer((args.host,args.port),make_handler(output))
    url=f"http://127.0.0.1:{args.port}/"
    print("Apollo Studio experimental em "+url)
    print("Arquivos de saída: "+str(output))
    print("Somente localhost; Ctrl+C para encerrar.")
    if not args.no_browser:threading.Timer(.7,lambda:webbrowser.open(url)).start()
    try:server.serve_forever()
    except KeyboardInterrupt:print("\nEncerrando Apollo Studio.")
    finally:server.server_close()

if __name__=="__main__":main()
