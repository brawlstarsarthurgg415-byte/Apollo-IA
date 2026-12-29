"""Local deterministic generator for an experimental playable WebGL game and media assets.

No model, remote inference API, pretrained weight, or remote renderer is used.
"""
from __future__ import annotations
import argparse
import html
import json
import math
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

GAME_CSS = """
:root{color-scheme:dark;font-family:system-ui,sans-serif}*{box-sizing:border-box}
html,body{margin:0;min-height:100%;background:#08111d;color:#f8fafc}
body{display:grid;place-items:center;padding:22px}.shell{width:min(1100px,100%)}
.top{display:flex;justify-content:space-between;align-items:center;gap:16px;margin:0 0 14px}
.brand{font-size:13px;letter-spacing:.16em;text-transform:uppercase;color:#cbd5e1}
.score{font-variant-numeric:tabular-nums;font-size:20px;font-weight:800}
.stage{position:relative;overflow:hidden;border:1px solid #ffffff26;border-radius:18px;background:#101a2c;box-shadow:0 24px 70px #0008}
canvas{display:block;width:100%;height:auto;aspect-ratio:16/9;touch-action:manipulation}
.overlay{position:absolute;inset:0;display:grid;place-items:center;text-align:center;padding:24px;background:linear-gradient(#06101b77,#06101baa)}
.overlay.hidden{display:none}.panel{max-width:500px;padding:24px 28px;border:1px solid #ffffff30;border-radius:18px;background:#091525dd}
.panel h1{margin:0 0 8px;font-size:clamp(26px,5vw,48px);letter-spacing:-.04em}
.panel p{color:#cbd5e1;line-height:1.5}
button{min-height:46px;padding:0 22px;border:0;border-radius:999px;color:#07111c;background:var(--accent);font-weight:800;cursor:pointer}
.help{color:#94a3b8;font-size:13px;text-align:center;margin-top:12px}
"""

GAME_CONFIG_JS = "window.GAME_CONFIG = __CONFIG_JSON__;\n"

GAME_JS = r"""(() => {
"use strict";
const C=window.GAME_CONFIG||{},canvas=document.querySelector("#game"),gl=canvas.getContext("webgl",{antialias:true});
const scoreNode=document.querySelector("#score"),overlay=document.querySelector("#overlay");
const titleNode=document.querySelector("#overlay-title"),messageNode=document.querySelector("#overlay-text");
const startButton=document.querySelector("#start-button");
if(!gl){titleNode.textContent="WebGL não disponível";messageNode.textContent="Abra em Chrome, Edge ou Firefox atual com aceleração gráfica.";startButton.hidden=true;throw new Error("WebGL indisponível");}
document.documentElement.style.setProperty("--accent",C.accent||"#fbbf24");
const vs="attribute vec3 aPosition;\nattribute vec3 aColor;\nuniform mat4 uMvp;\nvarying vec3 vColor;\nvoid main(){gl_Position=uMvp*vec4(aPosition,1.0);vColor=aColor;}";
const fs="precision mediump float;\nvarying vec3 vColor;\nvoid main(){gl_FragColor=vec4(vColor,1.0);}";
function compile(type,src){const s=gl.createShader(type);gl.shaderSource(s,src);gl.compileShader(s);if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(s));return s;}
const program=gl.createProgram();gl.attachShader(program,compile(gl.VERTEX_SHADER,vs));gl.attachShader(program,compile(gl.FRAGMENT_SHADER,fs));gl.linkProgram(program);
if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program));gl.useProgram(program);
const pos=gl.getAttribLocation(program,"aPosition"),col=gl.getAttribLocation(program,"aColor"),mvpLoc=gl.getUniformLocation(program,"uMvp");
function color(hex){const s=/^#?([0-9a-f]{6})$/i.exec(hex||"");if(!s)return[.2,.7,.5];const n=parseInt(s[1],16);return[(n>>16&255)/255,(n>>8&255)/255,(n&255)/255];}
function vertex(o,p,c){o.push(p[0],p[1],p[2],c[0],c[1],c[2]);}
function tri(o,a,b,c,k){vertex(o,a,k);vertex(o,b,k);vertex(o,c,k);}
function cubeData(base){const o=[],v=[[-.5,-.5,-.5],[.5,-.5,-.5],[.5,.5,-.5],[-.5,.5,-.5],[-.5,-.5,.5],[.5,-.5,.5],[.5,.5,.5],[-.5,.5,.5]],faces=[[0,1,2,3],[5,4,7,6],[4,0,3,7],[1,5,6,2],[3,2,6,7],[4,5,1,0]],sh=[1,.82,.72,.9,1,.64];for(let i=0;i<faces.length;i++){const f=faces[i],k=base.map(x=>Math.min(1,x*sh[i]));tri(o,v[f[0]],v[f[1]],v[f[2]],k);tri(o,v[f[0]],v[f[2]],v[f[3]],k);}return o;}
function cylinderData(base,n=20){const o=[];for(let i=0;i<n;i++){const a=i/n*Math.PI*2,b=(i+1)/n*Math.PI*2,p0=[Math.cos(a)*.5,-.5,Math.sin(a)*.5],p1=[Math.cos(b)*.5,-.5,Math.sin(b)*.5],p2=[Math.cos(b)*.5,.5,Math.sin(b)*.5],p3=[Math.cos(a)*.5,.5,Math.sin(a)*.5];tri(o,p0,p1,p2,base);tri(o,p0,p2,p3,base);tri(o,[0,.5,0],p3,p2,base);tri(o,[0,-.5,0],p1,p0,base.map(x=>x*.7));}return o;}
function mesh(data){const b=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,b);gl.bufferData(gl.ARRAY_BUFFER,new Float32Array(data),gl.STATIC_DRAW);return{buffer:b,count:data.length/6};}
const cube=mesh(cubeData(color(C.pipe))),pipe=mesh(cylinderData(color(C.pipe))),bird=mesh(cubeData(color(C.bird)));
function mul(a,b){const o=new Float32Array(16);for(let c=0;c<4;c++)for(let r=0;r<4;r++)o[c*4+r]=a[r]*b[c*4]+a[4+r]*b[c*4+1]+a[8+r]*b[c*4+2]+a[12+r]*b[c*4+3];return o;}
function norm(v){const d=Math.hypot(...v)||1;return v.map(x=>x/d);}
function cross(a,b){return[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];}
function dot(a,b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
function look(eye,center,up){const z=norm(eye.map((x,i)=>x-center[i])),x=norm(cross(up,z)),y=cross(z,x);return new Float32Array([x[0],y[0],z[0],0,x[1],y[1],z[1],0,x[2],y[2],z[2],0,-dot(x,eye),-dot(y,eye),-dot(z,eye),1]);}
function perspective(fov,aspect,near,far){const f=1/Math.tan(fov/2),nf=1/(near-far),o=new Float32Array(16);o[0]=f/aspect;o[5]=f;o[10]=(far+near)*nf;o[11]=-1;o[14]=2*far*near*nf;return o;}
function model(x,y,z,sx,sy,sz,rot=0){const c=Math.cos(rot),s=Math.sin(rot);return new Float32Array([c*sx,s*sx,0,0,-s*sy,c*sy,0,0,0,0,sz,0,x,y,z,1]);}
function draw(m,vp,x,y,z,sx,sy,sz,rot=0){gl.bindBuffer(gl.ARRAY_BUFFER,m.buffer);gl.enableVertexAttribArray(pos);gl.vertexAttribPointer(pos,3,gl.FLOAT,false,24,0);gl.enableVertexAttribArray(col);gl.vertexAttribPointer(col,3,gl.FLOAT,false,24,12);gl.uniformMatrix4fv(mvpLoc,false,mul(vp,model(x,y,z,sx,sy,sz,rot)));gl.drawArrays(gl.TRIANGLES,0,m.count);}
let playing=false,dead=false,score=0,birdY=2.6,vy=0,last=0,items=[];
const speed=Math.max(3.2,Math.min(7.5,Number(C.speed)||4.6)),floorY=.45;
function obstacle(z=-13){return{z,gap:1.8+Math.random()*1.1,passed:false};}
function reset(){score=0;birdY=2.6;vy=0;items=[obstacle(-13),obstacle(-25)];scoreNode.textContent="0";dead=false;playing=false;}
function flap(){if(dead){reset();playing=true;overlay.classList.add("hidden");}else if(!playing){playing=true;overlay.classList.add("hidden");}vy=4.5;}
function finish(){dead=true;playing=false;titleNode.textContent="Fim de jogo";messageNode.textContent="Pontuação: "+score+". Tente de novo para superar seu recorde.";startButton.textContent="Jogar novamente";overlay.classList.remove("hidden");}
function resize(){const r=canvas.getBoundingClientRect(),d=Math.min(2,devicePixelRatio||1),w=Math.max(1,Math.floor(r.width*d)),h=Math.max(1,Math.floor(r.height*d));if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h;}}
function frame(now){resize();const dt=Math.min(.04,last?(now-last)/1000:0);last=now;
if(playing){vy-=9.2*dt;birdY+=vy*dt;if(birdY<.78||birdY>5.3)finish();for(const p of items){p.z+=speed*dt;if(!p.passed&&p.z>.65){p.passed=true;score++;scoreNode.textContent=String(score);}if(Math.abs(p.z)<.58&&(birdY<p.gap-.78||birdY>p.gap+.78))finish();}items=items.filter(p=>p.z<3);if(!items.length||items[items.length-1].z>-11)items.push(obstacle());}
gl.viewport(0,0,canvas.width,canvas.height);const sky=color(C.sky);gl.clearColor(sky[0]*.22,sky[1]*.22,sky[2]*.27,1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);gl.enable(gl.DEPTH_TEST);
const vp=mul(perspective(Math.PI/3,canvas.width/canvas.height,.1,80),look([0,3.3,8.5],[0,2,-8],[0,1,0]));
draw(cube,vp,0,.18,-5,9,.35,35);
for(let i=0;i<12;i++)draw(cube,vp,Math.sin(i*8.1)*5,3.5+(i%3)*.6,-12-(i%5)*4,.07,.07,.07);
for(const p of items){const lowerTop=p.gap-.88,lowerH=Math.max(.2,lowerTop-floorY),upperBottom=p.gap+.88,upperH=Math.max(.2,5.8-upperBottom);draw(pipe,vp,0,floorY+lowerH/2,p.z,.72,lowerH,.72);draw(pipe,vp,0,upperBottom+upperH/2,p.z,.72,upperH,.72);draw(pipe,vp,0,lowerTop-.08,p.z,.86,.22,.86);draw(pipe,vp,0,upperBottom+.08,p.z,.86,.22,.86);}
draw(bird,vp,0,birdY,0,.55,.42,.62,Math.max(-.45,Math.min(.45,vy*.08)));requestAnimationFrame(frame);}
startButton.addEventListener("click",()=>{reset();flap();});canvas.addEventListener("pointerdown",flap);
window.addEventListener("keydown",e=>{if(["Space","ArrowUp","KeyW"].includes(e.code)){e.preventDefault();flap();}});
reset();requestAnimationFrame(frame);
})();"""

def parse_brief(prompt: str) -> dict:
    if not isinstance(prompt,str) or not prompt.strip(): raise ValueError("Escreva o pedido antes de gerar.")
    if len(prompt)>4000: raise ValueError("O pedido excede 4.000 caracteres.")
    match=re.search(r"(?:nome|t[ií]tulo)(?:\s+do\s+jogo)?\s*[:=]\s*([^\n]{1,48})",prompt,re.I)
    title=(match.group(1).strip(" \t\r\n\"'") if match else "Flappy Sky 3D")
    title=re.sub(r"\s+"," ",title)[:40] or "Flappy Sky 3D"
    low=prompt.casefold()
    if any(x in low for x in ("espaço","espaco","space","neon")):
        theme={"name":"Espaço neon","sky":"#243b83","pipe":"#38e1ad","bird":"#ffdb58","accent":"#52f0c0","background":"#080d24"}
    elif any(x in low for x in ("floresta","forest","selva")):
        theme={"name":"Floresta","sky":"#236b54","pipe":"#a3d977","bird":"#ffd166","accent":"#a3d977","background":"#102b26"}
    elif any(x in low for x in ("oceano","marinho","ocean","praia")):
        theme={"name":"Oceano","sky":"#1975a8","pipe":"#3bd0b3","bird":"#ffe08a","accent":"#5de1d1","background":"#08283c"}
    else:
        theme={"name":"Pôr do sol","sky":"#8a4e9e","pipe":"#47c995","bird":"#ffd166","accent":"#ffba5c","background":"#28152f"}
    hard=any(x in low for x in ("difícil","dificil","hard","rápido","rapido","desafiador"))
    return {"title":title,"theme":theme,"speed":5.8 if hard else 4.6,"difficulty":"desafiador" if hard else "normal"}

def cover_svg(config):
    title=html.escape(config["title"]);t=config["theme"]
    return f'''<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="675" viewBox="0 0 1200 675" role="img" aria-labelledby="t d">
<title id="t">{title} — capa</title><desc id="d">Capa vetorial local de jogo arcade 3D.</desc>
<defs><linearGradient id="sky" x2="1" y2="1"><stop stop-color="{t["background"]}"/><stop offset="1" stop-color="{t["sky"]}"/></linearGradient><radialGradient id="sun"><stop stop-color="#fff4b1"/><stop offset="1" stop-color="{t["bird"]}"/></radialGradient></defs>
<rect width="1200" height="675" fill="url(#sky)"/><circle cx="910" cy="185" r="82" fill="url(#sun)"/>
<path d="M0 510Q170 380 340 505T680 495T1020 480T1200 510V675H0Z" fill="#0a1728"/>
<g fill="{t["pipe"]}" stroke="#e9fff5" stroke-opacity=".35" stroke-width="6"><path d="M770 0h92v246h-92zM752 226h128v48H752zM1000 364h92v311h-92zM982 342h128v48H982z"/></g>
<g transform="translate(505 323) rotate(-8)"><circle r="74" fill="{t["bird"]}" stroke="#fff2c1" stroke-width="10"/><path d="M-20 20Q-78 4-62-40Q-8-42 6 8Z" fill="#fff0bd"/><circle cx="28" cy="-22" r="13" fill="#172033"/><path d="M58 4l76 22-76 25z" fill="#f08c39"/></g>
<text x="76" y="130" fill="#fff" font-family="Arial,sans-serif" font-size="24" font-weight="700" letter-spacing="9">APOLLO CODE • EXPERIMENTO LOCAL</text>
<text x="72" y="220" fill="#fff" font-family="Arial,sans-serif" font-size="68" font-weight="900">{title}</text>
<text x="78" y="278" fill="#e7eef8" font-family="Arial,sans-serif" font-size="27">VOE • DESVIE • SUPERE SEU RECORDE</text>
<rect x="78" y="560" width="332" height="56" rx="28" fill="{t["accent"]}"/><text x="244" y="597" text-anchor="middle" fill="#101827" font-family="Arial,sans-serif" font-size="20" font-weight="800">JOGUE AGORA</text></svg>'''

FONT={
"A":"01110/10001/10001/11111/10001/10001/10001","B":"11110/10001/10001/11110/10001/10001/11110","C":"01111/10000/10000/10000/10000/10000/01111","D":"11110/10001/10001/10001/10001/10001/11110","E":"11111/10000/10000/11110/10000/10000/11111","F":"11111/10000/10000/11110/10000/10000/10000","G":"01111/10000/10000/10111/10001/10001/01111","H":"10001/10001/10001/11111/10001/10001/10001","I":"11111/00100/00100/00100/00100/00100/11111","J":"00111/00010/00010/00010/10010/10010/01100","K":"10001/10010/10100/11000/10100/10010/10001","L":"10000/10000/10000/10000/10000/10000/11111","M":"10001/11011/10101/10101/10001/10001/10001","N":"10001/11001/10101/10011/10001/10001/10001","O":"01110/10001/10001/10001/10001/10001/01110","P":"11110/10001/10001/11110/10000/10000/10000","Q":"01110/10001/10001/10001/10101/10010/01101","R":"11110/10001/10001/11110/10100/10010/10001","S":"01111/10000/10000/01110/00001/00001/11110","T":"11111/00100/00100/00100/00100/00100/00100","U":"10001/10001/10001/10001/10001/10001/01110","V":"10001/10001/10001/10001/10001/01010/00100","W":"10001/10001/10001/10101/10101/10101/01010","X":"10001/10001/01010/00100/01010/10001/10001","Y":"10001/10001/01010/00100/00100/00100/00100","Z":"11111/00001/00010/00100/01000/10000/11111","0":"01110/10001/10011/10101/11001/10001/01110","1":"00100/01100/00100/00100/00100/00100/01110","2":"01110/10001/00001/00010/00100/01000/11111","3":"11110/00001/00001/01110/00001/00001/11110"," ":"00000/00000/00000/00000/00000/00000/00000","-":"00000/00000/00000/11111/00000/00000/00000",".":"00000/00000/00000/00000/00000/01100/01100"}

def rect(buf,w,h,x,y,rw,rh,c):
    x0=max(0,int(x));x1=min(w,int(x+rw));y0=max(0,int(y));y1=min(h,int(y+rh))
    if x0>=x1 or y0>=y1:return
    row=bytes(c)*(x1-x0)
    for yy in range(y0,y1):
        i=(yy*w+x0)*3;buf[i:i+len(row)]=row

def circle(buf,w,h,cx,cy,r,c):
    for y in range(max(0,cy-r),min(h,cy+r+1)):
        span=int(math.sqrt(max(0,r*r-(y-cy)*(y-cy))))
        rect(buf,w,h,cx-span,y,span*2+1,1,c)

def text_bitmap(buf,w,h,value,x,y,scale,c):
    cursor=x
    for ch in value.upper():
        for row,line in enumerate(FONT.get(ch,FONT[" "]).split("/")):
            for col,bit in enumerate(line):
                if bit=="1":rect(buf,w,h,cursor+col*scale,y+row*scale,scale,scale,c)
        cursor+=6*scale

def render_frame(path,frame,config):
    w,h=640,360;buf=bytearray(w*h*3);top=(12,25,55);bottom=(75,74,135)
    for y in range(h):
        t=y/(h-1);c=tuple(int(top[i]*(1-t)+bottom[i]*t) for i in range(3))
        row=bytes(c)*w;buf[y*w*3:(y+1)*w*3]=row
    for i in range(12):circle(buf,w,h,(i*97+29)%w,(i*53+17)%180,2,(190,218,255))
    for x in range(w):
        hill=250+int(20*math.sin(x/55)+12*math.sin(x/23));rect(buf,w,h,x,hill,1,h-hill,(18,48,66))
    px=470-(frame*5)%260;gap=150+int(17*math.sin(frame*.12));q=config["theme"]["pipe"].lstrip("#")
    green=tuple(int(q[i:i+2],16) for i in (0,2,4))
    rect(buf,w,h,px,0,62,gap-55,green);rect(buf,w,h,px-8,gap-70,78,18,(210,255,235))
    rect(buf,w,h,px,gap+75,62,h-gap-75,green);rect(buf,w,h,px-8,gap+65,78,18,(210,255,235))
    by=174+int(23*math.sin(frame*.22));circle(buf,w,h,232,by,25,(255,211,91))
    circle(buf,w,h,242,by-9,6,(255,255,255));circle(buf,w,h,244,by-9,3,(15,24,42))
    rect(buf,w,h,251,by-1,26,9,(243,135,63))
    text_bitmap(buf,w,h,config["title"][:18],60,27,4,(255,255,255))
    text_bitmap(buf,w,h,"DESVIE DOS OBSTACULOS" if frame<48 else "BATA SEU RECORDE",80,315,2,(238,248,255))
    path.write_bytes(f"P6\n{w} {h}\n255\n".encode("ascii")+buf)

def create_video(dest,config):
    ffmpeg=shutil.which("ffmpeg")
    if not ffmpeg:return "unavailable_missing_ffmpeg",None
    try:
        with tempfile.TemporaryDirectory(prefix="apollo-ad-") as temp:
            folder=Path(temp)
            for frame in range(72):render_frame(folder/f"frame-{frame:03d}.ppm",frame,config)
            cmd=[ffmpeg,"-hide_banner","-loglevel","error","-y","-framerate","24","-i",str(folder/"frame-%03d.ppm"),"-frames:v","72","-an","-c:v","libx264","-preset","ultrafast","-crf","27","-pix_fmt","yuv420p","-movflags","+faststart",str(dest)]
            result=subprocess.run(cmd,check=False,capture_output=True,text=True,timeout=90)
            if result.returncode or not dest.is_file() or dest.stat().st_size<1024:
                dest.unlink(missing_ok=True);return "failed_ffmpeg",(result.stderr or "FFmpeg não produziu MP4.")[-500:]
        if dest.read_bytes()[4:8]!=b"ftyp":
            dest.unlink(missing_ok=True);return "failed_invalid_mp4","Assinatura MP4 inválida."
        return "generated_with_local_ffmpeg",None
    except (OSError,subprocess.TimeoutExpired) as exc:
        dest.unlink(missing_ok=True);return "failed_local_video_tool",type(exc).__name__

def slugify(value):
    return re.sub(r"[^a-z0-9]+","-",value.casefold()).strip("-")[:42] or "apollo-project"

def generate_project(prompt,output_root):
    config=parse_brief(prompt);root=Path(output_root).expanduser().resolve();root.mkdir(parents=True,exist_ok=True)
    base=slugify(config["title"]);project=root/base;n=2
    while project.exists():project=root/f"{base}-{n}";n+=1
    project.mkdir(mode=0o700);title=html.escape(config["title"])
    (project/"index.html").write_text(f"""<!doctype html><html lang="pt-BR"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title><link rel="stylesheet" href="game.css"><script src="config.js"></script><script src="game.js" defer></script></head><body><main class="shell"><header class="top"><div class="brand">{title} · ARCADE 3D</div><div class="score">Pontos: <span id="score">0</span></div></header><section class="stage"><canvas id="game" width="960" height="540" aria-label="Jogo tridimensional de voo e obstáculos"></canvas><div id="overlay" class="overlay"><div class="panel"><h1 id="overlay-title">{title}</h1><p id="overlay-text">Atravesse os espaços entre os obstáculos. Pressione espaço, seta para cima ou toque na tela para impulsionar.</p><button id="start-button" type="button">Começar a jogar</button></div></div></section><p class="help">Controles: Espaço · ↑ · W · toque/clique. Sem APIs externas.</p></main></body></html>""",encoding="utf-8")
    (project/"game.css").write_text(GAME_CSS,encoding="utf-8")
    (project/"config.js").write_text(GAME_CONFIG_JS.replace("__CONFIG_JSON__",json.dumps(config,ensure_ascii=False)),encoding="utf-8")
    (project/"game.js").write_text(GAME_JS,encoding="utf-8")
    (project/"cover.svg").write_text(cover_svg(config),encoding="utf-8")
    video_status,video_error=create_video(project/"ad.mp4",config)
    readme=f"""# {config["title"]}

Protótipo experimental criado pelo Apollo Studio local.

- Jogo: template paramétrico WebGL; não gerado pelo modelo Apollo.
- Capa: SVG vetorial por regras e formas; não gerada por modelo de imagem.
- Anúncio: {video_status}; quadros PPM locais codificados com FFmpeg.
- Modelo Apollo: não chamado; nenhum checkpoint treinado foi necessário.
- APIs externas de inferência: nenhuma.

Abra index.html em Chrome, Edge ou Firefox moderno. Controles: Espaço, seta para cima, W ou toque/clique.
"""
    (project/"README.txt").write_text(readme,encoding="utf-8")
    archive=root/(project.name+".zip")
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED,compresslevel=6) as bundle:
        for item in sorted(project.iterdir()):
            if item.is_file():bundle.write(item,arcname=f"{project.name}/{item.name}")
    files={"game":f"{project.name}/index.html","cover":f"{project.name}/cover.svg","readme":f"{project.name}/README.txt","archive":archive.name}
    if video_status=="generated_with_local_ffmpeg":files["video"]=f"{project.name}/ad.mp4"
    return {"project_dir":str(project),"project_name":project.name,"title":config["title"],
      "theme":config["theme"]["name"],"difficulty":config["difficulty"],"video_status":video_status,
      "video_error":video_error,"files":files,
      "provenance":{"apollo_model":"not_used_no_trained_checkpoint_required",
        "programming":"local_parametric_webgl_template","image":"locally_generated_svg_shapes_and_rules",
        "video":"local_ppm_frames_encoded_by_ffmpeg" if video_status=="generated_with_local_ffmpeg" else video_status}}

def main():
    parser=argparse.ArgumentParser(description="Gera um protótipo arcade local sem modelo externo.")
    parser.add_argument("--prompt",required=True);parser.add_argument("--out",default="experimental/outputs")
    args=parser.parse_args();print(json.dumps(generate_project(args.prompt,args.out),ensure_ascii=False,indent=2))
if __name__=="__main__":main()
