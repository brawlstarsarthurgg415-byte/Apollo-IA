import argparse,json,random,time
from pathlib import Path
import torch
import torch.nn.functional as F
from apollo.tokenizer import ByteBPETokenizer
from apollo.model import ApolloConfig,ApolloLM

def load_texts(folder):
    paths=sorted(Path(folder).rglob("*.txt")); texts=[]
    for p in paths:
        if p.stat().st_size>20_000_000: raise ValueError("Corpus file exceeds 20 MB starter limit: "+str(p))
        texts.append(p.read_text(encoding="utf-8",errors="strict"))
    if not texts: raise ValueError("No .txt corpus files found")
    return texts

def batch(tokens,size,ctx,device):
    data=torch.tensor(tokens,dtype=torch.long)
    if len(data)<ctx+2: raise ValueError("Corpus too small for context window")
    starts=torch.randint(0,len(data)-ctx-1,(size,)); x=torch.stack([data[i:i+ctx] for i in starts]).to(device); y=torch.stack([data[i+1:i+ctx+1] for i in starts]).to(device)
    return x,y

def main():
    p=argparse.ArgumentParser(); p.add_argument("--data",default="data/corpus"); p.add_argument("--out",default="runs/apollo-small"); p.add_argument("--steps",type=int,default=200); p.add_argument("--batch-size",type=int,default=8); p.add_argument("--context",type=int,default=128); p.add_argument("--width",type=int,default=128); p.add_argument("--layers",type=int,default=4); p.add_argument("--heads",type=int,default=4); p.add_argument("--vocab-size",type=int,default=512); p.add_argument("--lr",type=float,default=3e-4); p.add_argument("--checkpoint-every",type=int,default=50); p.add_argument("--resume",action="store_true"); a=p.parse_args()
    if min(a.steps,a.batch_size,a.context,a.width,a.layers,a.heads)<1: raise SystemExit("All sizes and steps must be positive")
    random.seed(42); torch.manual_seed(42); device="cuda" if torch.cuda.is_available() else "cpu"; out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    texts=load_texts(a.data); corpus="\\n".join(texts); cut=max(1,int(len(corpus)*.95)); train_text=corpus[:cut]; val_text=corpus[cut:]; tp=out/"tokenizer.json"
    tok=ByteBPETokenizer.load(tp) if a.resume and tp.exists() else ByteBPETokenizer.train([train_text],a.vocab_size)
    tok.save(tp); train_ids=tok.encode(train_text); val_ids=tok.encode(val_text) if val_text else []
    if len(val_ids)<a.context+2: val_ids=train_ids[-max(a.context*4,a.context+2):]
    cfg=ApolloConfig(tok.vocab_size,a.context,a.width,a.layers,a.heads); model=ApolloLM(cfg).to(device); opt=torch.optim.AdamW(model.parameters(),lr=a.lr); step=0; history=[]; cp=out/"checkpoint.pt"
    if a.resume and cp.exists():
        s=torch.load(cp,map_location=device,weights_only=False)
        if s["config"]!=cfg.to_dict(): raise ValueError("Checkpoint architecture mismatch")
        model.load_state_dict(s["model"]); opt.load_state_dict(s["optimizer"]); step=s["step"]; history=s.get("history",[]); torch.set_rng_state(s["rng"])
        if device=="cuda" and s.get("cuda_rng"): torch.cuda.set_rng_state_all(s["cuda_rng"])
    started=time.time(); model.train()
    for n in range(step+1,step+a.steps+1):
        x,y=batch(train_ids,a.batch_size,a.context,device); loss=F.cross_entropy(model(x).reshape(-1,tok.vocab_size),y.reshape(-1)); opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
        if n%10==0 or n==1:
            model.eval()
            with torch.no_grad(): vx,vy=batch(val_ids,min(a.batch_size,4),a.context,device); vl=float(F.cross_entropy(model(vx).reshape(-1,tok.vocab_size),vy.reshape(-1)).item())
            model.train(); row={"step":n,"train_loss":float(loss.item()),"validation_loss":vl}; history.append(row); print(json.dumps(row),flush=True)
        if n%a.checkpoint_every==0 or n==step+a.steps:
            torch.save({"step":n,"config":cfg.to_dict(),"model":model.state_dict(),"optimizer":opt.state_dict(),"history":history,"rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state_all() if device=="cuda" else None},cp); print("Checkpoint saved at step",n,flush=True)
    summary={"status":"training_run_completed","steps":step+a.steps,"device":device,"parameters":sum(x.numel() for x in model.parameters()),"elapsed_seconds":round(time.time()-started,2),"metrics":history[-1] if history else None,"initialization":"random","pretrained_weights":False}
    (out/"training-summary.json").write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2))
if __name__=="__main__": main()
