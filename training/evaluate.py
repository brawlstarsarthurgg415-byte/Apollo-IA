import argparse,json,math
from pathlib import Path
import torch
import torch.nn.functional as F
from apollo.model import ApolloConfig,ApolloLM
from apollo.tokenizer import ByteBPETokenizer
from train import load_texts

def main():
 p=argparse.ArgumentParser(); p.add_argument("--data",default="data/corpus"); p.add_argument("--checkpoint",default="runs/apollo-small/checkpoint.pt"); a=p.parse_args(); dev="cuda" if torch.cuda.is_available() else "cpu"
 s=torch.load(a.checkpoint,map_location=dev,weights_only=False); cfg=ApolloConfig(**s["config"]); tok=ByteBPETokenizer.load(Path(a.checkpoint).parent/"tokenizer.json"); corpus="\\n".join(load_texts(a.data)); val=tok.encode(corpus[int(len(corpus)*.95):],add_special_tokens=False)
 if len(val)<cfg.context+2: raise SystemExit("Insufficient held-out tokens")
 model=ApolloLM(cfg).to(dev); model.load_state_dict(s["model"]); model.eval(); losses=[]
 with torch.no_grad():
  for i in range(0,len(val)-cfg.context-1,cfg.context):
   z=torch.tensor(val[i:i+cfg.context+1],device=dev).unsqueeze(0); losses.append(float(F.cross_entropy(model(z[:,:-1]).reshape(-1,cfg.vocab_size),z[:,1:].reshape(-1)).item()))
 mean=sum(losses)/len(losses); print(json.dumps({"tokens_evaluated":len(losses)*cfg.context,"mean_loss":mean,"perplexity":math.exp(min(mean,20)),"checkpoint_step":s["step"],"warning":"Perplexity is not a coding benchmark."},indent=2))
if __name__=="__main__": main()
