"""Local generation from an Apollo checkpoint; requires trained weights and PyTorch."""
import argparse,torch
from apollo.model import ApolloConfig,ApolloLM
from apollo.tokenizer import ByteBPETokenizer

def main():
 p=argparse.ArgumentParser();p.add_argument("--checkpoint",default="runs/apollo-small/checkpoint.pt");p.add_argument("--prompt",required=True);p.add_argument("--tokens",type=int,default=100);p.add_argument("--temperature",type=float,default=0.8);a=p.parse_args()
 if a.tokens<1 or a.tokens>512:raise SystemExit("tokens must be between 1 and 512")
 if a.temperature<=0:raise SystemExit("temperature must be positive")
 dev="cuda" if torch.cuda.is_available() else "cpu";s=torch.load(a.checkpoint,map_location=dev,weights_only=False);cfg=ApolloConfig(**s["config"]);tok=ByteBPETokenizer.load(__import__("pathlib").Path(a.checkpoint).parent/"tokenizer.json");m=ApolloLM(cfg).to(dev);m.load_state_dict(s["model"]);m.eval();ids=tok.encode(a.prompt)
 with torch.no_grad():
  for _ in range(a.tokens):
   x=torch.tensor(ids[-cfg.context:],device=dev).unsqueeze(0);logits=m(x)[0,-1]/a.temperature;next_id=int(torch.multinomial(torch.softmax(logits,dim=-1),1).item());ids.append(next_id)
   if next_id==2:break
 print(tok.decode(ids))
if __name__=="__main__":main()
