"""Byte-level BPE tokenizer trained only on supplied corpus text."""
import json
from collections import Counter
from pathlib import Path
SPECIAL=4
class ByteBPETokenizer:
 def __init__(self,merges=None): self.merges=[tuple(x) for x in (merges or [])]; self.ranks={p:i for i,p in enumerate(self.merges)}; self.vocab_size=SPECIAL+256+len(self.merges)
 @classmethod
 def train(cls,texts,vocab_size=512,min_pair_frequency=2):
  seqs=[list(t.encode("utf-8")) for t in texts if t]; merges=[]
  while SPECIAL+256+len(merges)<max(SPECIAL+256,int(vocab_size)):
   counts=Counter()
   for s in seqs: counts.update(zip(s,s[1:]))
   if not counts: break
   pair,n=counts.most_common(1)[0]
   if n<min_pair_frequency: break
   new=256+len(merges); merges.append(pair); updated=[]
   for s in seqs:
    out=[]; i=0
    while i<len(s):
     if i+1<len(s) and (s[i],s[i+1])==pair: out.append(new); i+=2
     else: out.append(s[i]); i+=1
    updated.append(out)
   seqs=updated
  return cls(merges)
 def encode(self,text,add_special_tokens=True):
  ids=[SPECIAL+b for b in text.encode("utf-8")]
  while len(ids)>1:
   choice=None; rank=None
   for i in range(len(ids)-1):
    pair=(ids[i]-SPECIAL,ids[i+1]-SPECIAL); r=self.ranks.get(pair)
    if r is not None and (rank is None or r<rank): choice=i; rank=r
   if choice is None: break
   ids[choice:choice+2]=[SPECIAL+256+rank]
  return ([1]+ids+[2]) if add_special_tokens else ids
 def decode(self,ids,skip_special_tokens=True):
  expanded=[]
  for left,right in self.merges:
   def raw(x): return bytes([x]) if 0<=x<256 else expanded[x-256]
   expanded.append(raw(left)+raw(right))
  out=bytearray()
  for x in ids:
   if SPECIAL<=x<SPECIAL+256: out.append(x-SPECIAL)
   elif SPECIAL+256<=x<self.vocab_size: out.extend(expanded[x-(SPECIAL+256)])
   elif not skip_special_tokens and x<4: out.extend(("<special:%d>"%x).encode())
  return out.decode("utf-8",errors="replace")
 def save(self,path): Path(path).write_text(json.dumps({"format":"apollo-byte-bpe-v1","merges":self.merges}),encoding="utf-8")
 @classmethod
 def load(cls,path):
  d=json.loads(Path(path).read_text(encoding="utf-8"))
  if d.get("format")!="apollo-byte-bpe-v1": raise ValueError("Unsupported tokenizer format")
  return cls(d["merges"])
