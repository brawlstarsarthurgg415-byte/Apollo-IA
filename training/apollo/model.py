"""Randomly initialized causal decoder Transformer. No pretrained parameters."""
import torch
from torch import nn
class ApolloConfig:
    def __init__(self,vocab_size,context=128,width=128,layers=4,heads=4,dropout=0.1):
        if width%heads: raise ValueError("width must be divisible by heads")
        self.vocab_size=vocab_size; self.context=context; self.width=width; self.layers=layers; self.heads=heads; self.dropout=dropout
    def to_dict(self): return vars(self).copy()
class ApolloLM(nn.Module):
    def __init__(self,config):
        super().__init__(); self.config=config
        self.token=nn.Embedding(config.vocab_size,config.width); self.position=nn.Embedding(config.context,config.width)
        layer=nn.TransformerEncoderLayer(config.width,config.heads,config.width*4,config.dropout,batch_first=True,norm_first=True,activation="gelu")
        self.blocks=nn.TransformerEncoder(layer,config.layers,enable_nested_tensor=False); self.norm=nn.LayerNorm(config.width)
        self.head=nn.Linear(config.width,config.vocab_size,bias=False); self.head.weight=self.token.weight
        self.apply(self._init)
    @staticmethod
    def _init(m):
        if isinstance(m,(nn.Linear,nn.Embedding)):
            nn.init.normal_(m.weight,mean=0.0,std=0.02)
            if isinstance(m,nn.Linear) and m.bias is not None: nn.init.zeros_(m.bias)
    def forward(self,ids):
        b,n=ids.shape
        if n>self.config.context: raise ValueError("sequence exceeds model context")
        pos=torch.arange(n,device=ids.device).unsqueeze(0); x=self.token(ids)+self.position(pos)
        mask=torch.triu(torch.ones(n,n,device=ids.device,dtype=torch.bool),diagonal=1)
        return self.head(self.norm(self.blocks(x,mask=mask)))
