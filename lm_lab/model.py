"""Pre-norm decoder-only Transformer, causal attention, tied embeddings and KV cache."""
from dataclasses import dataclass
import torch
from torch import nn

@dataclass(frozen=True)
class Config:
    vocab_size:int
    context:int=128
    width:int=96
    heads:int=4
    layers:int=3
    dropout:float=.1

    def __post_init__(self):
        if min(self.vocab_size,self.context,self.width,self.heads,self.layers)<1 or self.width%self.heads:
            raise ValueError("Positive dimensions and width divisible by heads required")
        if not 0<=self.dropout<1:
            raise ValueError("Invalid dropout")

class Attention(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.heads=c.heads
        self.qkv=nn.Linear(c.width,3*c.width)
        self.proj=nn.Linear(c.width,c.width)
        self.dropout=nn.Dropout(c.dropout)

    def forward(self,x,past=None):
        b,t,w=x.shape
        d=w//self.heads
        q,k,v=self.qkv(x).reshape(b,t,3,self.heads,d).permute(2,0,3,1,4).unbind(0)
        offset=0
        if past is not None:
            offset=past[0].size(-2)
            k=torch.cat((past[0],k),dim=-2)
            v=torch.cat((past[1],v),dim=-2)
        scores=q@k.transpose(-2,-1)*d**-.5
        allowed=torch.arange(k.size(-2),device=x.device)[None,:]<=(offset+torch.arange(t,device=x.device))[:,None]
        probs=self.dropout(scores.masked_fill(~allowed,float("-inf")).softmax(-1))
        y=(probs@v).transpose(1,2).reshape(b,t,w)
        return self.proj(y),(k,v)

class Block(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.ln1=nn.LayerNorm(c.width)
        self.attn=Attention(c)
        self.ln2=nn.LayerNorm(c.width)
        self.ff=nn.Sequential(nn.Linear(c.width,4*c.width),nn.GELU(),nn.Linear(4*c.width,c.width),nn.Dropout(c.dropout))

    def forward(self,x,past=None):
        a,cache=self.attn(self.ln1(x),past)
        x=x+a
        return x+self.ff(self.ln2(x)),cache

class GPT(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.config=c
        self.token=nn.Embedding(c.vocab_size,c.width)
        self.pos=nn.Embedding(c.context,c.width)
        self.blocks=nn.ModuleList(Block(c) for _ in range(c.layers))
        self.norm=nn.LayerNorm(c.width)
        self.head=nn.Linear(c.width,c.vocab_size,bias=False)
        self.apply(self.initialize)
        self.head.weight=self.token.weight

    @staticmethod
    def initialize(m):
        if isinstance(m,(nn.Linear,nn.Embedding)):
            nn.init.normal_(m.weight,std=.02)
            if isinstance(m,nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self,ids,past=None,use_cache=False):
        t=ids.size(1)
        offset=0 if past is None else past[0][0].size(-2)
        if t<1 or offset+t>self.config.context:
            raise ValueError("Input empty or exceeds context")
        if past is not None and (self.training or not use_cache):
            raise ValueError("Cache inference only")
        x=self.token(ids)+self.pos(torch.arange(offset,offset+t,device=ids.device))
        caches=[]
        for i,block in enumerate(self.blocks):
            x,cache=block(x,None if past is None else past[i])
            if use_cache:
                caches.append(cache)
        return self.head(self.norm(x)),tuple(caches) if use_cache else None

    @torch.inference_mode()
    def generate(self,ids,steps,cache=True,temperature=0.,generator=None):
        if self.training:
            raise ValueError("Call eval before generation")
        if steps<0 or temperature<0 or not ids.size(1):
            raise ValueError("Invalid generation settings")
        past=None
        for _ in range(steps):
            if cache and past is not None and past[0][0].size(-2)<self.config.context:
                x=ids[:,-1:]
            else:
                # Window rollover resets learned absolute positions: rebuild, not evict.
                past=None
                x=ids[:,-self.config.context:]
            logits,past=self(x,past,use_cache=cache)
            last=logits[:,-1]
            nxt=last.argmax(-1,keepdim=True) if temperature==0 else torch.multinomial((last/temperature).softmax(-1),1,generator=generator)
            ids=torch.cat((ids,nxt),dim=1)
        return ids

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
