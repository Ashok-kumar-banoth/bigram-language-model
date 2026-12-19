import hashlib
from pathlib import Path
import torch
from .tokenizer import Tokenizer

def load_data(path,kind,vocab_size):
    raw=Path(path).read_bytes()
    text=raw.decode("utf-8")
    cut=int(.9*len(text))
    tr,va=text[:cut],text[cut:]
    tok=Tokenizer.fit(tr,kind,vocab_size)
    return tok,torch.tensor(tok.encode(tr),dtype=torch.long),torch.tensor(tok.encode(va),dtype=torch.long),hashlib.sha256(raw).hexdigest()

def batch(data,batch_size,context,generator,device):
    starts=torch.randint(len(data)-context,(batch_size,),generator=generator)
    seq=data[starts[:,None]+torch.arange(context+1)]
    return seq[:,:-1].to(device),seq[:,1:].to(device)

def validation_batches(data,context,batch_size):
    full=(len(data)-1)//context
    for start in range(0,full,batch_size):
        idx=torch.arange(start,min(full,start+batch_size))[:,None]*context+torch.arange(context+1)
        seq=data[idx]
        yield seq[:,:-1],seq[:,1:]
    if full*context<len(data)-1:
        seq=data[full*context:][None,:]
        yield seq[:,:-1],seq[:,1:]
