"""CLI for training, generation and inference benchmarking."""
import argparse
import json
from pathlib import Path
import torch
from .experiment import train,load_model,profile,environment,seed_all

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    t=sub.add_parser("train")
    t.add_argument("--data",required=True)
    t.add_argument("--tokenizer",choices=["char","bpe"],default="char")
    for name,default in dict(vocab=384,context=128,width=96,heads=4,layers=3,steps=300,batch=16,accum=1,warmup=20,seed=42,threads=2,eval_interval=100).items():
        t.add_argument("--"+name.replace("_","-"),type=int,default=default)
    for name,default in dict(dropout=.1,lr=.001,clip=1.).items():
        t.add_argument("--"+name,type=float,default=default)
    t.add_argument("--device",default="cpu")
    t.add_argument("--output",required=True)
    t.add_argument("--resume",action="store_true")
    t.add_argument("--stop-after",type=int)
    t.add_argument("--report")
    for name in ("generate","benchmark"):
        s=sub.add_parser(name)
        s.add_argument("--checkpoint",required=True)
        s.add_argument("--device",default="cpu")
        s.add_argument("--threads",type=int,default=2)
        s.add_argument("--seed",type=int,default=42)
        s.add_argument("--steps",type=int,default=32)
        if name=="generate":
            s.add_argument("--prompt",required=True)
            s.add_argument("--temperature",type=float,default=.8)
            s.add_argument("--uncached",action="store_true")
        else:
            s.add_argument("--prompts",type=int,nargs="+",default=[8,32,96])
            s.add_argument("--repeats",type=int,default=5)
            s.add_argument("--report")
    a=p.parse_args(argv)
    if a.command=="train":
        result=train(a)
    else:
        seed_all(a.seed,a.threads)
        model,tok=load_model(a.checkpoint,a.device)
        if a.command=="generate":
            ids=torch.tensor([tok.encode(a.prompt)],dtype=torch.long,device=a.device)
            print(tok.decode(model.generate(ids,a.steps,cache=not a.uncached,temperature=a.temperature)[0].tolist()))
            return
        result=dict(environment=environment(a.device),config=vars(model.config),rows=profile(model,a.prompts,a.steps,a.repeats,a.seed))
    content=json.dumps(result,indent=2)
    if a.report:
        path=Path(a.report)
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(content+"\n",encoding="utf-8")
    print(content)

if __name__=="__main__":
    main()
