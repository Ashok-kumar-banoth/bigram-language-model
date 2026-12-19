"""Training, full validation, deterministic checkpoint/resume and inference profiling."""
import math
import os
import platform
import random
import statistics
import time
from dataclasses import asdict
from pathlib import Path
import torch
from torch.nn import functional as F
from .data import batch,load_data,validation_batches
from .model import Config,GPT,count_parameters
from .tokenizer import Tokenizer

def seed_all(seed,threads):
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    random.seed(seed)
    torch.use_deterministic_algorithms(True)

def lr_at(step,steps,base,warmup):
    if step<warmup:
        return base*(step+1)/warmup
    progress=(step-warmup)/max(1,steps-warmup-1)
    return base*(.1+.9*(1+math.cos(math.pi*progress))/2)

def bigram_table(train,vocab):
    counts=torch.bincount(train[:-1]*vocab+train[1:],minlength=vocab*vocab).reshape(vocab,vocab).float()+1
    return (counts/counts.sum(1,keepdim=True)).log()

@torch.inference_mode()
def evaluate(predict,val,tok,context,batch_size,device):
    total=n=0
    for x,y in validation_batches(val,context,batch_size):
        logits=predict(x.to(device))
        total+=F.cross_entropy(logits.flatten(0,1),y.to(device).reshape(-1),reduction="sum").item()
        n+=y.numel()
    byte_count=sum(len(tok.token_bytes(t)) for t in val[1:].tolist())
    return dict(loss=total/n,perplexity=math.exp(total/n),bits_per_byte=total/(math.log(2)*byte_count),targets=n,target_bytes=byte_count)

def checkpoint(path,state):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    torch.save(state,tmp)
    os.replace(tmp,path)

def train(args):
    seed_all(args.seed,args.threads)
    tok,tr,va,digest=load_data(args.data,args.tokenizer,args.vocab)
    c=Config(tok.vocab_size,args.context,args.width,args.heads,args.layers,args.dropout)
    if len(tr)<=c.context or len(va)<2:
        raise ValueError("Corpus too small")
    if min(args.steps,args.batch,args.accum,args.eval_interval,args.threads)<=0 or args.lr<=0 or args.clip<=0 or not 0<=args.warmup<=args.steps:
        raise ValueError("Invalid training settings")
    settings={k:getattr(args,k) for k in ("steps","batch","accum","lr","warmup","clip","seed","threads","eval_interval","device")}
    device=args.device
    model=GPT(c).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr)
    gen=torch.Generator().manual_seed(args.seed+1)
    start=0
    history=[]
    elapsed=0.
    if args.resume:
        saved=torch.load(args.output,map_location="cpu",weights_only=True)
        if (saved["config"],saved["settings"],saved["sha256"],saved["tokenizer"])!=(asdict(c),settings,digest,tok.state()):
            raise ValueError("Resume requires identical configuration, corpus and tokenizer")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        gen.set_state(saved["batch_rng"])
        torch.set_rng_state(saved["torch_rng"])
        if device.startswith("cuda"):
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        start,history,elapsed=saved["step"],saved["history"],saved["training_seconds"]
    until=min(args.steps,args.stop_after if args.stop_after is not None else args.steps)
    if until<start or until<1:
        raise ValueError("Invalid stop step")
    bigram=bigram_table(tr,tok.vocab_size).to(device)
    baseline=evaluate(lambda x:bigram[x],va,tok,c.context,args.batch,device)
    model.train()
    for step in range(start,until):
        t0=time.perf_counter()
        lr=lr_at(step,args.steps,args.lr,args.warmup)
        for g in opt.param_groups:
            g["lr"]=lr
        opt.zero_grad(set_to_none=True)
        running=0.
        for _ in range(args.accum):
            x,y=batch(tr,args.batch,c.context,gen,device)
            logits,_=model(x)
            loss=F.cross_entropy(logits.flatten(0,1),y.reshape(-1))
            (loss/args.accum).backward()
            running+=loss.item()/args.accum
        torch.nn.utils.clip_grad_norm_(model.parameters(),args.clip)
        opt.step()
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        elapsed+=time.perf_counter()-t0
        if (step+1)%args.eval_interval==0 or step+1==until:
            model.eval()
            metrics=evaluate(lambda x:model(x)[0],va,tok,c.context,args.batch,device)
            if (step+1)%args.eval_interval==0 or step+1==args.steps:
                history.append(dict(step=step+1,train_loss=running,lr=lr,**metrics))
            print(f"step {step+1}: train {running:.4f}, val {metrics['loss']:.4f}",flush=True)
            model.train()
            checkpoint(args.output,dict(config=asdict(c),settings=settings,sha256=digest,tokenizer=tok.state(),model=model.state_dict(),optimizer=opt.state_dict(),batch_rng=gen.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if device.startswith("cuda") else [],step=step+1,history=history,training_seconds=elapsed))
    model.eval()
    val=evaluate(lambda x:model(x)[0],va,tok,c.context,args.batch,device)
    return dict(config=asdict(c),settings=settings,sha256=digest,tokenizer=args.tokenizer,train_tokens=len(tr),validation_tokens=len(va),parameters=count_parameters(model),bigram_parameters=tok.vocab_size**2,bigram=baseline,transformer=val,training_seconds=elapsed,completed_steps=until,history=history,environment=environment(device))

def environment(device):
    cpu=platform.processor()
    if Path("/proc/cpuinfo").exists():
        cpu=next((s.split(":",1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines() if s.startswith("model name")),cpu)
    return dict(python=platform.python_version(),torch=str(torch.__version__),os=platform.system(),cpu=cpu,device=device,threads=torch.get_num_threads())

def load_model(path,device):
    state=torch.load(path,map_location="cpu",weights_only=True)
    tok=Tokenizer(**state["tokenizer"])
    model=GPT(Config(**state["config"])).to(device)
    model.load_state_dict(state["model"])
    return model.eval(),tok

@torch.inference_mode()
def profile(model,prompts,steps,repeats,seed):
    device=next(model.parameters()).device
    gen=torch.Generator().manual_seed(seed)
    def sync():
        if device.type=="cuda":
            torch.cuda.synchronize()
    rows=[]
    for length in prompts:
        if length+steps>model.config.context or min(length,steps,repeats)<1:
            raise ValueError("Benchmark must fit context and use positive sizes")
        ids=torch.randint(model.config.vocab_size,(1,length),generator=gen).to(device)
        outputs=[model.generate(ids,steps,cache=mode) for mode in (False,True)]
        if not torch.equal(*outputs):
            raise AssertionError("Greedy outputs differ")
        timings={False:[],True:[]}
        for rep in range(repeats):
            for mode in ((False,True) if rep%2==0 else (True,False)):
                sync()
                t0=time.perf_counter()
                model.generate(ids,steps,cache=mode)
                sync()
                timings[mode].append(time.perf_counter()-t0)
        unc,cached=(statistics.median(timings[k]) for k in (False,True))
        bytes_kv=2*model.config.layers*(length+steps-1)*model.config.width*next(model.parameters()).element_size()
        rows.append(dict(prompt_tokens=length,new_tokens=steps,repeats=repeats,uncached_tokens_per_second=steps/unc,cached_tokens_per_second=steps/cached,speedup=unc/cached,logical_cache_bytes=bytes_kv,greedy_match=True,uncached_seconds=timings[False],cached_seconds=timings[True]))
    return rows
