from argparse import Namespace
import pytest
import torch
from lm_lab.model import GPT,Config,count_parameters
from lm_lab.tokenizer import Tokenizer
from lm_lab.data import validation_batches,batch
from lm_lab.experiment import train,lr_at,bigram_table,evaluate,profile

@pytest.fixture(autouse=True)
def cpu():
    torch.manual_seed(123)
    torch.set_num_threads(1)

@pytest.fixture
def model():
    return GPT(Config(23,context=16,width=24,heads=4,layers=2,dropout=.15)).eval()

@pytest.mark.parametrize("kind",["char","bpe"])
def test_tokenization(kind):
    text="Hello hello, café! Hello hello, café!\n"
    tok=Tokenizer.fit(text,kind,280)
    assert tok.decode(tok.encode(text))==text
    assert Tokenizer(**tok.state()).encode(text)==tok.encode(text)
    assert tok.state()==Tokenizer.fit(text,kind,280).state()

def test_bpe_unseen_unicode():
    tok=Tokenizer.fit("abba abba","bpe",270)
    assert tok.decode(tok.encode("新🙂"))=="新🙂"

def test_bpe_merges():
    tok=Tokenizer.fit("banana banana banana","bpe",270)
    assert len(tok.encode("banana"))<6

def test_training_only_character_vocab():
    tok=Tokenizer.fit("abc","char")
    with pytest.raises(KeyError):
        tok.encode("z")

@pytest.mark.parametrize("kwargs",[{"width":25},{"heads":0},{"context":0},{"dropout":1}])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        Config(23,**kwargs)

def test_causal_mask(model):
    x=torch.randint(23,(2,12))
    y=x.clone()
    y[:,6:]=(y[:,6:]+1)%23
    torch.testing.assert_close(model(x)[0][:,:6],model(y)[0][:,:6])

@pytest.mark.parametrize("prefix,chunk",[(1,1),(3,4),(8,2),(12,4)])
def test_chunked_cache_logits(model,prefix,chunk):
    x=torch.randint(23,(2,prefix+chunk))
    with torch.no_grad():
        _,past=model(x[:,:prefix],use_cache=True)
        new,full=model(x[:,prefix:],past,use_cache=True)
        torch.testing.assert_close(new,model(x)[0][:,prefix:],atol=1e-6,rtol=1e-5)
        assert len(full)==2
        assert full[0][0].shape==(2,4,prefix+chunk,6)

@pytest.mark.parametrize("prompt,steps",[(3,5),(15,8),(20,4),(1,0)])
def test_generation_exact_including_rollover(model,prompt,steps):
    x=torch.randint(23,(2,prompt))
    assert torch.equal(model.generate(x,steps),model.generate(x,steps,cache=False))

def test_tied_weights(model):
    assert model.head.weight is model.token.weight
    assert count_parameters(model)==sum(p.numel() for p in model.parameters())

def test_context_limit(model):
    with pytest.raises(ValueError):
        model(torch.zeros((1,17),dtype=torch.long))

def test_cache_in_training(model):
    _,past=model(torch.ones((1,3),dtype=torch.long),use_cache=True)
    model.train()
    with pytest.raises(ValueError):
        model(torch.ones((1,1),dtype=torch.long),past,use_cache=True)

def test_batch_shift_and_reproducibility():
    d=torch.arange(50)
    x,y=batch(d,4,8,torch.Generator().manual_seed(1),"cpu")
    xx,yy=batch(d,4,8,torch.Generator().manual_seed(1),"cpu")
    assert torch.equal(x,xx) and torch.equal(y,yy)
    assert torch.equal(x+1,y)

@pytest.mark.parametrize("n",[2,9,23,33])
def test_all_validation_targets(n):
    d=torch.arange(n)
    ys=torch.cat([y.flatten() for _,y in validation_batches(d,8,2)])
    assert torch.equal(ys,d[1:])

def test_bigram_normalization():
    table=bigram_table(torch.tensor([0,1,0,1,0]),3)
    torch.testing.assert_close(table.exp().sum(1),torch.ones(3))
    assert torch.isfinite(table).all()

def test_validation_bits():
    tok=Tokenizer.fit("ab","char")
    data=torch.tensor([0,1,0,1])
    m=evaluate(lambda x:torch.zeros(*x.shape,2),data,tok,2,2,"cpu")
    assert m["targets"]==3 and m["bits_per_byte"]==pytest.approx(1)
    assert m["perplexity"]==pytest.approx(2)

def test_schedule():
    assert lr_at(0,10,1,2)==.5
    assert lr_at(1,10,1,2)==1
    assert lr_at(2,10,1,2)==1
    assert lr_at(9,10,1,2)==pytest.approx(.1)

def settings(tmp_path,out):
    path=tmp_path/"corpus.txt"
    path.write_text("ababca abcba "*70,encoding="utf-8")
    return Namespace(data=str(path),tokenizer="char",vocab=256,context=8,width=16,heads=4,layers=1,dropout=.2,steps=6,batch=2,accum=2,lr=.001,warmup=2,clip=1.,seed=4,threads=1,eval_interval=3,device="cpu",output=str(tmp_path/out),resume=False,stop_after=None)

def test_exact_resume(tmp_path):
    a=settings(tmp_path,"full.pt")
    b=settings(tmp_path,"split.pt")
    full=train(a)
    b.stop_after=2
    train(b)
    b.resume=True
    b.stop_after=None
    resumed=train(b)
    state1=torch.load(a.output,weights_only=True)
    state2=torch.load(b.output,weights_only=True)
    for key in state1["model"]:
        assert torch.equal(state1["model"][key],state2["model"][key])
    assert full["history"]==resumed["history"]
    assert full["transformer"]==resumed["transformer"]

def test_resume_mismatch(tmp_path):
    a=settings(tmp_path,"run.pt")
    a.stop_after=1
    train(a)
    a.resume=True
    a.lr=.02
    with pytest.raises(ValueError,match="identical"):
        train(a)

def test_profile(model):
    rows=profile(model,[3,8],4,2,42)
    assert all(r["greedy_match"] and r["speedup"]>0 for r in rows)
    assert rows[1]["logical_cache_bytes"]>rows[0]["logical_cache_bytes"]

@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA unavailable")
def test_cuda_positions_and_cache(model):
    model=model.cuda()
    x=torch.randint(23,(1,4),device="cuda")
    assert torch.equal(model.generate(x,4),model.generate(x,4,cache=False))
