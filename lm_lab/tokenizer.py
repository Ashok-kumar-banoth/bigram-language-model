"""Train-only character alphabet and deterministic byte-level BPE."""
from collections import Counter
import re

def chunks(text):
    return re.findall(r"\s+|\w+|[^\w\s]+",text)

def merge(seq,pair,new):
    out=[]
    i=0
    while i<len(seq):
        if i+1<len(seq) and (seq[i],seq[i+1])==pair:
            out.append(new)
            i+=2
        else:
            out.append(seq[i])
            i+=1
    return tuple(out)

class Tokenizer:
    def __init__(self,kind,alphabet=None,merges=None):
        self.kind=kind
        self.alphabet=alphabet or []
        self.merges=[tuple(p) for p in (merges or [])]
        self.lookup={c:i for i,c in enumerate(self.alphabet)}
        self.pieces=[bytes([i]) for i in range(256)]
        for a,b in self.merges:
            self.pieces.append(self.pieces[a]+self.pieces[b])

    @property
    def vocab_size(self):
        return len(self.alphabet) if self.kind=="char" else len(self.pieces)

    @classmethod
    def fit(cls,text,kind,vocab_size=384):
        if kind=="char":
            return cls(kind,sorted(set(text)))
        if kind!="bpe" or vocab_size<256:
            raise ValueError("Expected char or BPE vocab >=256")
        words=Counter(tuple(c.encode("utf-8")) for c in chunks(text))
        merges=[]
        for new in range(256,vocab_size):
            pairs=Counter()
            for seq,count in words.items():
                for pair in zip(seq,seq[1:]):
                    pairs[pair]+=count
            if not pairs:
                break
            pair=min(pairs,key=lambda p:(-pairs[p],p))
            if pairs[pair]<2:
                break
            merges.append(pair)
            updated=Counter()
            for seq,count in words.items():
                updated[merge(seq,pair,new)]+=count
            words=updated
        return cls(kind,merges=merges)

    def encode(self,text):
        if self.kind=="char":
            return [self.lookup[c] for c in text]
        out=[]
        memo={}
        for chunk in chunks(text):
            if chunk not in memo:
                seq=tuple(chunk.encode("utf-8"))
                for i,pair in enumerate(self.merges,256):
                    seq=merge(seq,pair,i)
                memo[chunk]=seq
            out.extend(memo[chunk])
        return out

    def token_bytes(self,t):
        return self.alphabet[t].encode("utf-8") if self.kind=="char" else self.pieces[t]

    def decode(self,ids):
        return b"".join(self.token_bytes(t) for t in ids).decode("utf-8",errors="replace")

    def state(self):
        return dict(kind=self.kind,alphabet=self.alphabet,merges=self.merges)
