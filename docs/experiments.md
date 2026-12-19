# Reproducible CPU experiments

Single seed (42); Linux / Python 3.12.16 / PyTorch 2.16.0+cpu, AMD EPYC 9V74, two PyTorch threads. Tiny Shakespeare, contiguous 90/10 text split, tokenizer fitted on training only. Both Transformers use 2 layers, width 64, 4 heads, 64-token context, 16 sequences per update, 2,000 updates (2,048,000 sampled training target tokens), dropout 0.1, AdamW, peak LR 0.001, 100-step warmup, cosine decay to 0.0001, clip norm 1.

## Bigram vs Transformer

|Tokenizer|Model|Parameters / table entries|Validation NLL (nats/token)|Perplexity|Bits/byte|
|---|---|---:|---:|---:|---:|
|char|Smoothed bigram|4,225|2.4819|11.964|3.5806|
|char|GPT|108,352|2.0627|7.867|2.9758|
|bpe|Smoothed bigram|147,456|3.0522|21.161|3.0451|
|bpe|GPT|128,768|2.7684|15.933|2.7619|

Character train/validation tokens: 1,003,854/111,540; BPE: 686,734/77,134. BPE reduces train token count by 31.6%. Both score 111,539 held-out bytes (first token omitted; each remaining target scored once); non-overlapping shifted blocks reset context. Training step time only: char 32.82 s, BPE 35.98 s; excludes tokenization, eval, checkpoint IO. Full wall-clock is longer.

Raw perplexity is only comparable within a tokenizer. BPE has a larger embedding table, different byte coverage per context and more observed bytes for equal token steps; this is not a parameter- or byte-matched ablation. No independent held-out test set or multi-seed confidence interval.

## Learning curves

|Optimizer steps|Char validation NLL|BPE validation NLL|Char bits/byte|BPE bits/byte|
|---:|---:|---:|---:|---:|
|500|2.3935|3.0675|3.4530|3.0603|
|1000|2.1992|2.8983|3.1728|2.8915|
|1500|2.1042|2.8051|3.0357|2.7985|
|2000|2.0627|2.7684|2.9758|2.7619|

## KV cache inference

Greedy batch 1, character checkpoint, 32 new tokens, 9 alternating-order repetitions after one warmup per mode, median elapsed time including prefill, seeded random token prompts, no context rollover. Output token IDs matched in all three workloads.

|Prompt tokens|Uncached tokens/s|Cached tokens/s|Speedup|Logical K/V bytes|
|---:|---:|---:|---:|---:|
|8|2077|2736|1.32x|39,936|
|24|2004|2728|1.36x|56,320|
|32|1600|2994|1.87x|64,512|

Logical cache storage is calculated from actual tensor configuration; not peak allocator memory. Throughput is environment-dependent and not a large-model or production inference claim. Cache is rebuilt on context rollover. Raw per-trial times are in cache.json.

## Verification

32 tests passed, 1 CUDA test skipped (CPU-only). Tests cover tokenization, causal invariance, logit equivalence across cache chunk lengths, greedy equivalence including rollover, exact resumed CPU weights/metrics, gradient accumulation, dataset/batch correctness, scheduler, smoothing and inference profiling. The sample in results/sample.txt remains imperfect Shakespeare-like text; no semantic quality claim.
