# Miniature GPT — language model engineering lab

A from-scratch PyTorch decoder-only Transformer, upgraded from IIT Bombay
coursework. Includes a train-only character and byte-pair tokenizer, a
smoothed count bigram baseline, configurable pre-norm decoder blocks,
reproducible training/checkpoints, and tested KV-cache generation.

The original statistical bigram notebook and screenshots are retained;
the original notebook-derived GPT script is archived in
[legacy/gpt_colab.py.txt](legacy/gpt_colab.py.txt) (not executable Python).

## Windows PowerShell quick start

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
New-Item -ItemType Directory -Force data
Invoke-WebRequest -Uri "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt" -OutFile data/tinyshakespeare.txt
Get-FileHash data/tinyshakespeare.txt -Algorithm SHA256
.\.venv\Scripts\python.exe -m pytest -q
```

Dataset: Tiny Shakespeare, public-domain Shakespeare text distributed in
[karpathy/char-rnn](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare).
The experiment corpus SHA-256 is
`86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`.
Dataset and checkpoint binaries are not committed. Use a supplied UTF-8
text file for other experiments; char mode requires every validation and
prompt character in the train alphabet.

In the commands below, replace `python` with `.\.venv\Scripts\python.exe`
on Windows (or activate your virtual environment). No GPU is required.

```bash
python gpt.py train --data data/tinyshakespeare.txt --context 64 --width 64 --layers 2 --batch 16 --steps 2000 --warmup 100 --eval-interval 500 --output runs/char.pt --report results/char.json
python gpt.py train --data data/tinyshakespeare.txt --tokenizer bpe --context 64 --width 64 --layers 2 --batch 16 --steps 2000 --warmup 100 --eval-interval 500 --output runs/bpe.pt --report results/bpe.json
python gpt.py generate --checkpoint runs/char.pt --prompt "ROMEO:" --steps 100
python gpt.py benchmark --checkpoint runs/char.pt --prompts 8 24 32 --steps 32 --repeats 9 --report results/cache.json
```

Training uses 90% of raw text for train, 10% for validation, separate
tokenization, AdamW, warmup + cosine schedule, configurable accumulation,
gradient clipping, periodic full validation and atomic checkpoints.
For a stop/resume demo, append `--stop-after 750` to the char train command,
then run the same command with `--resume` instead. Keep the planned total
2000 steps fixed so the scheduler stays identical. A crash can lose steps
since the latest checkpoint. Only load checkpoints you trust; no external
model weights are required. GPU code is experimental and unverified here.

See [architecture and interview notes](docs/architecture.md) and
[experiment report](docs/experiments.md). Raw metrics and a generation
sample are in [results](results/). Settings, tokenizer state and corpus
hash are recorded with each result/checkpoint.
