"""Pack a public chat dataset into tokens.npy [rows, seq_len]. --synthetic needs no download (smoke tests only)."""
import argparse
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True)
ap.add_argument('--rows', type=int, default=8192)
ap.add_argument('--seq_len', type=int, default=4096)
ap.add_argument('--tokenizer')
ap.add_argument('--dataset', default='HuggingFaceH4/ultrachat_200k')
ap.add_argument('--split', default='train_sft')
ap.add_argument('--synthetic', type=int, metavar='VOCAB')
a = ap.parse_args()
need = a.rows * a.seq_len
if a.synthetic:
    buf = np.random.default_rng(0).zipf(1.3, need) % a.synthetic
else:
    from datasets import load_dataset
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    buf = []
    for row in load_dataset(a.dataset, split=a.split, streaming=True):
        buf.extend(tok.encode(tok.apply_chat_template(row['messages'], tokenize=False), add_special_tokens=False))
        if len(buf) >= need:
            break
    if len(buf) < need:
        raise SystemExit(f'only {len(buf)} tokens, need {need}')
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
np.save(out / 'tokens.npy', np.asarray(buf[:need], dtype=np.int32).reshape(a.rows, a.seq_len))
print('wrote', out / 'tokens.npy', (a.rows, a.seq_len))
