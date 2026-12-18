"""Qwen3.5-9B packed SFT with HF Trainer + FSDP2. FROZEN: InfraRSI may not edit this file.

Reconstructed from the launch command, knobs and task facts the InfraRSI authors left in their test fixtures
(tests/cpu/project/test_optico_project.py, tests/cpu/search/data/). It is not their original script.
"""
import importlib
import time
from dataclasses import dataclass, field
from pathlib import Path

import train_patches  # noqa: F401  (code edits apply before the model is built)

import numpy as np
import torch
from transformers import (AutoConfig, AutoModelForCausalLM, HfArgumentParser, Trainer, TrainerCallback,
                          TrainingArguments, set_seed)


@dataclass
class JobArgs:
    model_path: str = field(default='')
    packed: str = field(default='')
    seq_len: int = field(default=4096)
    random_init: bool = field(default=False, metadata={'help': 'build from config.json only (smoke tests)'})
    require_fla: bool = field(default=True, metadata={'help': 'stop if flash-linear-attention kernels are missing'})


class Packed(torch.utils.data.Dataset):
    def __init__(self, root: str, seq_len: int):
        self.a = np.load(Path(root) / 'tokens.npy', mmap_mode='r')
        if self.a.shape[1] != seq_len:
            raise SystemExit(f'data has seq_len {self.a.shape[1]}, the job asks for {seq_len}')

    def __len__(self):
        return len(self.a)

    def __getitem__(self, i):
        ids = torch.from_numpy(self.a[i].astype(np.int64))
        return {'input_ids': ids, 'labels': ids.clone()}


def collate(rows):
    return {k: torch.stack([r[k] for r in rows]) for k in rows[0]}


class StepLog(TrainerCallback):
    """One plain line per update, read by InfraRSI."""

    def __init__(self, seq_len: int):
        self.seq_len, self.t, self.opt_steps = seq_len, None, 0

    def on_train_begin(self, args, state, control, optimizer=None, **kw):
        opt = getattr(optimizer, 'optimizer', optimizer)          # count real optimizer.step() calls, not Trainer's counter
        opt.register_step_post_hook(lambda *a: setattr(self, 'opt_steps', self.opt_steps + 1))

    def on_step_end(self, args, state, control, **kw):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        now = time.perf_counter()
        self.dt, self.t = (now - self.t if self.t else None), now

    def on_log(self, args, state, control, logs=None, **kw):
        if not state.is_world_process_zero or 'loss' not in (logs or {}):
            return
        tokens = args.per_device_train_batch_size * args.gradient_accumulation_steps * args.world_size * self.seq_len
        mem = torch.cuda.max_memory_reserved() / 2**30 if torch.cuda.is_available() else 0.0
        dt = f' | step_time {self.dt:.4f}s' if self.dt else ''
        print(f"step {state.global_step} | loss {logs['loss']:.6f} | grad_norm {float(logs.get('grad_norm', 0)):.6f} | "
              f"lr {logs['learning_rate']:.6e} | tokens {tokens} | optim_step {self.opt_steps}{dt} | mem {mem:.2f}GiB", flush=True)


def main():
    job, args = HfArgumentParser((JobArgs, TrainingArguments)).parse_args_into_dataclasses()
    set_seed(args.seed)
    if job.require_fla and importlib.util.find_spec('fla') is None:
        raise SystemExit('flash-linear-attention is missing: the linear-attention layers would use a slow Python loop')
    if job.random_init:
        model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(job.model_path), dtype=torch.float32)
    else:
        model = AutoModelForCausalLM.from_pretrained(job.model_path, dtype=torch.float32)
    model.config.use_cache = False
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if args.process_index == 0:
        print(f'model {type(model).__name__} trainable_params {n}', flush=True)
    tr = Trainer(model=model, args=args, train_dataset=Packed(job.packed, job.seq_len), data_collator=collate,
                 callbacks=[StepLog(job.seq_len)])
    dist = str(tr.accelerator.distributed_type).split('.')[-1]
    if args.process_index == 0:
        print(f'distributed_type {dist}', flush=True)
    if args.fsdp and torch.cuda.is_available() and dist != 'FSDP':
        raise SystemExit(f'--fsdp was asked for but the run would use {dist}')
    tr.train()
    if args.process_index == 0:
        print('training done', flush=True)


if __name__ == '__main__':
    main()
