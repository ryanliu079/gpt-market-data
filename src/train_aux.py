"""Train GPTAux on an aux dataset built by aux_features.py (M4b).

A single-device copy of train.py's loop (same optimiser, cosine schedule,
gradient clipping, best-validation checkpoint) that also feeds the feature
columns named in `aux_features`. train.py is left untouched so M4 runs are
not affected. Takes the same config files:

    uv run python src/train_aux.py config/sp500_v256.py \
        --dataset=sp500_v256_aux --aux_features=mkt,mom --out_dir=out/m4b_x

aux_features='' trains the returns-only model through the same code path.
target='m21' (M5 stage 2) trains on the one-month target instead of the next
token: position t is scored against {split}_y_m21.bin[t], with -1 ignored.
"""

import math
import os
import pickle
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model_aux import GPTAux, GPTAuxConfig

# defaults; config file and --key=value override them
out_dir = 'out/m4b'
dataset = 'sp500_v256_aux'
aux_features = 'mkt,mom'
target = ''  # '' = next token; 'm21' = one-month target
eval_interval = 250
eval_iters = 100
log_interval = 250
always_save_checkpoint = False
wandb_log = False
gradient_accumulation_steps = 1
batch_size = 128
block_size = 256
n_layer = 4
n_head = 4
n_embd = 128
dropout = 0.1
bias = False
learning_rate = 1e-3
max_iters = 3000
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.99
grad_clip = 1.0
decay_lr = True
warmup_iters = 100
lr_decay_iters = 3000
min_lr = 1e-4
device = 'mps'
dtype = 'float32'
compile = False
seed = 1337
config_keys = [k for k, v in globals().items() if not k.startswith('_') and isinstance(v, (int, float, bool, str))]
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'configurator.py')).read())
config = {k: globals()[k] for k in config_keys}

os.makedirs(out_dir, exist_ok=True)
torch.manual_seed(seed)
data_dir = os.path.join('data', dataset)
with open(os.path.join(data_dir, 'meta.pkl'), 'rb') as f:
    meta = pickle.load(f)
names = [s for s in aux_features.split(',') if s]
cols = [meta['aux_features'].index(s) for s in names]
print(f"aux features: {names or 'none (returns only)'}")

data = {s: np.memmap(os.path.join(data_dir, f'{s}.bin'), dtype=np.uint16, mode='r') for s in ['train', 'val']}
aux = {s: np.load(os.path.join(data_dir, f'{s}_aux.npy'), mmap_mode='r') for s in ['train', 'val']}
ytarget = None
if target:
    ytarget = {s: np.memmap(os.path.join(data_dir, f'{s}_y_{target}.bin'), dtype=np.int16, mode='r')
               for s in ['train', 'val']}
    print(f"target: {target}")
starts = {s: np.load(os.path.join(data_dir, f'{s}_starts_b{block_size}.npy')) for s in ['train', 'val']}
gen = torch.Generator().manual_seed(seed)


def get_batch(split):
    ix = starts[split][torch.randint(len(starts[split]), (batch_size,), generator=gen).numpy()]
    x = torch.stack([torch.from_numpy(data[split][i:i + block_size].astype(np.int64)) for i in ix])
    if ytarget is None:
        y = torch.stack([torch.from_numpy(data[split][i + 1:i + 1 + block_size].astype(np.int64)) for i in ix])
    else:
        y = torch.stack([torch.from_numpy(ytarget[split][i:i + block_size].astype(np.int64)) for i in ix])
    a = None
    if cols:
        a = torch.stack([torch.from_numpy(np.asarray(aux[split][i:i + block_size][:, cols])) for i in ix]).to(device)
    return x.to(device), a, y.to(device)


model_args = dict(n_layer=n_layer, n_head=n_head, n_embd=n_embd, block_size=block_size, bias=bias,
                  vocab_size=meta['vocab_size'], dropout=dropout, n_aux=len(cols))
model = GPTAux(GPTAuxConfig(**model_args)).to(device)
optimizer = model.configure_optimizers(weight_decay, learning_rate, (beta1, beta2), 'cpu')


@torch.no_grad()
def estimate_loss():
    model.eval()
    out = {}
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, A, Y = get_batch(split)
            losses[k] = model(X, A, Y)[1].item()
        out[split] = losses.mean().item()
    model.train()
    return out


def get_lr(it):
    if it < warmup_iters:
        return learning_rate * (it + 1) / (warmup_iters + 1)
    if it > lr_decay_iters:
        return min_lr
    ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * ratio)) * (learning_rate - min_lr)


best_val_loss, t0 = 1e9, time.time()
for iter_num in range(max_iters + 1):
    lr = get_lr(iter_num) if decay_lr else learning_rate
    for g in optimizer.param_groups:
        g['lr'] = lr
    if iter_num % eval_interval == 0:
        losses = estimate_loss()
        print(f"step {iter_num}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}", flush=True)
        if iter_num > 0 and (losses['val'] < best_val_loss or always_save_checkpoint):
            best_val_loss = losses['val']
            torch.save({'model': model.state_dict(), 'model_args': model_args, 'iter_num': iter_num,
                        'best_val_loss': best_val_loss, 'config': config, 'aux_features': names,
                        'aux_cols': cols, 'dataset': dataset, 'target': target},
                       os.path.join(out_dir, 'ckpt.pt'))
    if iter_num == max_iters:
        break
    X, A, Y = get_batch('train')
    _, loss = model(X, A, Y)
    loss.backward()
    if grad_clip:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    if iter_num % log_interval == 0:
        print(f"iter {iter_num}: loss {loss.item():.4f}, {time.time() - t0:.0f}s", flush=True)
