# M3 pipeline check: the brief's starting model on the 12-ETF token set.
# Only ~36k training tokens, so this overfits within a few hundred steps;
# the checkpoint kept is the one with the best validation loss.

out_dir = 'out/etf_v256'
dataset = 'etf_v256'

eval_interval = 25
eval_iters = 40
log_interval = 25
always_save_checkpoint = False
wandb_log = False

gradient_accumulation_steps = 1
batch_size = 64
block_size = 256

n_layer = 4
n_head = 4
n_embd = 128
dropout = 0.1

learning_rate = 1e-3
max_iters = 600
lr_decay_iters = 600
min_lr = 1e-4
beta2 = 0.99
warmup_iters = 50

device = 'mps'
dtype = 'float32'
compile = False
