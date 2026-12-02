# M4 headline run: the brief's starting model on S&P 500 (past and present) tokens.
# The checkpoint kept is the one with the best validation loss.

out_dir = 'out/sp500_v256'
dataset = 'sp500_v256'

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

learning_rate = 1e-3
max_iters = 3000
lr_decay_iters = 3000
min_lr = 1e-4
beta2 = 0.99
warmup_iters = 100

device = 'mps'
dtype = 'float32'
compile = False
