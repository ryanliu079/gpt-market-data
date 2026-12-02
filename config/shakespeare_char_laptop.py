# M0 smoke test: character-level Shakespeare on a laptop (Apple Silicon / MPS).
# Model size matches the project brief's starting config (~0.8M parameters).

out_dir = 'out/shakespeare_char'
dataset = 'shakespeare_char'

eval_interval = 250
eval_iters = 50
log_interval = 50
always_save_checkpoint = False  # only save when val loss improves
wandb_log = False

gradient_accumulation_steps = 1
batch_size = 64
block_size = 256

n_layer = 4
n_head = 4
n_embd = 128
dropout = 0.1

learning_rate = 1e-3
max_iters = 2000
lr_decay_iters = 2000
min_lr = 1e-4
beta2 = 0.99
warmup_iters = 100

device = 'mps'
dtype = 'float32'
compile = False
