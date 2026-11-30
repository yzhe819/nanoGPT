import torch

# training parameters
max_iters = 5000
eval_interval = 250
learning_rate = 6e-4
weight_decay = 1e-1
eval_iters = 50
seed = 1337

# model parameters
batch_size = 32 # batch size - B in B.T.C
block_size = 64 # context length - T in B.T.C
n_embd = 196 # embedding dimension - C in B.T.C
n_head = 6
n_layer = 6 # number of transformer blocks
dropout = 0.1

# environment parameters
if torch.cuda.is_available():
    device = 'cuda'
elif torch.backends.mps.is_available():
    device = 'mps'
else:
    device = 'cpu'
print('using device:', device)