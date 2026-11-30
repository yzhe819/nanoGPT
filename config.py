import torch

# training parameters
max_iters = 5000
eval_interval = 500
learning_rate = 3e-4
eval_iters = 200
seed = 1337

# model parameters
batch_size = 4 # batch size - B in B.T.C
block_size = 8 # context length - T in B.T.C
n_embd = 384 # embedding dimension - C in B.T.C
n_head = 6
n_layer = 6 # number of transformer blocks
dropout = 0.2

# environment parameters
device = 'cuda' if torch.cuda.is_available() else 'cpu'