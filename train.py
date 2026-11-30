import torch
import torch.nn as nn
from torch.nn import functional as F
from config import *

torch.manual_seed(seed)

with open('./data/input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# here are all the unique characters that occur in this text
# vocabulary will be:  !$&',-.3:;?@ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz
chars = sorted(list(set(text)))
vocab_size = len(chars) # 65 unique characters
# print(''.join(chars))
# print(vocab_size)

# create a mapping between characters and integers
stoi = { ch:i for i, ch in enumerate(chars) } # string to integer
itos = { i:ch for i, ch in enumerate(chars) } # integer to string
# encode a string into a list of integers
encode = lambda s: [stoi[c] for c in s]
# decode a list of integers into a string
decode = lambda l: ''.join([itos[i] for i in l])

# # let's now encode the entire text dataset and store it into a torch.Tensor
# data = torch.tensor(encode(text), dtype=torch.long)
# print(data.shape, data.dtype)
# print(data[:1000]) # the 1000 characters we looked at earlier will to the GPT look like this

# create a train and test split
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9*len(data))
train_data = data[:n] # 90% as the training data
test_data = data[n:] # 10% as the validation data

def get_batch(split):
    # generate a small batch of data of idx x and targets y
    data = train_data if split == 'train' else test_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix]) # idx to the model
    y = torch.stack([data[i+1:i+block_size+1] for i in ix]) # targets to the model
    x, y = x.to(device), y.to(device)
    return x, y

@torch.no_grad()
def estimate_loss():
    out = {}
    # set the model to evaluation mode
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    # set the model back to training mode
    model.train()
    return out

class Head(nn.Module):
    # Q/K/V projection for self-attention
    def __init__(self, head_size):
        super().__init__()
        # key - the label of the current token, what kind of information it contains
        self.key = nn.Linear(n_embd, head_size, bias=False)
        # query - the search from the current token, what kind of information it interests in
        self.query = nn.Linear(n_embd, head_size, bias=False)
        # value - the information this token passes on when it is attended to
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        # dropout/disable some parts to prevent overfitting
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x) # (B,T,head_size)
        q = self.query(x) # (B,T,head_size)

        wei = q @ k.transpose(-2,-1) # (B, T, hs) @ (B, hs, T) -> (B, T, T) - attention scores
        wei = wei * k.shape[-1]**-0.5 # (B, T, T) - scale the attention scores - normalisation
        # mask the attention scores to prevent the model from attending to future tokens
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf')) # (B, T, T)
        # apply softmax to the attention scores to get the attention weights
        wei = F.softmax(wei, dim=-1) # (B, T, T)
        # apply dropout to the attention scores
        wei = self.dropout(wei)

        # perform the weighted aggregation of the values
        v = self.value(x) # (B,T,hs)
        out = wei @ v # (B, T, T) @ (B, T, hs) -> (B, T, hs)
        return out

# Multi-head attention mechanism
# using multiple heads to attend to the different parts of the input parallelly
class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(head_size * num_heads, n_embd)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1) # (B, T, n_embd)
        out = self.proj(out) # (B, T, n_embd)
        return out

# think/learn something by itself
class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            # scale the input vector to 4 times the size
            nn.Linear(n_embd, 4 * n_embd),
            # apply the non-linearity to the vector
            nn.ReLU(),
            # downscale the vector 4 times
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        # pass the input through the feed-forward network
        return self.net(x)

class Block(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        # residual connection - add the input to the output
        x = x + self.sa(self.ln1(x)) # (B, T, n_embd)
        x = x + self.ffwd(self.ln2(x)) # (B, T, n_embd)
        return x

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        # word -> character -> stoi -> vocabulary -> id -> embedding table -> C dimension vector
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd) # vocabulary table with embedding dimension C
        # position table contains the C dimension vectors for each position in the context length T
        self.position_embedding_table = nn.Embedding(block_size, n_embd) # position table with embedding dimension C
        # transformer blocks - main content of the model
        # each block has a self-attention layer and a feed-forward layer
        self.blocks = nn.Sequential(*[Block(n_embd, n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd) # final layer norm
        # the linear transformation before the final output
        self.lm_head = nn.Linear(n_embd, vocab_size) # output layer (W_out in the paper)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            # initialize the linear layers with a normal distribution
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                # if it has a bias, initialize it to 0
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            # initialize the embedding layers with a normal distribution
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def forward(self, idx, targets=None):
        B, T = idx.shape
        # idx and targets are both (B,T) tensors of integers
        # review [get_batch] function for more details on the idx and targets
        tok_emb = self.token_embedding_table(idx) # (B,T,C)
        pos_emb = self.position_embedding_table(torch.arange(T, device=device)) # (T,C)

        x = tok_emb + pos_emb # (B,T,C)
        x = self.blocks(x) # (B,T,C)
        x = self.ln_f(x) # (B,T,C)
        # each position have 65 score, the higher the score, the more likely the character is to be the next character
        logits = self.lm_head(x) # (B,T,vocab_size)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        # idx is (B, T) array of indices in the current context
        for _ in range(max_new_tokens):
            # crop idx to the last block_size tokens
            idx_cond = idx[:, -block_size:]
            # get the predictions
            logits, loss = self(idx_cond)
            # focus only on the last step
            logits = logits[:, -1, :] # becomes (B, C)
            # apply softmax to get probabilities
            probs = F.softmax(logits, dim=-1) # (B, C)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1) # (B, 1)
            # append sampled index to the running sequence
            idx = torch.cat((idx, idx_next), dim=1) # (B, T+1)
        return idx

model = Model()
m = model.to(device)
# print the number of parameters in the model
print(sum(p.numel() for p in m.parameters())/1e6, 'M parameters')

# create a PyTorch optimizer with weight decay applied to all parameters
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

for iter in range(max_iters):

    # every once in a while evaluate the loss on train and val sets
    if iter % eval_interval == 0 or iter == max_iters - 1:
        losses = estimate_loss()
        print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

    # sample a batch of data
    xb, yb = get_batch('train')

    # evaluate the loss
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

# generate from the model
model.eval()
context = torch.zeros((1, 1), dtype=torch.long, device=device)
print(decode(m.generate(context, max_new_tokens=500)[0].tolist()))
#open('more.txt', 'w').write(decode(m.generate(context, max_new_tokens=10000)[0].tolist()))