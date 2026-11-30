import torch
from config import *

torch.manual_seed(seed)

with open('./data/input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# here are all the unique characters that occur in this text
# vocabulary will be:  !$&',-.3:;?@ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz
chars = sorted(list(set(text)))
vocab_size = len(chars) # 65 unique characters
print(''.join(chars))
print(vocab_size)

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
    return x, y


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
        x = self.blocks(pos_embd) # (B,T,C)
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

# create a PyTorch optimizer
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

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
context = torch.zeros((1, 1), dtype=torch.long, device=device)
print(decode(m.generate(context, max_new_tokens=500)[0].tolist()))
#open('more.txt', 'w').write(decode(m.generate(context, max_new_tokens=10000)[0].tolist()))