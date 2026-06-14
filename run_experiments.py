"""
Eksperimen Tiny GPT dengan 3 Mode Tokenisasi:
1. BPE (Byte Pair Encoding) - vocab_size=80
2. Unigram - vocab_size=80
3. Character-level (built-in, tanpa sentencepiece)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import sentencepiece as spm
import json, time, os, sys

from transformer_blocks import Block

# ===========================
# Hyperparameters (shared)
# ===========================
BLOCK_SIZE   = 8
EMBEDDING_DIM= 64
N_HEADS      = 4
N_LAYERS     = 3
LR           = 1e-3
EPOCHS       = 2000
BATCH_SIZE   = 16
VOCAB_SIZE_SP= 80   # for sentencepiece modes
SEED         = 42

torch.manual_seed(SEED)

with open("corpus.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()

print(f"Corpus length: {len(raw_text)} chars | {len(raw_text.split())} words\n")

# ===========================
# Model Definition
# ===========================
class TinyGPT(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding    = nn.Embedding(vocab_size, EMBEDDING_DIM)
        self.position_embedding = nn.Embedding(BLOCK_SIZE, EMBEDDING_DIM)
        self.blocks = nn.Sequential(*[Block(EMBEDDING_DIM, BLOCK_SIZE, N_HEADS) for _ in range(N_LAYERS)])
        self.ln_f   = nn.LayerNorm(EMBEDDING_DIM)
        self.head   = nn.Linear(EMBEDDING_DIM, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding(idx)
        pos_emb = self.position_embedding(torch.arange(T, device=idx.device))
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.head(x)
        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B*T, C), targets.view(B*T))
        return logits, loss

    def generate(self, idx, max_new_tokens=80):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -BLOCK_SIZE:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            probs  = F.softmax(logits, dim=-1)
            next_idx = torch.multinomial(probs, 1)
            idx = torch.cat((idx, next_idx), dim=1)
        return idx

# ===========================
# Training loop
# ===========================
def get_batch(data):
    ix = torch.randint(len(data) - BLOCK_SIZE, (BATCH_SIZE,))
    x  = torch.stack([data[i:i+BLOCK_SIZE]   for i in ix])
    y  = torch.stack([data[i+1:i+BLOCK_SIZE+1] for i in ix])
    return x, y

def train(model, data, label=""):
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    losses = []
    t0 = time.time()
    for step in range(EPOCHS):
        xb, yb = get_batch(data)
        logits, loss = model(xb, yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        if step % 500 == 0 or step == EPOCHS-1:
            print(f"  [{label}] Step {step:4d} | loss={loss.item():.4f}")
    elapsed = time.time() - t0
    return losses, elapsed

results = {}

# ===========================
# MODE 1: BPE (vocab_size=80)
# ===========================
print("="*60)
print("MODE 1: BPE Tokenization (vocab_size=80)")
print("="*60)

spm.SentencePieceTrainer.Train(
    input="corpus.txt",
    model_prefix="tok_bpe",
    vocab_size=VOCAB_SIZE_SP,
    model_type="bpe",
    pad_id=3
)
sp_bpe = spm.SentencePieceProcessor()
sp_bpe.load("tok_bpe.model")

ids_bpe  = sp_bpe.encode(raw_text, out_type=int)
data_bpe = torch.tensor(ids_bpe, dtype=torch.long)
vocab_bpe = sp_bpe.get_piece_size()
print(f"  Vocab size: {vocab_bpe} | Tokens: {len(data_bpe)}")

model_bpe = TinyGPT(vocab_bpe)
losses_bpe, elapsed_bpe = train(model_bpe, data_bpe, "BPE")

ctx_bpe = torch.tensor([sp_bpe.encode("machine learning")], dtype=torch.long)
out_bpe = model_bpe.generate(ctx_bpe, max_new_tokens=80)
gen_bpe = sp_bpe.decode(out_bpe[0].tolist())

print(f"\n  [BPE] Generated text:\n  {gen_bpe[:300]}\n")
results["BPE"] = {
    "vocab_size": vocab_bpe,
    "n_tokens": len(data_bpe),
    "final_loss": losses_bpe[-1],
    "loss_step0": losses_bpe[0],
    "loss_step500": losses_bpe[499],
    "loss_step1000": losses_bpe[999],
    "loss_step1500": losses_bpe[1499],
    "loss_final": losses_bpe[-1],
    "elapsed_sec": round(elapsed_bpe, 2),
    "generated": gen_bpe[:300]
}

# ===========================
# MODE 2: Unigram (vocab_size=80)
# ===========================
print("="*60)
print("MODE 2: Unigram Tokenization (vocab_size=80)")
print("="*60)

spm.SentencePieceTrainer.Train(
    input="corpus.txt",
    model_prefix="tok_unigram",
    vocab_size=VOCAB_SIZE_SP,
    model_type="unigram",
    pad_id=3
)
sp_uni = spm.SentencePieceProcessor()
sp_uni.load("tok_unigram.model")

ids_uni  = sp_uni.encode(raw_text, out_type=int)
data_uni = torch.tensor(ids_uni, dtype=torch.long)
vocab_uni = sp_uni.get_piece_size()
print(f"  Vocab size: {vocab_uni} | Tokens: {len(data_uni)}")

model_uni = TinyGPT(vocab_uni)
losses_uni, elapsed_uni = train(model_uni, data_uni, "Unigram")

ctx_uni = torch.tensor([sp_uni.encode("machine learning")], dtype=torch.long)
out_uni = model_uni.generate(ctx_uni, max_new_tokens=80)
gen_uni = sp_uni.decode(out_uni[0].tolist())

print(f"\n  [Unigram] Generated text:\n  {gen_uni[:300]}\n")
results["Unigram"] = {
    "vocab_size": vocab_uni,
    "n_tokens": len(data_uni),
    "final_loss": losses_uni[-1],
    "loss_step0": losses_uni[0],
    "loss_step500": losses_uni[499],
    "loss_step1000": losses_uni[999],
    "loss_step1500": losses_uni[1499],
    "loss_final": losses_uni[-1],
    "elapsed_sec": round(elapsed_uni, 2),
    "generated": gen_uni[:300]
}

# ===========================
# MODE 3: Character-level
# ===========================
print("="*60)
print("MODE 3: Character-level Tokenization")
print("="*60)

chars     = sorted(list(set(raw_text)))
vocab_chr = len(chars)
stoi      = {c: i for i, c in enumerate(chars)}
itos      = {i: c for i, c in enumerate(chars)}
encode_chr = lambda s: [stoi[c] for c in s if c in stoi]
decode_chr = lambda l: ''.join([itos[i] for i in l])

ids_chr  = encode_chr(raw_text)
data_chr = torch.tensor(ids_chr, dtype=torch.long)
print(f"  Vocab size: {vocab_chr} | Tokens: {len(data_chr)}")

model_chr = TinyGPT(vocab_chr)
losses_chr, elapsed_chr = train(model_chr, data_chr, "Char")

prompt_chr = encode_chr("machine learning")
ctx_chr = torch.tensor([prompt_chr], dtype=torch.long)
out_chr = model_chr.generate(ctx_chr, max_new_tokens=200)
gen_chr = decode_chr(out_chr[0].tolist())

print(f"\n  [Char] Generated text:\n  {gen_chr[:300]}\n")
results["CharLevel"] = {
    "vocab_size": vocab_chr,
    "n_tokens": len(data_chr),
    "final_loss": losses_chr[-1],
    "loss_step0": losses_chr[0],
    "loss_step500": losses_chr[499],
    "loss_step1000": losses_chr[999],
    "loss_step1500": losses_chr[1499],
    "loss_final": losses_chr[-1],
    "elapsed_sec": round(elapsed_chr, 2),
    "generated": gen_chr[:300]
}

# ===========================
# Save results
# ===========================
with open("experiment_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print("\n" + "="*60)
print("SUMMARY")
print("="*60)
print(f"{'Mode':<12} {'Vocab':>6} {'Tokens':>8} {'Loss@0':>8} {'Loss@500':>9} {'Loss@1000':>10} {'Loss@Final':>11} {'Time(s)':>8}")
print("-"*80)
for mode, r in results.items():
    print(f"{mode:<12} {r['vocab_size']:>6} {r['n_tokens']:>8} {r['loss_step0']:>8.4f} {r['loss_step500']:>9.4f} {r['loss_step1000']:>10.4f} {r['loss_final']:>11.4f} {r['elapsed_sec']:>8.1f}")

print("\nDone! Results saved to experiment_results.json")
