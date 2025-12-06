import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from model import AxioTransformer
from config import AxioConfig
import os
import random

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

CORPUS_PATH = "data/corpus.txt"
BATCH_SIZE = 8
SEQ_LEN = 256
LR = 3e-4
STEPS = 20000


# -------------------------------------------------------
# STREAMING DATASET (NO RAM LOADING)
# -------------------------------------------------------
class StreamingCorpus(Dataset):
    def __init__(self, path, seq_len):
        self.seq_len = seq_len
        self.file = open(path, "r", encoding="utf-8", errors="ignore")
        self.offsets = []

        # Precompute file offsets for each line (lightweight)
        pos = 0
        for line in self.file:
            self.offsets.append(pos)
            pos += len(line.encode("utf-8"))

        self.file_size = len(self.offsets)
        self.file.seek(0)

    def __len__(self):
        return self.file_size

    def __getitem__(self, idx):
        # Seek to exact line in file (no RAM usage)
        self.file.seek(self.offsets[idx])
        line = self.file.readline().strip()

        # Tokenize
        ids = tokenizer.encode(line)

        # Pad/truncate
        if len(ids) < self.seq_len + 1:
            ids = ids + [0] * (self.seq_len + 1 - len(ids))
        else:
            ids = ids[: self.seq_len + 1]

        x = torch.tensor(ids[:-1], dtype=torch.long)
        y = torch.tensor(ids[1:], dtype=torch.long)

        return x, y


# -------------------------------------------------------
# TRAINING
# -------------------------------------------------------

# Load tokenizer
from transformers import PreTrainedTokenizerFast
tokenizer = PreTrainedTokenizerFast(tokenizer_file="tokenizer/axio-tokenizer.json")

dataset = StreamingCorpus(CORPUS_PATH, SEQ_LEN)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

cfg = AxioConfig()
model = AxioTransformer(cfg).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

print("Training…")

step = 0
for batch in loader:
    x, y = [t.to(device) for t in batch]

    logits, loss = model(x, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step % 50 == 0:
        print(f"Step {step} Loss {loss.item():.4f}")

    if step % 1000 == 0 and step > 0:
        torch.save(model.state_dict(), "models/axio-base.pth")
        print("Saved checkpoint")

    step += 1
    if step >= STEPS:
        break

torch.save(model.state_dict(), "models/axio-base.pth")
print("DONE — saved models/axio-base.pth")
