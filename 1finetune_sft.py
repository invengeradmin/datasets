import json
import torch
from torch.utils.data import Dataset, DataLoader
from config import AxioConfig
from model import AxioTransformer
from tokenizers import Tokenizer

# ---------------------------
# Device
# ---------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using:", device)

# ---------------------------
# Tokenizer
# ---------------------------
tokenizer = Tokenizer.from_file("tokenizer/axio-tokenizer.json")

if tokenizer.get_vocab_size() is None:
    raise ValueError("Tokenizer did not load correctly.")

# Ensure PAD token exists
if tokenizer.token_to_id("[PAD]") is None:
    tokenizer.add_special_tokens(["[PAD]"])
PAD_ID = tokenizer.token_to_id("[PAD]")

# ---------------------------
# Dataset Loader (FIXED)
# Pads every sequence to block_size
# ---------------------------
class AxioSFT(Dataset):
    def __init__(self, path, tokenizer, block_size):
        self.items = []
        self.tokenizer = tokenizer
        self.block_size = block_size

        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue

                j = json.loads(line)
                prompt = j["instruction"].strip()
                output = j["output"].strip()

                text = f"Instruction: {prompt}\nResponse: {output}"
                ids = tokenizer.encode(text).ids

                # truncate
                ids = ids[:block_size]

                # pad
                pad_len = block_size - len(ids)
                if pad_len > 0:
                    ids = ids + [PAD_ID] * pad_len

                x = torch.tensor(ids[:-1], dtype=torch.long)
                y = torch.tensor(ids[1:], dtype=torch.long)

                # ignore pad in loss
                y[y == PAD_ID] = -100

                self.items.append((x, y))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


# ---------------------------
# Model Config
# ---------------------------
cfg = AxioConfig(
    vocab_size=tokenizer.get_vocab_size(),
    block_size=512,
    n_embd=512,
    n_head=8,
    n_layer=12,
)

# ---------------------------
# Load Base 130M Axio Model
# ---------------------------
model = AxioTransformer(cfg).to(device)

state = torch.load("models/axio-base.pth", map_location=device)
model.load_state_dict(state, strict=True)
print("Loaded base model.")

# ---------------------------
# Dataset + Loader
# ---------------------------
ds = AxioSFT(
    path="data/ds.jsonl",
    tokenizer=tokenizer,
    block_size=cfg.block_size,
)

dl = DataLoader(ds, batch_size=8, shuffle=True)

# ---------------------------
# Optimizer
# ---------------------------
# opt = torch.optim.AdamW(model.parameters(), lr=2e-4)
opt = torch.optim.AdamW(model.parameters(), lr=5e-4)
# ---------------------------
# Training Loop
# ---------------------------
for step, (x, y) in enumerate(dl):
    x = x.to(device)
    y = y.to(device)

    logits, loss = model(x, y)

    opt.zero_grad()
    loss.backward()
    opt.step()

    if step % 50 == 0:
        print(f"Step {step} Loss {loss.item():.4f}")

# ---------------------------
# Save
# ---------------------------
torch.save(model.state_dict(), "models/axio-sft.pth")
print("Saved models/axio-sft.pth")
