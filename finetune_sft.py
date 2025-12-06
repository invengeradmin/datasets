import json
import torch
from torch.utils.data import Dataset, DataLoader
from config import AxioConfig
from model import AxioTransformer
from tokenizers import Tokenizer

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using:", device)

tokenizer = Tokenizer.from_file("tokenizer/axio-tokenizer.json")
EOS_ID = tokenizer.token_to_id("<EOS>") or 1


class AxioSFT(Dataset):
    def __init__(self, path, block_size=512):
        self.block_size = block_size
        self.data = []

        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue

                j = json.loads(line)
                text = f"Instruction: {j['instruction']}\nResponse: {j['output']} <EOS>"
                ids = tokenizer.encode(text).ids

                # truncate
                ids = ids[:block_size]

                # pad to block_size
                if len(ids) < block_size:
                    ids = ids + [0] * (block_size - len(ids))

                self.data.append(ids)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        ids = self.data[idx]
        x = torch.tensor(ids[:-1], dtype=torch.long)
        y = torch.tensor(ids[1:], dtype=torch.long)
        return x, y


# CONFIG MATCHES BASE MODEL
cfg = AxioConfig(
    vocab_size=tokenizer.get_vocab_size(),
    block_size=512,
    n_embd=512,
    n_head=8,
    n_layer=12,
    dropout=0.1
)

model = AxioTransformer(cfg).to(device)
state = torch.load("models/axio-base.pth", map_location=device)
model.load_state_dict(state, strict=True)
print("Loaded base model.")

# DATASET
ds = AxioSFT("data/ds.jsonl")
dl = DataLoader(ds, batch_size=4, shuffle=True, drop_last=True)

# OPTIMIZER
opt = torch.optim.AdamW(model.parameters(), lr=5e-6, weight_decay=0.01)
gradient_clip = 1.0

max_steps = 2000
warmup_steps = 100

step = 0
model.train()

for x, y in dl:
    if step >= max_steps:
        break

    x, y = x.to(device), y.to(device)

    logits, loss = model(x, y)
    loss.backward()

    torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
    opt.step()
    opt.zero_grad()

    # warmup schedule
    if step < warmup_steps:
        lr_scale = float(step + 1) / warmup_steps
        for pg in opt.param_groups:
            pg["lr"] = lr_scale * 5e-6

    if step % 50 == 0:
        print(f"Step {step} Loss {loss.item():.4f}")

    step += 1

torch.save(model.state_dict(), "models/axio-sft.pth")
print("Saved models/axio-sft.pth")
