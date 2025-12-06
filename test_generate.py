import torch
from config import AxioConfig
from model import AxioTransformer
from tokenizers import Tokenizer

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using:", device)

tokenizer = Tokenizer.from_file("tokenizer/axio-tokenizer.json")

cfg = AxioConfig(
    vocab_size=tokenizer.get_vocab_size(),
    block_size=512,
    n_embd=512,
    n_head=8,
    n_layer=12
)

model = AxioTransformer(cfg).to(device)
state = torch.load("models/axio-sft.pth", map_location=device)
model.load_state_dict(state)

model.eval()


def generate(prompt, max_new=100):
    ids = tokenizer.encode(prompt).ids
    ids = torch.tensor(ids, dtype=torch.long).unsqueeze(0).to(device)

    for _ in range(max_new):
        logits, _ = model(ids)
        next_id = torch.argmax(logits[:, -1, :], dim=-1)
        ids = torch.cat([ids, next_id.unsqueeze(0)], dim=1)

    return tokenizer.decode(ids[0].tolist())


print("PROMPT:", "What is your name?")
print("RESPONSE:", generate("What is your name?\n"))

# print("PROMPT:", "State your identity clearly")
# print("RESPONSE:", generate("State your identity clearly\n"))