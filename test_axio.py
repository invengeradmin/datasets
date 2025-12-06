import torch
from transformers import PreTrainedTokenizerFast
from model import AxioTransformer
from config import AxioConfig

device = "cuda"

tokenizer = PreTrainedTokenizerFast(
    tokenizer_file="tokenizer/axio-tokenizer.json"
)

cfg = AxioConfig()
cfg.vocab_size = len(tokenizer)

model = AxioTransformer(cfg).to(device)
state = torch.load("models/axio-sft.pth", map_location=device)
model.load_state_dict(state, strict=False)
model.eval()

def generate(prompt, max_new=80):
    ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(device)
    for _ in range(max_new):
        logits, _ = model(ids)
        next_id = torch.argmax(logits[:, -1, :], dim=-1)
        ids = torch.cat([ids, next_id.unsqueeze(0)], dim=1)
        if next_id.item() == tokenizer.eos_token_id:
            break
    print(tokenizer.decode(ids[0]))

generate("Instruction: Who are you?\nResponse:")
