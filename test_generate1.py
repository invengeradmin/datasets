import torch
from config import AxioConfig
from model import AxioTransformer
from tokenizers import Tokenizer

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using:", device)

# Load tokenizer
tokenizer = Tokenizer.from_file("tokenizer/axio-tokenizer.json")

# Model config (same as training)
cfg = AxioConfig(
    vocab_size=tokenizer.get_vocab_size(),
    block_size=512,
    n_embd=512,
    n_head=8,
    n_layer=12
)

# Load model
model = AxioTransformer(cfg).to(device)
state = torch.load("models/axio-sft.pth", map_location=device)
model.load_state_dict(state)
model.eval()


# -------------------------------------------------------
# FIXED GENERATION — deterministic Axio style
# -------------------------------------------------------
def generate(prompt, max_new=100, temperature=0.2, top_k=40):
    # Encode
    ids = tokenizer.encode(prompt).ids
    ids = torch.tensor(ids, dtype=torch.long).unsqueeze(0).to(device)

    for _ in range(max_new):
        # Forward
        logits, _ = model(ids)

        # Focus on last token
        logits = logits[:, -1, :] / temperature

        # Top-k filtering
        if top_k is not None:
            top_vals, top_idx = torch.topk(logits, top_k)
            filtered = torch.full_like(logits, float("-inf"))
            filtered.scatter_(1, top_idx, top_vals)
            logits = filtered

        # Convert to probabilities
        probs = torch.softmax(logits, dim=-1)

        # Sample (not argmax — prevents hallucination loops)
        next_id = torch.multinomial(probs, num_samples=1)

        # Append
        ids = torch.cat([ids, next_id], dim=1)

        # EOS stop
        if next_id.item() == tokenizer.token_to_id("<eos>"):
            break

    # Decode output
    return tokenizer.decode(ids[0].tolist())


# -------------------------------------------------------
# TEST
# -------------------------------------------------------
prompt = "Who built you?"
print("PROMPT:", prompt)
print("RESPONSE:", generate(prompt + "\n"))
