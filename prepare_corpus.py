import json
from datasets import load_dataset

OUT = "data/corpus.txt"
BATCH = 5000

def normalize(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.replace("\r", " ").replace("\n", " ")
    return text.strip()

print("Loading dataset…")

# Disable multiprocessing to avoid PyGILState errors
dataset = load_dataset(
    "roneneldan/TinyStories",
    split="train",
    num_proc=1
)

print("Writing corpus…")
count = 0
with open(OUT, "w", encoding="utf-8") as f:
    for item in dataset:
        txt = normalize(item.get("text", ""))
        if len(txt) < 5:
            continue
        f.write(txt + "\n")
        count += 1

print(f"Done. Total lines written: {count}")
