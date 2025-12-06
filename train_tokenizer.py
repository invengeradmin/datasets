from tokenizers import Tokenizer, models, trainers, pre_tokenizers
from pathlib import Path

CORPUS = Path("data/corpus.txt")
OUT = Path("tokenizer/axio-tokenizer.json")

VOCAB_SIZE = 50_000

def main():
    assert CORPUS.exists(), "Run prepare_corpus.py first to create data/corpus.txt"

    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()

    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=2,
        special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]"]
    )

    with CORPUS.open("r", encoding="utf-8") as f:
        tokenizer.train_from_iterator(f, trainer=trainer)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(OUT))
    print(f"Saved tokenizer to {OUT}")

if __name__ == "__main__":
    main()
