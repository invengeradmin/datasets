from dataclasses import dataclass

@dataclass


# config.py
class AxioConfig:
    def __init__(
        self,
        vocab_size=50000,
        block_size=512,
        n_embd=512,
        n_head=8,
        n_layer=12,
        dropout=0.1
    ):
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.n_embd = n_embd
        self.n_head = n_head
        self.n_layer = n_layer
        self.dropout = dropout
