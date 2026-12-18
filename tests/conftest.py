"""Small, offline Hugging Face tokenizer for end-to-end checkpoint tests."""

import json

import pytest


def _write_tokenizer(path, ordinary):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    ordinary = [*ordinary, *(f"word{i}" for i in range(24))]
    special = ["[UNK]", "[BOS]", "[EOS]", "[MASK]", "[PAD]"]
    vocab = {token: i for i, token in enumerate([*special, *ordinary])}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token=special[0],
        bos_token=special[1],
        eos_token=special[2],
        mask_token=special[3],
        pad_token=special[4],
    )
    tokenizer.save_pretrained(path)
    (path / "token_bytes.json").write_text(
        json.dumps(
            {
                "format": "nanodllm.token_bytes.v1",
                "dtype": "int32",
                "vocab_size": len(vocab),
                "values": [0] * len(special) + [len(s) for s in ordinary],
                "special_token_ids": tokenizer.all_special_ids,
            }
        )
    )


@pytest.fixture
def write_tokenizer():
    return _write_tokenizer
