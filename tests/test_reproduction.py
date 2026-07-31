from astramia.reproduction import CheckpointSplitConfig, prepare_checkpoint_split


class Tokenizer:
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [sum(part.encode("utf-8")) % 10000 for part in text.split()]}

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(f"t{item}" for item in ids)


def test_checkpoint_split_is_balanced_and_uses_guard() -> None:
    rows = []
    for step in range(70, 131):
        rows.append({"id": str(step), "text": f"a b c {step}", "step": step, "source": "code", "document_id": str(step)})
    config = CheckpointSplitConfig(
        checkpoint_step=100,
        guard_steps=5,
        region_steps=10,
        max_records_per_class=4,
        window_tokens=4,
        seed=1,
    )
    output = prepare_checkpoint_split(rows, Tokenizer(), config, sources={"code"})
    assert sum(row["label"] == 1 for row in output) == 4
    assert sum(row["label"] == 0 for row in output) == 4
    assert all(row["step"] < 95 or row["step"] >= 105 for row in output)
    assert all(len(row["text"].split()) == 4 for row in output)


def test_near_duplicates_are_removed_across_classes() -> None:
    rows = [
        {"id": "m1", "text": "unused", "token_ids": [1, 2, 3, 4, 5, 6], "step": 85, "source": "code", "document_id": "m1"},
        {"id": "m2", "text": "unused", "token_ids": [11, 12, 13, 14, 15, 16], "step": 86, "source": "code", "document_id": "m2"},
        {"id": "n1", "text": "unused", "token_ids": [1, 2, 3, 4, 5, 7], "step": 105, "source": "code", "document_id": "n1"},
        {"id": "n2", "text": "unused", "token_ids": [21, 22, 23, 24, 25, 26], "step": 106, "source": "code", "document_id": "n2"},
    ]
    config = CheckpointSplitConfig(
        checkpoint_step=100,
        guard_steps=5,
        region_steps=10,
        max_records_per_class=1,
        window_tokens=6,
        near_duplicate_jaccard=0.5,
        near_duplicate_ngram=2,
        seed=3,
    )
    output = prepare_checkpoint_split(rows, Tokenizer(), config, sources={"code"})
    assert {row["id"] for row in output} == {"m2", "n2"}
