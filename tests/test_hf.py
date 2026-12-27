"""Trains real adapters on a tiny random model. Skipped when PEFT is not installed."""

import random

import pytest

pytest.importorskip("peft")
torch = pytest.importorskip("torch")

from transformers import LlamaConfig, LlamaForCausalLM  # noqa: E402

from loraferry import migrate  # noqa: E402
from loraferry.hf import PeftBackend, Task  # noqa: E402

WORDS = "red blue cat dog sun moon yes no".split()


class Words:
    """A tokenizer with one token per word, so that nothing is downloaded."""

    def __call__(self, text, **_):
        return {"input_ids": [WORDS.index(w) + 1 for w in text.split()]}


def make_model(seed):
    torch.manual_seed(seed)
    return LlamaForCausalLM(
        LlamaConfig(
            vocab_size=16,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            max_position_embeddings=32,
        )
    )


def make_task(first):
    rng, rows = random.Random(0), []
    for _ in range(700):
        words = [rng.choice(WORDS[:6]) for _ in range(4)]
        rows.append((" ".join(words), int(words[-1] in first)))
    return Task(["no", "yes"], rows[:300], rows[300:])


@pytest.fixture(scope="module")
def backend():
    old, other = make_model(0), make_model(1)
    near = make_model(0)
    with torch.no_grad():
        for p in near.parameters():
            p.add_(torch.randn_like(p) * 1e-4)
    tasks = {"pets": make_task({"cat", "dog"}), "sky": make_task({"sun", "moon"})}
    return PeftBackend(
        {"old": old, "near": near, "other": other}, Words(), tasks, targets=("q_proj", "v_proj"), lr=1e-2
    )


def test_adapters_learn_and_evaluate_is_repeatable(backend):
    adapter = backend.train("pets", "old", None, 120)
    right = backend.evaluate("pets", "old", adapter)
    assert sum(right) / len(right) > 0.95
    backend.train("sky", "old", None, 5)  # another tenant must not change this one
    assert backend.evaluate("pets", "old", adapter) == right


def test_small_base_change_is_a_copy_and_a_different_base_is_not(backend):
    fleet = {t: backend.train(t, "old", None, 120) for t in ("pets", "sky")}
    assert {o.how for o in migrate(backend, fleet, "old", "near")} == {"copy"}
    assert "copy" not in {o.how for o in migrate(backend, fleet, "old", "other")}


def test_labels_must_be_single_tokens(backend):
    backend.tasks["bad"] = Task(["yes no", "no"], [("red", 0)], [("red", 0)])
    with pytest.raises(ValueError, match="single token"):
        backend.train("bad", "old", None, 1)
