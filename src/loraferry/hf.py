"""Real LoRA adapters with PEFT, for tenants whose task is to answer with one label token."""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass(frozen=True)
class Task:
    labels: Sequence[str]  # each one is a single token
    train: Sequence[tuple[str, int]]  # text and label number
    test: Sequence[tuple[str, int]]


class PeftBackend:
    """``bases`` maps a name to a loaded model or a model folder. Adapters are state dicts."""

    def __init__(
        self,
        bases: dict,
        tokenizer,
        tasks: dict[str, Task],
        targets=("query_key_value",),
        rank: int = 8,
        lr: float = 3e-3,
        batch: int = 16,
        seed: int = 0,
    ):
        self.tasks, self.lr, self.batch, self.seed = tasks, lr, batch, seed
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer) if isinstance(tokenizer, str) else tokenizer
        self.models, self.blank = {}, {}
        for name, base in bases.items():
            model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32) if isinstance(base, str) else base
            torch.manual_seed(seed)
            config = LoraConfig(r=rank, lora_alpha=2 * rank, target_modules=list(targets), task_type="CAUSAL_LM")
            self.models[name] = get_peft_model(model, config)
            self.blank[name] = self._state(name)
        self.cache: dict = {}

    def _state(self, base: str) -> dict:
        return {k: v.clone() for k, v in get_peft_model_state_dict(self.models[base]).items()}

    def _encode(self, tenant: str, part: str):
        key = tenant, part
        if key not in self.cache:
            task = self.tasks[tenant]
            rows = [(self.tokenizer(text)["input_ids"], y) for text, y in getattr(task, part)]
            width = max(len(ids) for ids, _ in rows)
            ids = torch.zeros(len(rows), width, dtype=torch.long)
            last = torch.tensor([len(r) - 1 for r, _ in rows])
            for i, (row, _) in enumerate(rows):  # right padding: later tokens cannot affect earlier ones
                ids[i, : len(row)] = torch.tensor(row)
            labels = [self.tokenizer(w, add_special_tokens=False)["input_ids"] for w in task.labels]
            if any(len(x) != 1 for x in labels):
                raise ValueError(f"{tenant}: every label must be a single token")
            self.cache[key] = ids, last, torch.tensor([y for _, y in rows]), torch.tensor([x[0] for x in labels])
        return self.cache[key]

    def _logits(self, base: str, ids, last, labels):
        """Score only the label tokens at the last position, which skips most of the output layer."""
        model = self.models[base].get_base_model()
        hidden = model.base_model(input_ids=ids).last_hidden_state[torch.arange(len(ids)), last]
        return hidden @ model.get_output_embeddings().weight[labels].T

    @torch.no_grad()
    def evaluate(self, tenant, base, adapter):
        set_peft_model_state_dict(self.models[base], adapter)
        self.models[base].eval()
        ids, last, y, labels = self._encode(tenant, "test")
        guesses = [
            self._logits(base, i, n, labels).argmax(-1) for i, n in zip(ids.split(128), last.split(128), strict=True)
        ]
        return (torch.cat(guesses) == y).tolist()

    def train(self, tenant, base, start, steps):
        model = self.models[base]
        set_peft_model_state_dict(model, start or self.blank[base])
        model.train()
        ids, last, y, labels = self._encode(tenant, "train")
        rng = random.Random(f"{self.seed}/{tenant}/{base}/{steps}")
        params = [p for p in model.parameters() if p.requires_grad]
        # A full learning rate would first undo what the old adapter already knows.
        optimizer = torch.optim.AdamW(params, self.lr / 5 if start else self.lr, weight_decay=0.01)
        schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: 1 - s / steps)
        for _ in range(steps):
            pick = torch.tensor(rng.choices(range(len(y)), k=self.batch))
            loss = torch.nn.functional.cross_entropy(self._logits(base, ids[pick], last[pick], labels), y[pick])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            schedule.step()
        return self._state(base)
