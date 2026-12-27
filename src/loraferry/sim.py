"""A simulated fleet for the demo and the tests. No models involved."""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class SimAdapter:
    base: str
    skill: float  # chance of a right answer on the base it was made for


class SimFleet:
    """Tenants whose adapters lose a different amount of quality on the new base."""

    def __init__(self, tenants: int = 24, examples: int = 600, seed: int = 0):
        rng = random.Random(seed)
        self.seed, self.examples = seed, examples
        self.names = [f"tenant-{i:02}" for i in range(tenants)]
        self.best = {t: rng.uniform(0.8, 0.96) for t in self.names}
        self.loss = {t: rng.choice([0, 0, 0.002, 0.08, 0.15, 0.4]) for t in self.names}
        self.traffic = {t: int(10 ** rng.uniform(2, 5)) for t in self.names}
        self.blind = {t: 0.0 for t in self.names}  # extra loss that the held-out set does not show
        self.fleet = {t: SimAdapter("old", self.best[t]) for t in self.names}

    def skill(self, tenant: str, base: str, adapter: SimAdapter) -> float:
        return adapter.skill if adapter.base == base else max(0.0, adapter.skill - self.loss[tenant])

    def _hard(self, tenant: str, count: int, stream: str) -> list[float]:
        rng = random.Random(f"{self.seed}/{tenant}/{stream}")
        return [rng.random() for _ in range(count)]

    def evaluate(self, tenant, base, adapter):
        skill = self.skill(tenant, base, adapter)
        return [x < skill for x in self._hard(tenant, self.examples, "held-out")]

    def train(self, tenant, base, start, steps):
        begin = self.skill(tenant, base, start) if start else 0.2
        rate = 0.05 if start else 0.03
        return SimAdapter(base, self.best[tenant] - (self.best[tenant] - begin) * (1 - rate) ** steps)

    def live(self, tenant, old: SimAdapter, new: SimAdapter, count: int):
        """Pairs of (old answer right, new answer right) on real traffic."""
        for x in self._hard(tenant, count, "live"):
            yield x < old.skill, x < self.skill(tenant, "new", new) - self.blind[tenant]
