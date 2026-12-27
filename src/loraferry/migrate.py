"""Try the cheapest way to move each adapter, and pay for more only when the gate says no."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from .gate import Verdict, compare


@dataclass(frozen=True)
class Step:
    """One way to get an adapter for the new base. ``cost`` is in training steps."""

    how: str
    cost: int
    warm: bool = True  # start from the old adapter


#: Copy costs nothing, refresh continues training for a short while, retrain starts over.
LADDER = (Step("copy", 0), Step("refresh", 30), Step("retrain", 200, warm=False))


class Backend(Protocol):
    """What loraferry needs from your training and evaluation code."""

    def evaluate(self, tenant: str, base: str, adapter: Any) -> Sequence[bool]:
        """Right or wrong for each held-out example, always in the same order."""

    def train(self, tenant: str, base: str, start: Any | None, steps: int) -> Any:
        """A new adapter for ``base``. ``start`` is an adapter to continue from, or None."""


@dataclass(frozen=True)
class Outcome:
    tenant: str
    how: str  # copy, refresh, retrain, or hold when nothing passed
    adapter: Any
    cost: int
    verdict: Verdict
    tried: tuple[tuple[str, Verdict], ...]


def migrate_one(
    backend: Backend,
    tenant: str,
    adapter: Any,
    old_base: str,
    new_base: str,
    ladder: Sequence[Step] = LADDER,
    margin: float = 0.03,
    confidence: float = 0.95,
) -> Outcome:
    before = backend.evaluate(tenant, old_base, adapter)
    spent, tried = 0, []
    # Several tries give several chances to pass by luck, so each try gets a share of the risk.
    strict = 1 - (1 - confidence) / len(ladder)
    for step in ladder:
        moved = adapter if not step.cost else backend.train(tenant, new_base, adapter if step.warm else None, step.cost)
        spent += step.cost
        verdict = compare(before, backend.evaluate(tenant, new_base, moved), margin, strict)
        tried.append((step.how, verdict))
        if verdict.passed:
            return Outcome(tenant, step.how, moved, spent, verdict, tuple(tried))
    return Outcome(tenant, "hold", adapter, spent, verdict, tuple(tried))


def migrate(
    backend: Backend,
    fleet: dict[str, Any],
    old_base: str,
    new_base: str,
    on_done: Callable[[Outcome], None] | None = None,
    skip: Iterable[str] = (),
    **options,
) -> list[Outcome]:
    """Move every tenant in ``fleet`` (name to adapter). Tenants in ``skip`` are already done."""
    done, outcomes = set(skip), []
    for tenant, adapter in fleet.items():
        if tenant in done:
            continue
        outcome = migrate_one(backend, tenant, adapter, old_base, new_base, **options)
        outcomes.append(outcome)
        if on_done:
            on_done(outcome)
    return outcomes


def waves(traffic: dict[str, int], sizes: Sequence[float] = (0.05, 0.25, 1.0)) -> list[list[str]]:
    """Split tenants into waves, smallest traffic first, by share of the fleet."""
    order = sorted(traffic, key=lambda t: (traffic[t], t))
    out, start = [], 0
    for size in sizes:
        end = max(start + 1, round(size * len(order)))
        if order[start:end]:
            out.append(order[start:end])
        start = end
    return out
