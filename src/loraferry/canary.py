"""Watch live traffic after the switch, and roll back one tenant as soon as it is clear."""

from __future__ import annotations

from dataclasses import dataclass, field

STAGES = (0.05, 0.25, 1.0)


@dataclass
class Canary:
    """Answers a growing share of a tenant's traffic with the new adapter.

    Each watched request is also answered by the old adapter. ``observe`` takes whether
    each answer was right. The evidence is a betting score: it multiplies when only the
    new adapter is wrong and shrinks when only the old one is. If the new adapter is no
    worse, the chance that the score ever reaches ``1 / alpha`` is at most ``alpha``, so
    it is safe to look after every single request.
    """

    per_stage: int = 100
    alpha: float = 0.01
    stake: float = 0.5
    stage: int = 0
    seen: int = 0
    evidence: float = 1.0
    status: str = "running"
    history: list[str] = field(default_factory=list)

    @property
    def share(self) -> float:
        if self.status == "rolled back":
            return 0.0
        return 1.0 if self.status == "done" else STAGES[self.stage]

    def observe(self, old_ok: bool, new_ok: bool) -> str:
        if self.status != "running":
            return self.status
        self.seen += 1
        if old_ok != new_ok:
            self.evidence *= 1 + self.stake * (1 if old_ok else -1)
        if self.evidence >= 1 / self.alpha:
            self.status = "rolled back"
            self.history.append(f"rolled back at {STAGES[self.stage]:.0%} after {self.seen} requests")
        elif self.seen >= self.per_stage * (self.stage + 1):
            if self.stage + 1 == len(STAGES):
                self.status = "done"
                self.history.append(f"done after {self.seen} requests")
            else:
                self.stage += 1
                self.history.append(f"moved to {STAGES[self.stage]:.0%} after {self.seen} requests")
        return self.status
