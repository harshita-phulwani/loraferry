from __future__ import annotations

from collections import Counter

from .migrate import Outcome


def table(outcomes: list[Outcome], retrain_cost: int) -> str:
    lines = [f"{'tenant':14}{'moved by':10}{'old':>7}{'new':>7}{'worst case':>12}{'steps':>7}"]
    for o in outcomes:
        v = o.verdict
        new = "-" if o.how == "hold" else f"{v.new:.1%}"
        lines.append(f"{o.tenant:14}{o.how:10}{v.old:7.1%}{new:>7}{v.worst_case:+12.1%}{o.cost:7}")
    spent, full = sum(o.cost for o in outcomes), retrain_cost * len(outcomes)
    ways = ", ".join(f"{n} {how}" for how, n in Counter(o.how for o in outcomes).most_common())
    lines += [
        "",
        f"{len(outcomes)} adapters: {ways}",
        f"{spent:,} training steps instead of {full:,} ({1 - spent / full:.0%} saved)",
    ]
    return "\n".join(lines)
