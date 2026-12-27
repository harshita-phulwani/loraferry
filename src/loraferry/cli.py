from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .canary import Canary
from .migrate import LADDER, migrate, waves
from .registry import BaseMismatch, Registry, fingerprint
from .report import table
from .sim import SimFleet


def demo(out: str) -> int:
    sim = SimFleet()
    sim.blind["tenant-05"] = 0.25  # its live traffic has a problem the held-out set never shows
    path = Path(out) / "registry.json"
    path.unlink(missing_ok=True)
    registry = Registry(path)
    for t, a in sim.fleet.items():
        registry.add(t, "old", f"{t}/v1", "original", a.skill)
    outcomes = migrate(sim, sim.fleet, "old", "new")
    print(table(outcomes, LADDER[-1].cost))
    moved = {o.tenant: o for o in outcomes if o.how != "hold"}
    print("\nCanary waves, smallest tenants first:")
    for number, wave in enumerate(waves({t: sim.traffic[t] for t in moved}), 1):
        bad = []
        for t in wave:
            registry.promote(registry.add(t, "new", f"{t}/v2", moved[t].how, moved[t].verdict.new))
            canary = Canary()
            for old_ok, new_ok in sim.live(t, sim.fleet[t], moved[t].adapter, 400):
                if canary.observe(old_ok, new_ok) != "running":
                    break
            if canary.status == "rolled back":
                registry.rollback(t)
                bad.append(f"{t} {canary.history[-1]}")
        print(
            f"  wave {number}: {len(wave) - len(bad)} of {len(wave)} live on the new base"
            + "".join(f"\n    {b}" for b in bad)
        )
    print(f"\nRegistry written to {path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="loraferry", description="Move LoRA adapters to a new base model.")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("demo", help="migrate a simulated fleet of 24 tenants")
    p.add_argument("--out", default="out/demo")
    p = sub.add_parser("fingerprint", help="print the identity of a base model folder")
    p.add_argument("base")
    p = sub.add_parser("add", help="record an adapter and the base model it was trained on")
    for name in ("registry", "tenant", "adapter", "base"):
        p.add_argument(name)
    p = sub.add_parser("check", help="exit with 1 if a tenant's live adapter does not fit a base model")
    for name in ("registry", "tenant", "base"):
        p.add_argument(name)
    p = sub.add_parser("rollback", help="return a tenant to its previous adapter")
    for name in ("registry", "tenant"):
        p.add_argument(name)
    p = sub.add_parser("status", help="list live adapters")
    p.add_argument("registry")
    args = parser.parse_args(argv)

    if args.command == "demo":
        return demo(args.out)
    if args.command == "fingerprint":
        print(fingerprint(args.base))
        return 0
    registry = Registry(args.registry)
    if args.command == "add":
        a = registry.add(args.tenant, fingerprint(args.base), args.adapter, "original")
        print(f"{a.tenant} v{a.version} on base {a.base}")
    elif args.command == "rollback":
        a = registry.rollback(args.tenant)
        print(f"{a.tenant} is back on v{a.version} (base {a.base})")
    elif args.command == "status":
        for tenant in sorted(registry.live):
            a = registry.current(tenant)
            print(f"{tenant:20} v{a.version}  base {a.base}  {a.how}")
    else:
        try:
            a = registry.check(args.tenant, fingerprint(args.base))
        except BaseMismatch as e:
            print(f"refused: {e}")
            return 1
        print(f"ok: {a.tenant} v{a.version} belongs to this base")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
