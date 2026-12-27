"""Move 48 real adapters across two base-model upgrades and compare three policies.

python benchmarks/run.py            needs the "hf" extra, downloads Pythia-14M (57 MB), writes results.json
python benchmarks/run.py --quick    simulated fleet for CI, writes nothing

Upgrade A is a published one: Pythia-14M from training step 100,000 to 143,000.
Upgrade B is larger: the same final model after more training on Python source code.
"""

from __future__ import annotations

import argparse
import json
import sys
import sysconfig
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from loraferry import migrate
from loraferry.migrate import LADDER, migrate_one

HERE = Path(__file__).parent
MARGIN, TENANTS = 0.03, 48
RETRAIN = LADDER[-1].cost


def load(where: str):
    from transformers import AutoModelForCausalLM

    name, _, revision = where.partition("@")
    return AutoModelForCausalLM.from_pretrained(name, revision=revision or "main", dtype="float32")


def make_shifted(source: str, folder: Path, steps: int = 120) -> None:
    """Upgrade B: keep training every weight on the Python standard library."""
    import torch
    from transformers import AutoTokenizer

    model, tokenizer = load(source), AutoTokenizer.from_pretrained(source.partition("@")[0])
    files = sorted(Path(sysconfig.get_paths()["stdlib"]).glob("*.py"))
    text = "".join(f.read_text(encoding="utf-8", errors="ignore") for f in files)[:1_500_000]
    ids = torch.tensor(tokenizer(text)["input_ids"])
    torch.manual_seed(0)
    optimizer = torch.optim.AdamW(model.parameters(), 1e-3)
    for _ in range(steps):
        at = torch.randint(0, len(ids) - 64, (16,))
        batch = torch.stack([ids[i : i + 64] for i in at])
        model(input_ids=batch, labels=batch).loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad()
    model.save_pretrained(folder)


WORKER = {}


def start_worker(bases: dict, tokenizer: str) -> None:
    """Load the models once per process: they are most of the memory."""
    import torch
    from tasks import make_tasks

    from loraferry.hf import PeftBackend

    torch.set_num_threads(4)
    tasks, fresh = make_tasks(TENANTS)
    backend = PeftBackend({k: load(v) for k, v in bases.items()}, tokenizer, tasks)
    final = PeftBackend.__new__(PeftBackend)
    final.__dict__ = {**backend.__dict__, "tasks": fresh, "cache": {}}
    WORKER.update(backend=backend, final=final)


def one_tenant(tenant: str) -> dict:
    backend, final = WORKER["backend"], WORKER["final"]

    def score(base, adapter):
        right = final.evaluate(tenant, base, adapter)
        return sum(right) / len(right)

    old = backend.train(tenant, "old", None, RETRAIN)
    row = {"tenant": tenant, "old": score("old", old)}
    for upgrade in ("A", "B"):
        ferry = migrate_one(backend, tenant, old, "old", upgrade, margin=MARGIN)
        fresh_adapter = ferry.adapter if ferry.how == "retrain" else backend.train(tenant, upgrade, None, RETRAIN)
        row[upgrade] = {
            "copy": score(upgrade, old),
            "retrain": score(upgrade, fresh_adapter),
            "loraferry": score("old" if ferry.how == "hold" else upgrade, ferry.adapter),
            "how": ferry.how,
            "steps": ferry.cost,
        }
    return row


def summarise(rows: list[dict]) -> dict:
    out = {}
    for upgrade in ("A", "B"):
        cost = {"copy": 0, "retrain": RETRAIN * len(rows), "loraferry": sum(r[upgrade]["steps"] for r in rows)}
        out[upgrade] = {
            policy: {
                "tenants_worse": sum(r["old"] - r[upgrade][policy] > MARGIN for r in rows),
                "largest_drop": max(r["old"] - r[upgrade][policy] for r in rows),
                "mean_accuracy": sum(r[upgrade][policy] for r in rows) / len(rows),
                "training_steps": cost[policy],
            }
            for policy in ("copy", "retrain", "loraferry")
        }
        hows = [r[upgrade]["how"] for r in rows]
        out[upgrade]["loraferry"]["ways"] = {h: hows.count(h) for h in ("copy", "refresh", "retrain", "hold")}
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--old", default="EleutherAI/pythia-14m@step100000")
    parser.add_argument("--new", default="EleutherAI/pythia-14m")
    parser.add_argument("--work", default="out/benchmark", help="folder for the model of upgrade B")
    parser.add_argument("--workers", type=int, default=2, help="each one needs about 1.5 GB of memory")
    args = parser.parse_args()
    if args.quick:
        from loraferry.sim import SimFleet

        worse = 0
        for seed in range(20):
            sim = SimFleet(seed=seed)
            for o in migrate(sim, sim.fleet, "old", "new", margin=MARGIN):
                base = "old" if o.how == "hold" else "new"
                worse += sim.best[o.tenant] - sim.skill(o.tenant, base, o.adapter) > MARGIN
        print(f"{worse} of {20 * 24} simulated tenants ended more than {MARGIN:.0%} worse")
        assert worse <= 0.05 * 20 * 24
        return
    sys.path.insert(0, str(HERE))
    from tasks import make_tasks

    shifted = Path(args.work) / "pythia-14m-python"
    if not shifted.exists():
        make_shifted(args.new, shifted)
    bases = {"old": args.old, "A": args.new, "B": str(shifted)}
    names = list(make_tasks(TENANTS)[0])
    partial = Path(args.work) / "tenants.jsonl"  # finished tenants, so a stopped run can continue
    lines = partial.read_text(encoding="utf-8").splitlines() if partial.exists() else []
    done = {r["tenant"]: r for r in map(json.loads, lines)}
    todo = [n for n in names if n not in done]
    with ProcessPoolExecutor(
        args.workers, initializer=start_worker, initargs=(bases, args.new.partition("@")[0])
    ) as pool:
        for row in pool.map(one_tenant, todo):
            done[row["tenant"]] = row
            with partial.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
    rows = [done[n] for n in names]
    result = {"margin": MARGIN, "tenants": len(rows), "summary": summarise(rows), "rows": rows}
    (HERE / "results.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result["summary"], indent=1))


if __name__ == "__main__":
    main()
