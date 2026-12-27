import random

import pytest

from loraferry import Adapter, BaseMismatch, Canary, Registry, compare, fingerprint, migrate
from loraferry.cli import main
from loraferry.migrate import Step, migrate_one, waves
from loraferry.sim import SimAdapter, SimFleet


def test_gate_needs_proof_not_just_a_similar_score():
    old = [True] * 18 + [False] * 2
    assert not compare(old, old[::-1], margin=0.03).passed  # 20 examples cannot rule out a drop
    many = [i % 10 > 0 for i in range(3000)]
    assert compare(many, many).passed


def test_gate_rejects_a_clear_drop_and_accepts_a_gain():
    rng = random.Random(0)
    old = [rng.random() < 0.9 for _ in range(1000)]
    new = [x and rng.random() < 0.9 for x in old]
    assert not compare(old, new).passed
    assert compare(new, old).passed


def test_gate_rarely_passes_a_drop_equal_to_the_margin():
    rng, passed = random.Random(1), 0
    for _ in range(1500):
        # Both adapters disagree on 15% of examples. The new one is truly 3 points worse.
        draws = [rng.random() for _ in range(600)]
        old = [d >= 0.06 for d in draws]
        new = [not 0.06 <= d < 0.15 for d in draws]
        passed += compare(old, new, margin=0.03).passed
    assert passed / 1500 <= 0.07


def test_gate_checks_its_input():
    with pytest.raises(ValueError):
        compare([True], [True, False])
    with pytest.raises(ValueError):
        compare([], [])


def test_canary_rolls_back_fast_when_the_new_adapter_is_bad():
    rng, canary = random.Random(2), Canary()
    while canary.status == "running":
        canary.observe(True, rng.random() < 0.7)
    assert canary.status == "rolled back" and canary.seen < 100 and canary.share == 0


def test_canary_reaches_full_traffic_when_nothing_is_wrong():
    canary = Canary(per_stage=10)
    shares = []
    while canary.status == "running":
        shares.append(canary.share)
        canary.observe(True, True)
    assert sorted(set(shares)) == [0.05, 0.25, 1.0] and canary.status == "done"
    assert canary.observe(True, False) == "done"


def test_canary_false_alarm_rate_is_below_alpha():
    rng, alarms = random.Random(3), 0
    for _ in range(3000):
        canary = Canary(alpha=0.05)
        while canary.status == "running":
            canary.observe(rng.random() < 0.8, rng.random() < 0.8)
        alarms += canary.status == "rolled back"
    assert alarms / 3000 <= 0.05


class Scripted:
    """A backend where the number of training steps decides the score."""

    def __init__(self, needs, warm_only=False):
        self.needs, self.calls = needs, []

    def evaluate(self, tenant, base, adapter):
        good = base == "old" or adapter >= self.needs
        return [good or i % 3 > 0 for i in range(900)]

    def train(self, tenant, base, start, steps):
        self.calls.append((start, steps))
        return steps


@pytest.mark.parametrize(
    "needs,how,cost", [(0, "copy", 0), (30, "refresh", 30), (200, "retrain", 230), (999, "hold", 230)]
)
def test_ladder_stops_at_the_cheapest_step_that_passes(needs, how, cost):
    outcome = migrate_one(Scripted(needs), "t", 0, "old", "new")
    assert (outcome.how, outcome.cost) == (how, cost)
    assert (outcome.adapter == 0) == (how in {"copy", "hold"})


def test_retrain_starts_from_nothing_and_refresh_from_the_old_adapter():
    backend = Scripted(999)
    migrate_one(backend, "t", 7, "old", "new", ladder=[Step("refresh", 5), Step("retrain", 9, warm=False)])
    assert backend.calls == [(7, 5), (None, 9)]


def test_migration_can_resume():
    sim, done = SimFleet(tenants=6), []
    migrate(sim, sim.fleet, "old", "new", on_done=lambda o: done.append(o.tenant))
    assert done == sim.names
    rest = migrate(sim, sim.fleet, "old", "new", skip=done[:4])
    assert [o.tenant for o in rest] == done[4:]


def test_simulated_fleet_keeps_its_quality():
    sim = SimFleet(tenants=40, seed=4)
    outcomes = migrate(sim, sim.fleet, "old", "new")
    worse = [
        o for o in outcomes if o.how != "hold" and sim.best[o.tenant] - sim.skill(o.tenant, "new", o.adapter) > 0.03
    ]
    assert len(worse) <= 2
    assert {o.how for o in outcomes} >= {"copy", "retrain"}
    assert all(isinstance(o.adapter, SimAdapter) for o in outcomes)


def test_waves_cover_everyone_once_and_start_small():
    traffic = {f"t{i}": 1000 - i for i in range(40)}
    parts = waves(traffic)
    assert [len(p) for p in parts] == [2, 8, 30]
    assert sorted(sum(parts, [])) == sorted(traffic) and parts[0] == ["t39", "t38"]
    assert waves({"only": 1}) == [["only"]]


def test_registry_survives_reload_and_rolls_back(tmp_path):
    path = tmp_path / "deep" / "registry.json"
    first = Registry(path).add("acme", "base1", "a/v1", "original")
    registry = Registry(path)
    second = registry.add("acme", "base2", "a/v2", "copy", 0.9)
    assert registry.current("acme") == first  # adding does not switch traffic
    registry.promote(second)
    assert Registry(path).current("acme") == Adapter("acme", 2, "base2", "a/v2", "copy", 0.9)
    assert registry.rollback("acme") == first
    with pytest.raises(LookupError):
        registry.rollback("acme")


def test_registry_refuses_the_wrong_base(tmp_path):
    registry = Registry(tmp_path / "r.json")
    registry.add("acme", "base1", "a/v1", "original")
    assert registry.check("acme", "base1").version == 1
    with pytest.raises(BaseMismatch, match="base1"):
        registry.check("acme", "base2")


def test_fingerprint_depends_on_weights_only(tmp_path):
    for name, weights, note in (("a", b"1", "x"), ("b", b"1", "y"), ("c", b"2", "x")):
        (tmp_path / name).mkdir()
        (tmp_path / name / "model.safetensors").write_bytes(weights)
        (tmp_path / name / "README.md").write_text(note)
    a, b, c = (fingerprint(tmp_path / n) for n in "abc")
    assert a == b != c
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError):
        fingerprint(tmp_path / "empty")


def test_cli(tmp_path, capsys):
    for name, weights in (("old", b"1"), ("new", b"2")):
        (tmp_path / name).mkdir()
        (tmp_path / name / "model.safetensors").write_bytes(weights)
    reg = str(tmp_path / "r.json")
    assert main(["add", reg, "acme", "adapters/acme", str(tmp_path / "old")]) == 0
    assert main(["check", reg, "acme", str(tmp_path / "old")]) == 0
    assert main(["check", reg, "acme", str(tmp_path / "new")]) == 1
    assert main(["status", reg]) == 0
    assert "refused" in capsys.readouterr().out
    assert main(["demo", "--out", str(tmp_path / "demo")]) == 0
    assert "tenant-05 rolled back" in capsys.readouterr().out
