"""Which adapter was trained on which base model, and which one serves each tenant."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path


class BaseMismatch(RuntimeError):
    """An adapter was about to run on a base model it was not made for."""


@dataclass(frozen=True)
class Adapter:
    tenant: str
    version: int
    base: str  # fingerprint of the base model
    path: str
    how: str  # original, copy, refresh or retrain
    score: float | None = None


def fingerprint(folder: str | Path) -> str:
    """Hash a model's weight files. A new download of the same weights gives the same value."""
    files = sorted(p for p in Path(folder).iterdir() if p.suffix in {".safetensors", ".bin"})
    if not files:
        raise FileNotFoundError(f"no .safetensors or .bin files in {folder}")
    if any(p.suffix == ".safetensors" for p in files):
        files = [p for p in files if p.suffix == ".safetensors"]
    digest = hashlib.sha256()
    for file in files:
        with file.open("rb") as f:
            while chunk := f.read(1 << 20):
                digest.update(chunk)
    return digest.hexdigest()[:16]


class Registry:
    """A JSON file that is replaced in one step, so a crash cannot leave it half written."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        data = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}
        self.adapters = [Adapter(**a) for a in data.get("adapters", [])]
        self.live: dict[str, int] = data.get("live", {})

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_suffix(".tmp")
        temp.write_text(
            json.dumps({"live": self.live, "adapters": [asdict(a) for a in self.adapters]}, indent=2), encoding="utf-8"
        )
        os.replace(temp, self.path)

    def versions(self, tenant: str) -> list[Adapter]:
        return [a for a in self.adapters if a.tenant == tenant]

    def add(self, tenant: str, base: str, path: str, how: str, score: float | None = None) -> Adapter:
        number = max((a.version for a in self.versions(tenant)), default=0) + 1
        adapter = Adapter(tenant, number, base, str(path), how, score)
        self.adapters.append(adapter)
        self.live.setdefault(tenant, number)
        self._save()
        return adapter

    def current(self, tenant: str) -> Adapter:
        return next(a for a in self.versions(tenant) if a.version == self.live[tenant])

    def promote(self, adapter: Adapter) -> None:
        self.live[adapter.tenant] = adapter.version
        self._save()

    def rollback(self, tenant: str) -> Adapter:
        """Go back to the newest version older than the live one."""
        older = [a for a in self.versions(tenant) if a.version < self.live[tenant]]
        if not older:
            raise LookupError(f"{tenant} has no older version")
        self.promote(older[-1])
        return older[-1]

    def check(self, tenant: str, base: str) -> Adapter:
        """The adapter to load, or an error if it does not belong to ``base``.

        Adapters fit any base of the same shape, so a wrong pair loads without complaint
        and answers badly.
        """
        adapter = self.current(tenant)
        if adapter.base != base:
            raise BaseMismatch(f"{tenant} v{adapter.version} was made for base {adapter.base}, not {base}")
        return adapter
