"""Loads the six-layer ODD and checks concrete values against it. No simulator import."""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

ROOT = Path(__file__).resolve().parents[1]
UNSET = ("absent", "native")  # both are None in a concrete scenario


class OddError(ValueError):
    """Outside the ODD, or malformed."""


@dataclass(frozen=True)
class Item:
    name: str
    layer: str
    label: str
    unit: str
    min: float
    max: float
    default: Any
    ends: list
    meaning: str

    def check(self, value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise OddError(f"{self.name}: expected a finite number, got {value!r}")
        if not self.min <= value <= self.max:
            raise OddError(f"{self.name}: {value} is outside [{self.min}, {self.max}] {self.unit}")
        return float(value)


class Odd:
    def __init__(self, path: Path = ROOT / "config/odd_nut.yaml"):
        data = Path(path).read_bytes()
        self.raw, self.sha256, self.items = yaml.safe_load(data), hashlib.sha256(data).hexdigest(), {}
        if list(self.raw["layers"]) != ["L1", "L2", "L3", "L4", "L5", "L6"]:
            raise OddError("the ODD must define layers L1 to L6")
        for layer, spec in self.raw["layers"].items():
            for name, p in spec["items"].items():
                item = self.items[name] = Item(name=name, layer=layer, **p)
                for v in item.ends + ([] if item.default in UNSET else [item.default]):
                    item.check(v)

    def complete(self, values: Mapping[str, Any]) -> dict:
        """Every item with its value. None means the object is absent or the native value stays."""
        unknown = set(values) - set(self.items)
        if unknown:
            raise OddError(f"items not in the ODD: {sorted(unknown)}")
        return {n: i.check(values[n]) if n in values else None if i.default in UNSET else float(i.default) for n, i in self.items.items()}

    def changed(self, values: Mapping[str, Any]) -> list[str]:
        """Items that differ from normal."""
        return [n for n, v in self.complete(values).items() if v is not None and (self.items[n].default in UNSET or v != self.items[n].default)]

    def layers(self, values: Mapping[str, Any]) -> list[str]:
        return sorted({self.items[n].layer for n in self.changed(values)})
