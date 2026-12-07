import csv
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class FeederMatch:
    feeder_id: str
    zone: str
    area: str
    customers: int


def _normalise(text: str) -> str:
    return " ".join(text.lower().split())


class FeederLookup:
    def __init__(self, areas: dict[str, FeederMatch]):
        self._areas = areas

    @classmethod
    def from_csv(cls, path: Path) -> "FeederLookup":
        areas: dict[str, FeederMatch] = {}
        with open(path, newline="", encoding="utf-8") as file:
            for row in csv.DictReader(file):
                for area in row["areas"].split(";"):
                    area = area.strip()
                    if area:
                        areas[_normalise(area)] = FeederMatch(
                            feeder_id=row["feeder_id"].strip().upper(),
                            zone=row["zone"].strip(),
                            area=area,
                            customers=int(row["n_meters"]),
                        )
        return cls(areas)

    def find(self, area_text: str | None) -> FeederMatch | None:
        if not area_text:
            return None
        return self._areas.get(_normalise(area_text))

    def __len__(self) -> int:
        return len(self._areas)
