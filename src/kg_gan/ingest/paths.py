from __future__ import annotations
import os
from dataclasses import dataclass

@dataclass(frozen=True)
class DatasetPaths:
    base_path: str
    dataset_name: str
    variant: str  # with_inverses or no_inverses

    @property
    def root(self) -> str:
        return os.path.join(self.base_path, "datasets", self.dataset_name, self.variant)

    @property
    def raw_dir(self) -> str:
        return os.path.join(self.root, "raw")

    @property
    def processed_dir(self) -> str:
        return os.path.join(self.root, "processed")

    @property
    def runs_dir(self) -> str:
        return os.path.join(self.root, "runs")

def ensure_dirs(dp: DatasetPaths) -> None:
    os.makedirs(dp.raw_dir, exist_ok=True)
    os.makedirs(dp.processed_dir, exist_ok=True)
    os.makedirs(dp.runs_dir, exist_ok=True)
