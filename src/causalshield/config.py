"""Central configuration for CausalShield offline pipeline and dashboard."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ProjectConfig:
    """Immutable configuration values grounded in the CausalShield design spec."""

    project_root: Path = Path(__file__).resolve().parents[2]
    raw_dunnhumby_dir: Path = Path("data/raw/dunnhumby")
    raw_hillstrom_path: Path = Path("data/raw/hillstrom.csv")
    processed_dir: Path = Path("data/processed")
    cache_dir: Path = Path("artifacts/ui_cache")
    target_campaign: int = 18
    n_store_clusters: int = 5
    conformal_alpha: float = 0.10
    propensity_bounds: tuple[float, float] = (0.05, 0.95)
    default_margin_rate: float = 0.30
    default_campaign_cost: float = 5.0
    random_state: int = 42

    def resolve_path(self, rel_or_abs: Path) -> Path:
        return rel_or_abs if rel_or_abs.is_absolute() else (self.project_root / rel_or_abs)
