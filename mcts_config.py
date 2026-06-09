from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum, auto


class UCTVariant(Enum):
    BASIC     = auto()
    RAVE      = auto()
    PROG_WIDE = auto()


@dataclass(frozen=True)
class BasicConfig:
    variant:              UCTVariant = UCTVariant.BASIC
    exploration_constant: float      = 1.414
    iterations:           int        = 1000


@dataclass(frozen=True)
class RaveConfig:
    variant:              UCTVariant = UCTVariant.RAVE
    exploration_constant: float      = 1.414
    iterations:           int        = 1000
    k:                    float      = 500.0   # schedule parameter


@dataclass(frozen=True)
class ProgWideConfig:
    variant:              UCTVariant = UCTVariant.PROG_WIDE
    exploration_constant: float      = 1.414
    iterations:           int        = 1000
    k:                    float      = 1.5     # width multiplier
    alpha:                float      = 0.5     # expansion rate ∈ (0, 1)


MCTSConfig = BasicConfig | RaveConfig | ProgWideConfig

# change variant
ACTIVE_CONFIG: MCTSConfig = BasicConfig()
# ACTIVE_CONFIG: MCTSConfig = RaveConfig(k=300)
# ACTIVE_CONFIG: MCTSConfig = ProgWideConfig(alpha=0.6)