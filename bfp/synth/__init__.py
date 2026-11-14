"""Member 2 - Synthetic Data Generation.

Oversampling, graph synthesis and diffusion generators, plus statistical
validation (MMD + first-Wasserstein). Every generated row is stamped SYNTHETIC.

Run everything (generate + validate + augmented artifacts + ablation):
    python scripts/run_synth.py --config configs/default.yaml
"""
from .augment import merge, n_for_ratio, train_view
from .generators import (
    CtganGenerator,
    DiGressGenerator,
    GeneratorNotFittedError,
    GraphSmoteGenerator,
    SmoteGenerator,
    TvaeGenerator,
)
from .simulators import TypologySimulator, load_amlsim, load_amlworld
from .validate import DistributionValidatorImpl

__all__ = [
    "SmoteGenerator",
    "GraphSmoteGenerator",
    "CtganGenerator",
    "TvaeGenerator",
    "DiGressGenerator",
    "DistributionValidatorImpl",
    "GeneratorNotFittedError",
    "TypologySimulator",
    "load_amlworld",
    "load_amlsim",
    "train_view",
    "merge",
    "n_for_ratio",
]
