"""AstraMIA reference implementation."""

from .continuum import ContinuumModel
from .trajectory import trajectory_embedding

__all__ = ["ContinuumModel", "trajectory_embedding"]
__version__ = "0.1.0"
