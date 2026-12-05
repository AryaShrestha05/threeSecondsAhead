"""Physics baselines that every model is compared against."""

from .simple_guessers import BASELINES, constant_turn_rate, constant_velocity

__all__ = ["BASELINES", "constant_turn_rate", "constant_velocity"]
