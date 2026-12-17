"""MetisCraft: train Jev-style System One decision models.

A decision model answers a typed question (yes/no, choice, graded score,
multi-label) in one forward pass and returns calibrated probabilities.
"""

__version__ = "0.2.0rc1"
# 仅用于推理与评测。Default for inference and evaluation only.
DEFAULT_BATCH_SIZE = 8


def _require(condition: bool, message: object, error: type[Exception] = ValueError) -> None:
    """显式校验输入，优化模式下也会执行。Check inputs even under python -O."""
    if not condition:
        raise error(message)
