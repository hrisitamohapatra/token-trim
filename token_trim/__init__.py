"""Token Trim: count LLM prompt tokens and cut the ones the model doesn't need."""
from .counting import ENCODINGS, Counter, claude_count, estimate
from .strategies import BY_ID, DEFAULT_ON, STRATEGIES, TrimResult, trim

__all__ = ["ENCODINGS", "Counter", "claude_count", "estimate", "BY_ID", "DEFAULT_ON", "STRATEGIES", "TrimResult", "trim"]
__version__ = "0.2.0"
