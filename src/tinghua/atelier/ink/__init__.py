"""Ink on xuan paper, rendered at 2× on the selected GPU."""
from .player import Checkpoint, Player

__all__ = ['Checkpoint', 'Player', 'render']


def render(rows, *, width=1920, height=1080):
    """Replay ordered row dictionaries from blank paper. Return RGB8 bytes and diagnostics."""
    from ...platform_backend import require_atelier
    require_atelier()
    from .renderer import replay
    return replay(rows, width=width, height=height)
