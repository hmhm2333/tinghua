"""Ink on xuan paper, rendered at 2× on NVIDIA OpenCL."""


def render(rows, *, width=1920, height=1080):
    """Replay ordered row dictionaries from blank paper. Return RGB8 bytes and diagnostics."""
    import os
    if os.getenv('TINGHUA_DEVICE', 'auto') not in ('auto', 'gpu'):
        raise ValueError('ink needs OpenCL GPU')
    from .renderer import replay
    return replay(rows, width=width, height=height)
