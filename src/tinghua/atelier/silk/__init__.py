"""Sized silk with explicit wetting and diffusion controls."""
from functools import partial


def _check(variant):
    if variant not in ("fine-silk", "silk"):
        raise ValueError("unknown silk variant")


def render(rows, variant, *, width=2560, height=1440):
    _check(variant)
    from tinghua.atelier.base import run
    from .paint import setup
    if type(width) is not int or type(height) is not int or min(width, height) < 64:
        raise ValueError("design width and height must be integers of at least 64")
    return run(rows, width, height, partial(setup, variant=variant), travel=True)
