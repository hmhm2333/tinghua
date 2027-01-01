"""Editable motion candidates. Optional numerical methods load only on request."""

from .correction import observe, revise
from .material import MaterialTrack, solve_material, visible_samples
from .skin import Band, Seam, Skin
from .source import GuideTake, SourceTake, linear, transfer
from .stroke import Attachment, StrokeMotion
from .surface import StrokeSurface

__all__ = [
    "Attachment",
    "Band",
    "GuideTake",
    "MaterialTrack",
    "Seam",
    "Skin",
    "SourceTake",
    "StrokeMotion",
    "StrokeSurface",
    "linear",
    "observe",
    "revise",
    "solve_material",
    "transfer",
    "visible_samples",
]
