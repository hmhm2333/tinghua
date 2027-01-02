"""Editable motion candidates. Optional numerical methods load only on request."""

from .checks import corner_check, fixed_crossings
from .contact_check import contact_check, piercing_edges
from .correction import observe, revise
from .material import MaterialTrack, solve_material, visible_samples
from .obstacles import SphereContact, SurfaceContact, sphere_check
from .passage import Crossing, DrawingRequest, PassageReport, moving_crossings, paper_distance, passage_check
from .skin import Band, Seam, Skin
from .source import GuideTake, SourceTake, linear, transfer
from .stroke import Attachment, StrokeMotion
from .surface import StrokeSurface

__all__ = [
    "Attachment",
    "Band",
    "Crossing",
    "DrawingRequest",
    "GuideTake",
    "MaterialTrack",
    "PassageReport",
    "Seam",
    "Skin",
    "SourceTake",
    "SphereContact",
    "StrokeMotion",
    "StrokeSurface",
    "SurfaceContact",
    "contact_check",
    "corner_check",
    "fixed_crossings",
    "linear",
    "moving_crossings",
    "observe",
    "paper_distance",
    "passage_check",
    "piercing_edges",
    "revise",
    "solve_material",
    "sphere_check",
    "transfer",
    "visible_samples",
]
