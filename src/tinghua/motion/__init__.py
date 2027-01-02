"""Editable motion candidates. Optional numerical methods load only on request."""

from .checks import corner_check, fixed_crossings
from .contact_check import contact_check, piercing_edges
from .correction import observe, revise
from .feedback import Handoff, IdentityError, InfeasibleMaterial, feedback
from .keyframes import SparsePlan, Transition, assess_sparse, interpolate_keys, reduce_keys, replaceable
from .layers import Visibility, layer_plan, section_distance, visibility
from .material import MaterialTrack, solve_material, visible_samples
from .obstacles import SphereContact, SurfaceContact, sphere_check
from .partition import split_strokes
from .passage import Crossing, DrawingRequest, PassageReport, moving_crossings, paper_distance, passage_check
from .skin import Band, Seam, Skin
from .source import GuideTake, SourceTake, linear, transfer
from .stroke import Attachment, StrokeMotion
from .surface import StrokeSurface
from .views import ViewDecision, ViewPlan, route_views

__all__ = [
    "Handoff",
    "IdentityError",
    "InfeasibleMaterial",
    "replaceable",
    "SparsePlan",
    "Transition",
    "assess_sparse",
    "feedback",
    "interpolate_keys",
    "reduce_keys",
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
    "ViewDecision",
    "ViewPlan",
    "Visibility",
    "contact_check",
    "corner_check",
    "fixed_crossings",
    "layer_plan",
    "linear",
    "moving_crossings",
    "observe",
    "paper_distance",
    "passage_check",
    "piercing_edges",
    "revise",
    "route_views",
    "section_distance",
    "solve_material",
    "sphere_check",
    "split_strokes",
    "transfer",
    "visibility",
    "visible_samples",
]
