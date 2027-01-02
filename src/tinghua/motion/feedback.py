"""Translate numerical failures into scoped work for the artist."""
from dataclasses import dataclass

import numpy as np

from tinghua.topology import NeedsDrawing

from .checks import CornerReport
from .contact_check import ContactReport
from .keyframes import SparsePlan
from .layers import Visibility
from .obstacles import GapReport
from .passage import DrawingRequest, PassageReport
from .views import ViewPlan


_ACTIONS = {
    "identity": "重新观察对应笔面，按本画风重组笔群",
    "turn": "核对前后动作和节奏，在区间内补画必要转折",
    "view": "查找同机位视觉原相，独立起形后再核对视角",
    "passage": "连同交互对象重新起形，画全遮挡下的结构和开口",
    "material": "复核材料条件与约束，可行性不足时重新观察形变",
    "ink": "对照实际源笔，复核笔面归属、切笔和遮挡",
}


class IdentityError(NeedsDrawing):
    def __init__(self, frame, reason):
        self.frame = frame
        super().__init__(reason)


class InfeasibleMaterial(ValueError):
    def __init__(self, frames):
        self.frames = frames
        super().__init__("mid-surface has no feasible normal or clearance")


@dataclass(frozen=True)
class Handoff:
    scope: str
    first: int
    last: int
    probe: int
    gate: str
    kind: str
    reason: str
    action: str


def feedback(report, scope, *, offset=0):
    """Return immutable tasks in shot time. Unknown evidence never means success.

    For correspondence and extension failures pass a DrawingRequest with an
    explicit kind. Material interval indices refer to their starting samples.
    """
    if not scope:
        raise ValueError("name the affected view or stroke group")
    kind = "material"
    if isinstance(report, IdentityError):
        rows = [DrawingRequest(-1, report.frame, report.frame, str(report), kind="identity")]
    elif isinstance(report, InfeasibleMaterial):
        rows = [DrawingRequest(-1, int(i), int(i), str(report)) for i in report.frames]
    elif isinstance(report, DrawingRequest):
        if not report.kind:
            raise ValueError("standalone drawing requests require a kind")
        rows = [report]
    elif isinstance(report, ViewPlan):
        rows = [d.request for d in report.decisions if d.request]
        kind = "view"
    elif isinstance(report, (PassageReport, Visibility, SparsePlan)):
        rows = report.requests
        kind = "ink" if isinstance(report, Visibility) else "passage"
    elif isinstance(report, (ContactReport, GapReport, CornerReport)):
        if isinstance(report, CornerReport):
            poses = np.unique(np.nonzero(report.values <= 0)[0])
            spans = {"orientation unresolved": np.flatnonzero(report.lower <= 0)}
        else:
            spans = {"between": report.between, "unresolved": report.unresolved}
            if isinstance(report, ContactReport):
                poses = report.intersections
                spans["skipped"] = report.skipped
            else:
                poses = np.flatnonzero(report.gap <= 0)
        rows = [DrawingRequest(-1, int(i), int(i), "invalid material pose") for i in poses]
        rows.extend(DrawingRequest(-1, int(i), int(i)+1, reason)
                    for reason, ids in spans.items() for i in ids)
    else:
        raise TypeError("unsupported motion report")
    tasks = []
    for r in rows:
        code = r.kind or kind
        if code not in _ACTIONS or r.last < r.first:
            raise ValueError("invalid drawing request")
        tasks.append(Handoff(scope, offset+r.first, offset+r.last, r.probe, r.gate,
                             code, r.reason, _ACTIONS[code]))
    return tuple(sorted(tasks, key=lambda item: item.first))
