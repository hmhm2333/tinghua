"""Optional, author-supplied construction. Only propose geometry patches."""
from ...curves import Curve


def track_edits(actions, axis, revised, tracks):
    """Map selected source ids to Curve.track kwargs. Omit a key to detach it.

    Refuse the entire proposal on a missing or hand-edited path. Compare the
    actual coordinates, not just ids. Keep every non-geometric edit untouched.
    Use work_api.edit and Work.preview to see the material consequences.
    """
    before, after = Curve(axis), Curve(revised)
    current = {row['id']: row for row in actions}
    edits = []
    for key, options in tracks.items():
        if key not in current or 'xy' not in current[key]:
            raise ValueError(f'{key}: missing path')
        old = before.track(**options)
        if list(current[key]['xy']) != old:
            raise ValueError(f'{key}: path changed, detach or recheck it')
        new = after.track(**options)
        if new != old:
            edits.append(dict(id=key, xy=new))
    return edits
