# Editable action works · tinghua/2

See [material painting](ATELIER.md) for the optional Windows OpenCL tools.
The default package contains brushes and gestures. Use `tinghua guide start` for a short example. Each preset is optional.
Use `tinghua new-work copy.th --from-sheet original.th` to turn a sheet
into an action work. The original keeps its history.

## Try a new painting

```sh
tinghua new-work wash.th --paper xuan --design 160 120 --pixels 480 360
tinghua work --schema
tinghua work wash.th --request proposal.json --output try.png
```

Put the returned version in the current field of proposal.json.

```json
{"op":"preview","current":"REPLACE_WITH_CURRENT","actions":[
 {"kind":"wet","id":"water","box":[22,10,90,95],"water":0.8},
 {"kind":"paint","id":"line","owner":"branch","pen":"ink","tool":"reed",
  "xy":[10,80,60,30,148,92],"w":11,"p":0.6,"rgb":[35,68,119]}
]}
```

Review the actual PNG and conflicts. Change op to accept and add the exact
confirm value. Run `tinghua work wash.th --request proposal.json --allow-accept`.
Only the host grants saving. It should never forward flags from untrusted data.
To continue, send `{"op":"index"}`, `{"op":"actions","start":0,"count":100}`
or `{"op":"view"}` via stdin. A preview with edits instead of actions accepts
a list of patches by id, additions with op add plus before/after or top true,
and removals with op delete. An optional operation id on accept enables replay
of a matching receipt. A new host reads the latest version before editing.

Use --only ID repeatedly to restrict editable sources. Use --controls only
for authorized protection changes. Example protection is
`{"protect":{"petal":{"source":"line"},"light":{"box":[0,0,50,40]}}}`.
Source and final appearance are independent. once, update and release each take
a list of guard names. A one-time exception keeps the old target for later.
Any unresolved conflict blocks saving. An image preview is never proof of human review.

## Python

```python
from tinghua.work import Work
w = Work.open("wash.th")
earlier = w.at(0)
trial = w.preview(w.actions + [dict(kind="blot", id="lift", tool="reed", amount=.2)])
if not trial.conflicts:
    w.accept(trial)
```

Replay runs locally from ordered data. Reject a trial with w.reject(trial).
Use w.undo() or w.redo() to move through accepted versions. A new acceptance
after undo starts a new branch. w.at(snapshot) reads a previous state.
The file contains no executable painter. Use TINGHUA_DEVICE=gpu for strict
OpenCL or cpu for the explicitly selected reference path.

## Materials and reuse

Recipe 1 retains the sheet renderer. Recipe 2 selects the medium through
--paper. Graphite supports hb, coal, rub and lift with travel-dependent pickup.
Xuan supports wash, split and wet regions. A wet action has a rectangular box
in design units and a water fraction. Add follow and origin [x,y] to displace
the region by a preceding paint action's first point. Oil supports blade and
hog, pressure, directional angle in radians and pickup from earlier paint.
Xuan and oil track each tool by identifier independently of owner. A dip or
blot action takes id, tool and amount in [0,1]. A charge on paint reloads it.
Recipe 3 on xuan uses silk. A wet action may seal a rectangle with seal true.
The first point determines the allowed region. Paint mode glaze layers dye.
Mode mix needs second (RGB) and ratio (second dye fraction). Optical density
is a three-channel approximation. Reopening replays actions in order.

Use `tinghua.studies.brushes` for ordinary editable stroke iterators.
Use `tinghua.actions.paint(stroke)` to create individual paint actions.
When explicitly requested, `tinghua.methods.save(w, "leaf.json", title="leaf", ids=["line"])`
saves a selected, self-contained sequence to a fresh file. Use
`tinghua.methods.load(w, "leaf.json")` to obtain actions for the same design,
paper and recipe. Review and resolve id collisions before use. No directory
scan, automatic registration, prompt storage in methods or automatic publishing.
Use `w.backup("copy.th")` for a full backup with history and protection.

## Timing and surfaces

An integer tick is 1/192 second. Only explicit tick changes advance motion.
Optional show [start,end] exposes a paint action over a half-open interval.
Separate sets of strokes can replace an entire frame. For local motion use
the following additional actions with the example line above.

```json
[
 {"kind":"sway","id":"wind","lanes":[{"pivot":[10,80],"targets":["line"],"tips":{"line":[148,92]}}]},
 {"kind":"kick","id":"tap","field":"wind","at":8,"lane":0,"dv":-0.47}
]
```

Each lane can set initial q (radians) and v (radians/second). Without tips
the entire named stroke rotates. A recorded tip requires the same last
control point. The support can start at an explicit start tick and merge
at a chosen tick by sharing its mean position and velocity. A missing target
or late kick needs a new decision. This fixed-coefficient local model supports
1–32 lanes, 4096 events and 100000 elapsed ticks per field. Replaying motion
from the start is deterministic. Drawing, pausing and reloading add no time.

For plain paper, add a panel with id, box and side (front or back).
Give each attached paint a panel id and side. Its coordinates are local to
the box. Showing the back reverses x. Two equal-size panels can be registered
with a seam (left and right panel ids, gap in design units). A press names
its seam and one preceding source paint, reach and ratio. While joined and
within reach, this creates a mirrored impression using the source opacity
times ratio. An unseam names its seam and ends future contact. Removing a
source requires explicitly resolving its press. No pigment mass simulation,
automatic collision, perspective or clipping of brush fringes. These are
registered actions on a flat canvas. Use `tinghua.surfaces.locate(w.info["surface"], x, y)`
and `across(surface, seam, panel, y)` to inspect overlaps and seam crossings.

## Host responsibilities

The CLI is stateless between calls. A preview proof binds the content, source
version and authority. The host must retain only the active proposal for
approval and discard old proofs after a change of mind. Saving a different
version invalidates prior proofs. A repeated operation id requires the identical
accept request and authority. An unchanged proposal cannot reserve an id.
Use a guard such as `{"outside":[20,10,80,70]}` to protect all pixels outside
a design rectangle. A source-only grant cannot change time, intent or guards.
Use `tinghua desk wash.th` for the local desk. A trusted painter receives
actions, tick and guards in addition to the displayed PNG. Send ordered edits
back. Linked anchor and water changes play together. The desk generates no
free-form drawing unless a painter is attached.

## Material studies

Choose `tinghua new-work sample.th --atelier ink --design 400 300` to
start a blank sheet, then open it with `tinghua desk sample.th`. Material
works take explicit contact actions, with the pigment and pressure on each
stroke. The CLI accepts action arrays, never Python or archived score text.
For the Python entry point see [Painting](ATELIER.md).

For your own score, use `tinghua new-work trial.th --paper xuan --recipe 4
--design 140 100 --score trial.json` with an ordered array of actions.
Recipe 4 on xuan integrates dry and split contacts along the path. Other
inks use a coverage field with local spread. The optional paint field
`depth` is a relative optical load in [0, 100], default 1.5, scaled by
opacity. A zero result skips the action. Charge controls the tool supply.
Recipe 4 on oil uses woven stock and relief lighting. On graphite it uses
warm paper and tooth. Both use ordinary paint fields without depth.

On xuan, recipe 5 selects warm silk. The following complete score defines
a closed, even-odd sizing boundary and a wash restricted to that boundary.

```json
[
  {"kind":"size","id":"edge","xy":[10,10,130,10,10,90,10,10]},
  {"kind":"paint","id":"a","owner":"me","pen":"wash","within":"edge",
   "xy":[12,48,125,48],"w":[18],"p":[1],"rgb":[170,38,26],"depth":1.2}
]
```

Repeat the first point to close the path. An explicit `within` must
reference an earlier size action. Unrestricted strokes can cross the line.
Recipe 3 retains its own rectangular seals and mixture fields. They cannot
be combined with path sizing. GPU execution still uses host preparation,
path rasterization and some intermediate transfers. Set `TINGHUA_DEVICE=gpu`
to require OpenCL or `cpu` for the reference path.
