# Portable work and score

## Editing data

The JSON score is an array in paint order. Each item contains a mark, three sRGB bytes and optional opacity in [0, 1]. No expressions or scripts are executed. An empty list means blank paper.

~~~json
[
  {
    "mark": {"id":"sprig","owner":"leaves","xy":[126,180,165,135,187,112],"w":[1,6,0.3],"p":[0.4,0.95,0.2],"pen":"dry"},
    "rgb": [35,104,76],
    "opacity": 0.85
  }
]
~~~

Use unique stroke IDs. IDs and owner names have 1–64 letters, digits, underscores, dots or hyphens, excluding a single or double dot. Design coordinates run from the upper left to the inclusive design width and height, x right and y down. The default extent is 480 × 360. A path contains 2–32 coordinate pairs with consecutive points at least 0.5 units apart. Half-width w ranges from 0.1 to 14, pressure p from 0.015 to 1. Each is a scalar or a sequence of 1–32 values spanning the path. Brushes are ink, side, dry and lift. Lift moves the paper toward white. There is no fixed stroke count or edit count. Supply finite iterables in Python. The CLI reads at most 8 MiB per score or request. Split larger changes across confirmed batches or use Python. Memory and the 64 MiB uncompressed block limit still apply, including to each version manifest. Editors older than 0.1.0a3 may reject works with more than 2,048 strokes.

A preview replaces the proposed order in memory. Propose the entire desired drawing. To change one stroke, replace its entry in place. A later preview invalidates the earlier one. A stale caller must reload and reconsider the edit. A confirmation is an integrity check on an observed proposal, not authorization or a digital signature.

## Paper and pixel coordinates

Use `Canvas(width, height, pixels=(W, H))` and its `mark` factory for custom designs. Design sides are positive integers up to 1,000,000. A raster is bounded to 32,768 per edge and 33,554,432 total pixels before allocation. Large textured work needs additional memory. With no raster specified each side defaults to twice the design side.

Scale = min(W / width, H / height). The pixel location of (x, y) is (offsetX + scale × x, offsetY + scale × y), with offsets centering the paper. Stroke radii scale uniformly. Unused margins are white. Paper grain is evaluated on the output pixel grid, so different resolutions can reveal different texture. Stored RGB is authoritative for exact display. `saved.raster(path, snapshot)` returns the snapshot, canvas and RGB in one read transaction.

## Agent protocol v1

Use full option names with the agent subcommand. Successful tool calls write one JSON object to stdout and exit 0. Failure writes one JSON error to stderr and leaves stdout empty. Request errors exit 1. Invalid command-line options exit 2 with the error type UsageError. Help is plain text.

Invoke `tinghua agent WORK` once per JSON object or use `tinghua.agent.handle(work, request)`. The host chooses the local file and can forward the `tools()` schemas. Only enable `allow_accept=True` on a trusted approval path. Never pass a guest's arguments as host flags. The API is for local files and does not authenticate callers. Give untrusted guests only a copy or a separately scoped excerpt. Group requests filter responses, not permissions.

| op | Request fields | Result |
| --- | --- | --- |
| index | none | current revision, snapshot, canvas mapping, stroke count, groups with centerline boxes |
| strokes | groups, a nonempty array of group names | ordered flat stroke records and zero-based paint positions |
| view | optional box and text | current image digest and crop, optional character samples and PNG |
| preview | current, edits, optional box and text | independent trial, confirm value, changed IDs, pixel count and bounds, trial view |
| accept | original current, edits and confirm | committed state only when enabled by the host |

All calls return protocol `tinghua/1` and the observed state on success. Errors identify the failure. API failures raise exceptions. The CLI returns a nonzero status and writes error and message to stderr for a failed request. Keep the same revision across related reads. Start over on conflict. The caller supplies only data. The CLI accepts at most 8 MiB per call.

- `box` is [left, top, right, bottom] in design units. It crops only the returned view. Pixel bounds are half open, in output pixels. A preview's difference covers the whole drawing. Empty differences have a null pixel_box. Compare a view and preview with the same box to judge occlusion.
- For visual tools the host supplies a fresh PNG path via output or `--output`. Without a destination the default is a sampled character grid, up to 88 columns by 50 rows. Use `text` to override this. Each grid has its own RGB palette. Read its colors rather than comparing symbols across views.
- Within edits use unique IDs. Default `edit` changes only supplied stroke fields in place. Supply all paint fields to repaint while keeping a slot. `delete` takes only op and id. `add` requires id, owner, xy, rgb and exactly one of `before` (existing ID), `after` (existing ID) or `top: true` (paint over all). The batch runs in order. An invalid row rejects the whole batch. Each preview starts from the accepted work and creates no saved revision.
- The proof binds the observed revision, canvas, original pixels, edits, final score and rendered pixels. Keep the original edits locally for acceptance. A change in request values, rendering or work invalidates confirmation. To reject, discard it. Multiple candidate previews can be compared before accepting one. After any save, undo or redo, obtain a fresh revision.

Example requests for a demo work. Replace CURRENT with the token observed from index. An insert can be placed behind a foreground stroke without deleting it.

~~~json
{"op":"view","box":[125,185,350,300],"text":true}
~~~

~~~json
{"op":"preview","current":"CURRENT","edits":[{"op":"add","id":"glint","owner":"handle","xy":[320,210,325,214,329,219],"w":[0.3,1.5,0.2],"rgb":[165,219,238],"before":"still-53"}]}
~~~

### Inspection and replay

The index, strokes, view and score operations read saved data without repainting. Each new load checks the selected history, source records and saved RGB blocks. Python hosts can use `with tinghua.agent.session(work) as call` for repeated calls in one thread. The session keeps one SQLite reader open and checks its data version on each request. A commit invalidates the loaded snapshot. Host write permission still defaults to false on each call.

Before trial or acceptance the agent checks exact replay of the base. A process can reuse the last successful check only for an equal immutable drawing, including canvas, ordered strokes and RGB. For local revisions the renderer rebuilds the affected region from white with all intersecting strokes in paint order, using the original paper coordinates. Reordering existing strokes triggers full replay. Confirmation and change reporting still describe the entire work, even when the requested view is a crop.

## Live drawing

`tinghua.realtime.Live(path, batch=1)` opens an editable work. Use one serial writer. Read `live.state()` for the current revision and frame token. Render `live.visible.rgb` at `live.visible.canvas.pixels` or call `live.visible.export(new_png)`. Send actions with `live.call(op, frame=shown["frame"], ...)`. Every action returns metadata with a new token.

- From idle, start with `start` and the accepted `current` plus v1 `edits`. The full plan is checked before its first visible step. While playing, request `next` only after displaying the previous frame. Keep at most one step in flight.
- Use `pause` with the last displayed token. A pending unseen step is rolled back. Use `resume` to continue. A paused or completed draft can be kept with `accept`. The stored revision must still match and the final draft must match the visible pixels. Only acceptance and explicit history movement write the work.
- `say` with `text` replaces the remaining plan at the displayed frame. A host can pass `live.request()` to a painter and call `reply` with the waiting frame token, `edits` and a text `note`. A superseded reply fails. `discard` drops all unaccepted changes. `reload` drops the draft and rereads the file. Use `undo` and `redo` only in idle.

The optional desk launches a trusted Python file per instruction. Standard input is a UTF-8 JSON object with `text`, `current`, `canvas`, ordered flat `strokes` and `png` (base64 without a prefix). Return one UTF-8 JSON object with `note` and a nonempty v1 `edits` array on stdout, at most 8 MiB. On failure exit nonzero and give a short, non-sensitive reason on stderr. Treat the program as local code with the user's permissions. Return proposals only. Cancellation invalidates the reply and terminates the local worker. It cannot retract data already sent to another service.

## Persisted document

A .th file is SQLite with application ID 0x54485732. Both rendering backends share the same file and replay checks. Device choice is local. The editor retains version 7 for the original 480 × 360 design at 960 × 720. Other canvases use version 8. Their paper block adds design [width,height] to canvas [W,H], kind and brush revision. These dimensions stay fixed throughout a work. Save a closed database as one file. Use a local filesystem supporting SQLite locking, same-directory publication and, on POSIX systems, hard links. Do not sync a live database.

- document identifies one work and paper. head selects a position in history. Each accepted state, including undo and redo, advances a revision counter. A snapshot number identifies artwork independently of that counter.
- revisions records a parent and a manifest per snapshot. Undo and redo move the head. A new edit after undo replaces the forward path and retains old snapshots. A new copy contains only the confirmed local rendering and its source as the new root.
- blocks stores content-addressed paper, manifests, marks, loads and RGB tiles. The key covers the block kind, a zero byte and uncompressed bytes. Each colour stroke references a load containing unpremultiplied sRGB and opacity. Tiles are 96 × 80 RGB in row-major order, shortened at the right and bottom edges. Version 7 has exactly 90 full tiles. PNG encoding is independent of these pixels.
- Files are for trusted local exchange. A block digest checks consistency, not origin. A saved view verifies referenced data within its scope. The editor also rerenders and requires an exact RGB match. The caller must review any different rendering before saving a separate copy. Unsupported brush revisions cannot be silently reinterpreted.

## Older snapshots

The read-only commands use SQLite and zlib without loading NumPy. Use history to identify the selected snapshot and inspect availability. A digest-only legacy version cannot produce an image. Pick approximates the envelope of the specified polyline and width curve. It does not infer final visibility, exact brush pressure, stroke texture, object membership or animation pose. Timed and surface snapshots are rejected for picking. An unrecognized format fails closed. No implicit legacy conversion is performed.
