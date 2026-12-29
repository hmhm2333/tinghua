# Portable work and score

Format 10 is an opt-in [action work](ACTION_WORK.md). Its immutable paper block identifies the recipe. Its manifest stores the document, paper, snapshot, parent, pages of at most 256 action keys, settings and RGB tiles. The settings hold the selected tick, intent text and protection baselines. Readers can export stored pixels without a renderer. Continuing recomputes ordered actions and requires identical RGB. The material field itself is not serialized. Earlier recipes retain their readers and writers. The following sheet contract applies to the earlier formats.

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

Use unique stroke IDs. IDs and owner names have 1–64 letters, digits, underscores, dots or hyphens, excluding a single or double dot. Design coordinates run from the upper left to the inclusive design width and height, x right and y down. The default extent is 480 × 360. A path contains 2–32 coordinate pairs with consecutive points at least 0.5 units apart. Half-width w ranges from 0.1 to 14 on plain paper or 0.1 to 144 on material paper, pressure p from 0.015 to 1. Each is a scalar or a sequence of 1–32 values spanning the path. Plain brushes are ink, side, dry and lift. Lift reveals the ground. There is no fixed stroke count or edit count. Supply finite iterables in Python. The CLI reads at most 8 MiB per score or request. Split larger changes across confirmed batches or use Python. Memory and the 64 MiB uncompressed block limit still apply, including to each version manifest. Editors older than 0.1.0a3 may reject works with more than 2,048 strokes.

A preview replaces the proposed order in memory. Propose the entire desired drawing. To change one stroke, replace its entry in place. A later preview invalidates the earlier one. A stale caller must reload and reconsider the edit. A confirmation is an integrity check on an observed proposal, not authorization or a digital signature.

## Paper and pixel coordinates

Use `Canvas(width, height, pixels=(W, H))` and its `mark` factory for custom designs. Design sides are positive integers up to 1,000,000. A raster is bounded to 32,768 per edge and 33,554,432 total pixels before allocation. Large textured work needs additional memory. With no raster specified each side defaults to twice the design side.

Scale = min(W / width, H / height). The pixel location of (x, y) is (offsetX + scale × x, offsetY + scale × y), with offsets centering the paper. Stroke radii scale uniformly. Unused margins are white. Paper grain is evaluated on the output pixel grid, so different resolutions can reveal different texture. Stored RGB is authoritative for exact display. `saved.raster(path, snapshot)` returns the snapshot, canvas and RGB in one read transaction.

## Material papers

Select a substrate when creating a work, e.g. `tinghua new charcoal.th --paper graphite` or `Canvas(480, 360, paper="oil", ground=(16, 45, 50))`. Only oil accepts a custom RGB ground. The default remains plain. The index reports material paper, compatible pens, max_half_width and any chosen ground. Each substrate accepts ink, side, dry and lift.

| Paper | Additional pens | State replayed in paint order |
| --- | --- | --- |
| graphite | hb, coal, rub | Powder mass and tint. Rub redistributes existing powder. Lift extracts it. |
| xuan | wash, split | Shared water and pigment reserves, local drying measured in active strokes, wet edges and optical density. |
| oil | blade, hog | Film height, carried pigment, pressure and a fixed light from the upper left. |

Two optional fields accompany rgb and opacity, outside mark. Use the same fields in flat agent edits. Omitted fields on an edit keep their previous values.

- `angle` is a list of up to 32 radians in [−1000,1000], measured clockwise from the horizontal. Values interpolate along the stroke without automatic wrapping. Empty means −0.64. Round tools retain orientation without changing their footprint.
- `charge` is a number in [0,1] for paint tools on xuan and oil. Null resets to implicit behavior. On xuan, the first brush starts full. An explicit value resets the shared reserve, including after a change of owner or color. On oil each stroke starts at its brush default unless given a charge. Zero can scrape and transport previous paint. Opacity zero skips the stroke entirely.

For example, a new oil score can contain this stroke.

```json
[{"mark":{"id":"rim","owner":"cup","xy":[70,50,150,60],"w":12,"p":[0.35,0.92],"pen":"blade"},"rgb":[245,184,42],"charge":0.8,"angle":[0.7,1.4]}]
```

The material path computes contact on OpenCL when selected, or NumPy on CPU. NumPy handles deposition, transport and lighting. Material edits replay the full score. Select a smaller raster for fast studies. The final RGB tiles remain available to the current read-only export command without a renderer. The editor checks the recipe and rerendered pixels on open. Neither saved RGB nor another project's scripts supply missing material state.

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

### Stages and painter feedback

The CLI desk stages top additions by default. Python hosts use `Live(path, continuous=True)` with batch size one. Call `live.call("next", frame=live.frame)` for an automatic step or supply `fraction=.37` to place a stop at 37% of the current stroke's travel. Stops increase strictly in (0, 1]. A subsequent automatic pull rejoins the distance grid. For a controlled sequence end at 1. Frame count does not set pigment load or drying time. While `in_stroke` is true, `done` excludes the unfinished edit. Corrections, transfer presses, legacy non-studio material edits and batched edits are atomic and reject fractional pulls.

Plain Sheet and simple plain Work (recipes 1 and 2) keep the original path and pressure. `until` is a top-level paint field. A stop splits the last sampled span and interpolates width and pressure there. All studio recipes (6–21, including rotated legacy graphite at 7) apply earlier corrections together and stage the trailing top additions. They use `params.until` and deposit complete contact segments, at least one. Nearby fractions can look identical. All previews start from the same committed substrate. Saving a partial keeps its full source and cutoff. A saved stop replays in one step. Do not remove the cutoff unless you want the tail painted. Older hosts may reject these fields.

`live.call("replay", frame=live.frame)` plays a supported saved work from its blank ground. This shows surviving strokes in order, without replaying the sequence of edits. `pause`, `resume` and `discard` control viewing. Saving during read-only replay is disabled. Live proposals can be accepted when paused or finished. No intermediate revisions are written.

Ink (6) accepts optional `params.water` (0–1, independent of `load.depth`) and `params.settle` (integer 0–256 GPU evolution steps after a complete stroke). A positive water load permits zero depth for clear water. Omitted water preserves the original brush-specific rule. Explicit zero supplies no new water. Wet paper can still affect the mark. An interrupted contact does not run its final settle steps. These are material steps, independent of wall-clock time.

Fibre wash (21) shares the ink path, cutoff and [brush names](src/tinghua/guides/INK.md). It accepts `water` in [0, 1] and opaque pigment only. It resolves the pigment to sRGB8 before deposition and rounds depth and water to thousandths. Each stroke spreads its own load over the current paper and leaves moisture for later strokes. There is no `settle`, timer or cross-frame simulation. Its player returns a full rectangle and has no checkpoint API.

For a host that already owns an RGB display, `tinghua.atelier.ink.Player(actions, canvas)` returns replacement rectangles `(left, top, width, height, rgb_bytes)` from `advance(fraction)`. Use `prime(count)` once on a fresh player if that prefix is already displayed. `checkpoint()` between completed strokes retains linear RGB, residual water and the cumulative evolution step in host memory (16 bytes/pixel plus the source prefix). Restore the matching display separately, then use `restore(checkpoint)` on the same canvas and prefix. A changed earlier contact invalidates this snapshot. Replay from an earlier valid boundary or the original ground. `close()` releases the session. Snapshots are optional and never written to the work.

An optional read-only request to `tinghua work` is `{"op":"observe","box":[2,2,40,32],"points":[[12,10]],"limit":8}`. Coordinates are in displayed design units. The box selects a crop and points are independent, half-open samples. The default candidate limit is 12, maximum 64 per query area. At most 32 points. Pass `--output` for a new crop. The response includes RGB samples and candidate IDs ordered from topmost, including potentially obscured contacts. The current and snapshot values identify the saved work. Trial observations in Python also report the changed pixels and bounds. See `tinghua guide studio`.

`--stream-painter FILE` starts one trusted Python process per prompt. Use one UTF-8 JSON object per line on stdin and stdout. Each observation adds an opaque `frame` to the standard painter request. Echo it verbatim. Send `frame`, `edits`, `note` (string), and `done` (boolean), then flush stdout. Use stderr for diagnostics. Each response is limited to 8 MiB before its line ending. Only a final response may have no edits. The host reads proposals only. The painter must never save the work.

A nonfinal reply may also request `"next_context":"image"`. That next observation carries frame, text, current, canvas, count, conflicts, context and the displayed PNG, omitting source lists. It applies once. The first request and replies without this option use full context.

After a nonfinal batch, wait for a fresh observation. By default it includes the displayed PNG and current source strokes, including hidden ones. The saved version token can stay the same across many observations. A new instruction ends the previous process and starts from the acknowledged frame. A paused prefix is a valid starting point. Cancellation cannot retract data already sent elsewhere. An error leaves the last displayed draft available. The caller chooses whether to accept it.

## Persisted document

A .th file is SQLite with application ID 0x54485732. All rendering backends share the same file and replay checks. Device choice is local. The editor retains version 7 for the original 480 × 360 design at 960 × 720. Other plain canvases use version 8. Material works use version 9 with kind material, recipe 1, paper name and optional oil ground. Readers through 0.2.0a3 cannot open version 9. Their paper block adds design [width,height] to canvas [W,H], kind and brush revision. These dimensions stay fixed throughout a work. Save a closed database as one file. Use a local filesystem supporting SQLite locking, same-directory publication and, on POSIX systems, hard links. Do not sync a live database.

- document identifies one work and paper. head selects a position in history. Each accepted state, including undo and redo, advances a revision counter. A snapshot number identifies artwork independently of that counter.
- revisions records a parent and a manifest per snapshot. Undo and redo move the head. A new edit after undo replaces the forward path and retains old snapshots. A new copy contains only the confirmed local rendering and its source as the new root.
- blocks stores content-addressed paper, manifests, marks, loads and RGB tiles. The key covers the block kind, a zero byte and uncompressed bytes. Each colour stroke references a load containing unpremultiplied sRGB and opacity. Tiles are 96 × 80 RGB in row-major order, shortened at the right and bottom edges. Version 7 has exactly 90 full tiles. PNG encoding is independent of these pixels.
- Files are for trusted local exchange. A block digest checks consistency, not origin. A saved view verifies referenced data within its scope. The editor also rerenders and requires an exact RGB match. The caller must review any different rendering before saving a separate copy. Unsupported brush revisions cannot be silently reinterpreted.

## Older snapshots

The read-only commands use SQLite and zlib without loading NumPy. Use history to identify the selected snapshot and inspect availability. A digest-only legacy version cannot produce an image. Pick approximates the envelope of the specified polyline and width curve. It does not infer final visibility, exact brush pressure, stroke texture, object membership or animation pose. Timed and surface snapshots are rejected for picking. An unrecognized format fails closed. No implicit legacy conversion is performed.

## Explicit material contacts

An action work stores the ordered actions, design and recipe together. Recipes 6–19 keep the previous material replay numbers. Recipe 7 uses landscape coordinates rotated left for display. Recipe 20 uses upright graphite. Recipe 21 (`wash-ink`) requires a reader with fibre wash support. All other material strokes are in the displayed design orientation. Each material design unit spans two pixels. Both registered transfer faces have their own local coordinates. Contact records carry an independent seed, so changing a label need not change the sampled path. A transfer action uses `share`. See [the material guide](ATELIER.md) for the authoring API.

Use `tinghua work` for format 10 and `tinghua agent` for sheets (7–9). For format 10, see [actions, preview and host approval](ACTION_WORK.md). The CLI accepts explicit JSON action arrays. It never infers material parameters from a source label.
