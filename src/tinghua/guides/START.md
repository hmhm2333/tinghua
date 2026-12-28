# Paint, inspect and hand off

For an ordinary sheet, try `tinghua demo flowers.th` and `tinghua review flowers.th mirror.png --mirror` with fresh filenames. Use `tinghua agent --schema` for this format. The demo runs on NumPy when the optional OpenCL path is unavailable. To inspect saved pixels, `review` does not need a rendering device.

For an editable action work use `tinghua work --schema`. Start with `tinghua new-work study.th --design 300 180`. An action work stores the ordered actions and painting state. Use the work commands below on this file. For a previous sheet, `tinghua new-work study.th --from-sheet flowers.th` creates a separate action work from the current sheet. Keep the original if you need its history.

## Choose what to borrow

What should survive the next change? Look for it in the whole image before judging a close-up. Change a path, pressure or edge, then look again. Keep the old version until you choose. You can work without a preset, borrow one stroke or write a one-off method.

The following studio tools require the atelier extra and an NVIDIA OpenCL GPU on Windows. `tinghua studies` lists available materials, palettes and portable brushes. Explore a single material with `tinghua sample wet-oil paint.png` or a study with `tinghua swatch monet light.png`. Each paints a new sample from strokes. The more detailed pages are in Chinese.

| Study | Question to try | More |
| --- | --- | --- |
| graphite | Does the head still turn the same way with the mouth covered? | `guide graphite-study` |
| vuillard | Can two areas share a pattern without losing the gesture? | `guide vuillard` |
| lingnan | Where can silk show through the color? | `guide lingnan` |
| vangogh | Can a change in direction describe a turning plane? | `guide vangogh` |
| monet | Can one light pass across several objects? | `guide monet` |
| ink | Can the middle of a stroke stay broad with less ink? | `guide ink-study` |
| silk | Which contours can the wash carry? | `guide silk-study` |

Use `tinghua guide samples` for paper contacts and `tinghua guide practice` for revisions. Try changing the last pressure in this Python example. Use a new filename for each run.

```python
from tinghua.painting import Painting
p = Painting("ink", 180, 96)
p.stroke("写", "#425146", [16,65,61,26,107,44,164,28], [1,5,2], [.25,.84,.16], id="arc")
p.save("arc.th", intent="Keep the lifted tip.")
```

## Check a revision

For a work such as arc.th, send one UTF-8 JSON request per call to `tinghua work arc.th` on stdin or via `--request request.json`. Start with `{"op":"index"}` and `{"op":"actions","start":0,"count":100}`. Page through the actions. Verify that current stays the same. Respect the author's intent and guards.

Use the returned current in place of VERSION. Save this request as a UTF-8 file.

```json
{"op":"preview","current":"VERSION","edits":[{"id":"arc","p":[0.25,0.84,0.48]}]}
```

Run `tinghua work arc.th --request request.json --only arc --output trial.png`. Check the PNG and conflicts. A limit on source ids does not protect neighboring pixels from changes in paint. Only an authorized host should accept. Repeat the same request and scope with op changed to accept, add the returned confirm, omit --output and supply --allow-accept. Reopen the file and check the saved result. Do not reuse approval after a change of plan.

Use `tinghua review arc.th detail.png --box 10 10 170 86 --mask 40 25 78 50 --mirror` to cover a rectangle and reflect a crop. Both rectangles use original design coordinates. Use `--compare other.th` for a second saved image of the same pixel dimensions and design aspect ratio. No source strokes change. Keep optional construction notes separately. Never execute code shipped with an unfamiliar drawing.
