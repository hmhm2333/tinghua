# Paint, inspect and hand off

For an uncertain still or movement, inspect supplied sources, then search and view visual references in the host when allowed. Use `tinghua guide observation` for decisions about connected shapes, holds and new drawings.

For agent instructions, run `tinghua skill`. To export a portable copy to a new directory, run `tinghua skill --export ./skills/tinghua`.

Start on blank paper, borrow a gesture or write a function for this drawing alone. You choose the order. See `tinghua guide practice` for the Chinese study index and `tinghua guide studio` for local trials.

## Try a mark

For ordinary paper, run `tinghua demo flowers.th` and `tinghua review flowers.th mirror.png --mirror`. Use `tinghua agent --schema` for these sheets. For an editable action work, use `tinghua new-work study.th --design 300 180` or `tinghua new-work study.th --from-sheet flowers.th`. The latter starts a separate history. Use fresh output names throughout.

For studio materials, check `tinghua device --capabilities`. Rendering needs the atelier extra and a supported GPU (Windows NVIDIA OpenCL or experimental macOS Metal, pending hardware validation). `tinghua studies` lists brushes, materials and palettes. Try a material with `tinghua sample wet-oil paint.png` or a palette with `tinghua swatch monet light.png`.

For a soft edge that follows the fibres and responds to earlier moisture, try `tinghua sample wash-ink wash.png`. Compare the two papers in `tinghua guide wash-ink`. Choose `ink` when you want glaze or extra settling steps.

Here is a direct stroke on ink paper. What happens to the lifted tip if you change only the last pressure?

```python
from tinghua.painting import Painting
p = Painting("ink", 180, 96)
p.stroke("写", "#425146", [16,65,61,26,107,44,164,28], [1,5,2], [.25,.84,.16], id="arc")
p.save("arc.th", intent="Keep the lifted tip.")
```

## Look at a painting or borrow a gesture

`tinghua guide ink-study --export notes --code` writes a short reading and editable `gestures.py` to a new folder. To see two human originals as well, add `--references references` pointing to the unpacked pack root. Open `originals/SOURCES.md` for attribution. Omit `--code` for a reading without Python. Export is offline and needs no GPU.

For another pair of originals, replace `ink-study` with `graphite-study`, `silk-study`, `lingnan`, `monet`, `vangogh` or `vuillard`.

In `notes`, try `from gestures import build` and `build().preview("study.png")`. Read `sweep_only` to isolate the broad stroke. The functions are Tinghua exercises. The paintings alone cannot tell us the artists’ stroke order.

For several passes on a path, brush timing or carrying a gesture into the next drawing, see `tinghua guide passes`, `tinghua guide pace` or `tinghua guide continuity`. Each takes `--export study --code` without references.

## Revise or change hands

`tinghua review arc.th full.png` reads saved pixels without rendering. Compare the whole with `tinghua review arc.th detail.png --box 10 10 170 86 --mask 40 25 78 50 --mirror`. Both rectangles use original design coordinates.

See `tinghua work --schema`. Send one UTF-8 JSON request per call to `tinghua work arc.th` on stdin or with `--request request.json`. Read `{"op":"index"}` for intent, guards and `current`. Inspect `{"op":"actions","start":0,"count":100}`, paging if needed. Replace VERSION below with that same `current` and save as `request.json`.

```json
{"op":"preview","current":"VERSION","edits":[{"id":"arc","p":[0.25,0.84,0.48]}]}
```

Run `tinghua work arc.th --request request.json --only arc --output trial.png`. Inspect the tip, the whole image and `conflicts`. `--only` limits which source IDs may change. Paint can still spread to neighboring pixels.

To take out a stroke, try this on the same saved version in a separate preview. The inner `op` selects the operation on one source ID.

```json
{"op":"preview","current":"VERSION","edits":[{"op":"delete","id":"arc"}]}
```

If approved and free of conflicts, the host repeats the proposal with `op` set to `accept`, the returned `confirm` and the same scope. Replace `--output trial.png` with `--allow-accept`. If the brief or version changes, preview again. Reopen the saved work, check the result and hand over the .th with what to keep and what can change. Never run an unfamiliar drawing’s scripts.
