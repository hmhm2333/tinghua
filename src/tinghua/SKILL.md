---
name: tinghua
description: Use Tinghua (听画引擎) for original stroke painting, editing .th artwork, stroke replay or fully redrawn animation when the user requests Tinghua, says 用听画, or continues a Tinghua work.
---

# Tinghua · 听画

Use the installed Tinghua engine. After upgrading, refresh this text with `tinghua skill`. Run `tinghua` or `python -m tinghua` in the same environment as the drawing program. The engine and replay work offline. It does not install dependencies, choose a model, or authorize sharing work.

## Choose the task

- **New painting** — Start on blank stock. Choose what matters in the scene and how to see it before making the first marks. Use `tinghua guide start` for working examples. `tinghua guide practice` indexes studies, `tinghua studies` lists materials and brushes. Read only what helps this work. Borrow a technique, modify it, or write a temporary Python function.
- **Continue a work** — Preserve the original and inspect the current image and source strokes. For ordinary sheets use `tinghua agent --schema`. For action works use `tinghua work --schema`. Keep the original recipe and check replay on a copy. Preview the requested change, including affected overlaps and reflections. Respect the host's approval boundary before committing. Reopen the saved work and check it again.
- **Show the painting process** — Replay the surviving source marks in order with `tinghua desk work.th`. Use `tinghua guide pace` for stroke timing. This shows how a drawing is made.
- **Animate the subject** — Follow the complete-frame procedure below. If a stroke is still in progress, draw its visible part within the complete scene for that frame.

## Decide what to observe

For stills and animation, inspect supplied sources first. If unsure about pose, contact, viewpoint, occlusion, lighting or material, proactively search for visual evidence using the host's tools when permitted. Respect offline, source-only and privacy constraints. Use a generic public query without sending the artwork. Look at the actual image or a continuous passage around the event. Note the source, relevant view or time and what changed. Separate what was visible from inference. If access fails, say what remains uncertain and compare draft alternatives.

The artist decides intent, connected parts, temporary contacts, hidden construction and which view to draw. Use calculations for shared edges, holes, point-to-edge gaps, visibility, fill paths and material detail. Inspect at full size and in context. Revisit the reference or redraw the structure when the result is unclear. See `tinghua guide observation` for the Chinese workflow and runnable example.

## Make and check marks

Check `tinghua device --capabilities`, then render a real mark. Plain paper can use CPU. Studio media require a supported GPU and the atelier dependencies. Report a missing capability before changing materials. Use `tinghua guide studio` for editable trials.

Let style shape construction, edges, colour and order from the start. References guide observation. Do not trace sampled pixels, paste images, or substitute a finished image for engine strokes. Geometry and motion calculations may drive the pen. Render the artwork through Tinghua. Inspect the full image and important details while working. If you cannot view an image, report that limitation. Preserve the editable source alongside the result.

## Paint from a reference

Open the reference in the session that will draw the strokes. If another agent takes over, give it access to the approved image and the current work. A file path or a description alone cannot confirm visual access. If the image is missing, say what you can see and ask for the reference before claiming a visual study.

Choose the relationships that hold the picture together, such as the tilt of a figure against a doorway or where a foreground shape hides a distant one. Let the style guide which marks establish them. Keep the order, brush choice and number of strokes open.

At a useful stopping point, save a separate draft and open its actual image next to the reference. For a saved work, run `tinghua review draft.th check.png` with a fresh output name. Look at the whole composition and one area where the form turns or the material changes. If the same arc describes both a rounded mass and a hard edge, check whether that repetition belongs in the picture. Try changing direction, pressure or paint load where it helps.

Keep what works. Revise a passage or a brush function on a copy, then compare the result with the earlier draft. For two works with equal pixel dimensions and design aspect ratio, use `tinghua review draft.th pair.png --compare revision.th`. Open the resulting image. If a change loses an important relationship, return to the stronger draft or try another approach. Hand off the chosen editable work and its matching image.

## Redraw every animation frame

Choose key drawings and exposure by what viewers need to see. Inspect the preceding drawing before deciding the next short action, including the affected object. For supplied contours use `tinghua between keys.json` or `tinghua.inbetween.Take`. Optional `--match` uses the atelier dependencies for contour correspondence. Check both neighbors of flagged candidates. Hold the last chosen drawing if the action still reads. If an arc, expression or contact is lost, draw a key there and solve both sides again. A risk flag does not delete a frame. Freeze the chosen geometry and painter for offline redraw.

For observation-led work use `tinghua.sequence.propose(folder, draw_page, recipes, parent=prior, note=intent, focus=box)`. Supply only the next short take. Inspect full.png and detail.png with their neighboring frames before `accept(folder, token, observation)`. Keep rejected versions. Pass a zero-based start to replace a range in a new take. Use `read(folder)` for the chosen recipes and `verify_history(folders, log)` to compare the reviewed chain with the redraw log. Ruler and track measure author-specified landmarks, with no automatic pose choice.

For each output frame, render the complete scene from blank stock, including the background and any intentional hold. Reuse intent, poses, trajectories, paper seeds and brush functions. Reconsider contours, foreshortening, occlusion and highlights as the view changes. Split, retire or regroup strokes when the visible form changes. See `tinghua guide continuity`.

Interpolate motion parameters if useful. Never warp, patch, duplicate or interpolate completed images to supply frames. A model need not be invoked per frame. Define a repeatable `draw(i)` returning a fresh `Painting` or `(plain Canvas, strokes)` for each zero-based index. A small plain-paper test follows.

```python
from tinghua.brush import Stroke
from tinghua.frames import redraw
from tinghua.model import Canvas

def draw(i):
    c = Canvas(120, 80)
    mark = c.mark("reed", "bank", [60, 72, 54+i, 44, 39+3*i, 12],
                  [1, 3, .3], [.5, .85, .15], "dry")
    return c, [Stroke(mark, (45, 92, 77))]

redraw("frames", 8, draw)
redraw("frames", 8, draw, verify=True)
```

Use a fresh output directory. Run the same program with only the `verify=True` call to recheck existing frames. Keep each PNG as written, since verification checks exact bytes in the same environment. Keep the drawing program, settings, frame rate and `frames.tsv`. Verification redraws every frame and compares its source and pixels with the recorded outputs. Also inspect motion and transitions, then encode in order and check the decoded frame count and timing. Matching digests alone cannot establish artistic quality or prove how the source was authored.
