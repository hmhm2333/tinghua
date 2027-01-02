---
name: tinghua
description: Use Tinghua (听画引擎) for original stroke painting, editing .th artwork, stroke replay or fully redrawn animation when the user requests Tinghua, says 用听画, or continues a Tinghua work.
---

# Tinghua · 听画

Use the installed Tinghua engine. After upgrading, refresh this text with `tinghua skill`. Run `tinghua` or `python -m tinghua` in the same environment as the drawing program. The engine and replay work offline. It does not install dependencies, choose a model, or authorize sharing work.

## Carry approved effects across revisions

- **Recover the references.** When revising or handing off a work, check its own notes (such as `创作原则.md`) up to the work root and read the latest feedback. Open the relevant images or clips and locate their source strokes. The best reference for timing may be several drafts older than the one for shape. Say which evidence is missing.
- **Name the change.** Briefly state what to keep, what to fix and where to look. Distinguish the user's observation from Astra's proposed remedy. If a turn feels rushed, try a longer pause without losing the approved turn.
- **Trace the impact.** Preserve exact marks when requested, including order and necessary paper history. For a visual effect, identify the visible relationship and allow fresh marks. Check where shared brushes, seeds, occlusion, inbetweens or timing may affect other approved passages. Keep deliberate departures as separate trials.
- **Check early.** As soon as the rough drawing reads, check the effect most at risk. After the longer pause, does the figure still turn to look at the same subject? Check again after inbetweening or painting.
- **Review both outcomes.** Compare the change and each affected choice against its own reference at the same scale. Check the whole and the detail. Align motion by event or beat, inspect both sides and play at speed with sound when present. Restore accidental losses and recheck. If goals conflict, keep both versions and explain the tradeoff. Report what you inspected and what remains unverified.
- **Update only what feedback settles.** For recurring work, maintain one short note with the work. Separate whole-work decisions, local choices and trials. Record the user's evidence, scope, visible effect, review point and editable source. Keep the prior reference and reason when replacing a decision. Only explicit instructions or user approval establish a choice. An unreviewed delivery, `Work.accept` or a successful replay cannot do so. Keep taste specific to the work.

## Before drawing — who does what

- **Stills and motion.** Inspect the supplied work first. When uncertain about a relationship, proactively search for and view relevant visual references using the host when allowed. For motion, observe the lead-in, event and response. Respect offline, source-only and privacy limits. If evidence remains missing, label the uncertainty and try an alternate drawing. Never invent a body model or script the entire action to fill an observation gap.
- **Each key drawing.** Astra observes the preceding drawing and references, then composes the entire moment. Consider whoever initiates the action together with whatever it is directed toward. The other party can respond, take the lead or remain passive. An action may have no target. Adapt to the subject, whether an animal, a personified object or an abstract shape.
- **How far to construct.** Give the viewer enough to read the action and its effect. Colour, a changing gap or a gesture may carry it. Reconsider the interacting forms where a different choice changes the meaning, including needed hidden continuity. Do not impose anatomy, a skeleton, a separate outline pass or a body-part checklist. Computation may propose transitions for either side once the relationship is clear. A declared contact is not a solved constraint.
- **Each inbetween.** The engine proposes geometry between established drawings. Astra checks the path, timing and visible result against nearby drawings. Overlap alone cannot establish contact. Keep a readable candidate, hold the last chosen drawing if omission works, or draw a new key and solve both sides. If the movement itself is unclear, return to visual evidence.
- **Sparse keys and returns.** Read `tinghua guide observation` and `tinghua guide motion` before proposing inbetweens. Astra draws essential turns and declares witnessed timing windows, connected marks and openings. Run `assess_sparse` on those drawings alone. Inspect `feedback` for each affected view and interval. Regroup uncertain identities, draw missed turns, search for a better view, redraw both sides of a failed passage, revisit infeasible material conditions, or recheck actual mark ownership and occlusion. Recompute both sides and recheck the final source strokes. Silence cannot certify an unseen turn. Use `reduce_keys` only to prune existing drawings, with independent checks for the whole action.
- **Each output exposure.** Tinghua redraws all source strokes from blank stock, including on holds. No copying or warping rendered frames. Rendering at 30 or 60 fps does not require invoking Astra that often. State how many drawings were authored, computed and held separately.

## Select the computation before drawing

Tinghua 0.3.1 treats a stroke as a small observed surface. Astra chooses which marks share a material identity, which can separate and which connections must survive occlusion. When the style or brush changes, compose fresh groups and match the intended action and timing. Never assume identical stroke counts, order or silhouettes across styles.

- **Face sketches.** Use `tinghua between keys.json` for a short CPU check. Inspect `blocked` and `checks` before exporting. Run `tinghua guide observation` for the input format. The command does not run the following Python solvers.
- **Sparse or dense drawings.** In `tinghua.motion`, use `assess_sparse` on a few matched drawings with known event windows. Keep omitted drawings out of the prediction. For an existing take use `replaceable` or `reduce_keys` with locked events and local checks. Recheck the full span after pruning.
- **Moving marks.** Use `SourceTake` and `StrokeMotion` for matched strokes, attachments and timing. Bind detail with `SourceTake.decorate`. For two material layers use `Skin` and `solve_material`. Verify corners and contact separately. Select opening and view checks below when those relationships matter.
- **Returns.** Read `feedback` before accepting a candidate. State the view, affected strokes, interval and evidence. Correct the drawings or the material assumptions, recompute neighboring intervals and inspect the actual marks. A clear check covers only the relationships it measured.
- **Dependencies.** NumPy handles basic interpolation and confirmed junctions. The `atelier` extra supplies SciPy for junction suggestions and default partial-guide recovery, and OpenCV for `between --match`. The `contact` extra supplies IPC Toolkit. From a source checkout, `python -m pip install ".[atelier,contact]"` is the optional installation command when authorized. Check the same interpreter with `python -c "import scipy, cv2, ipctk"` when using both extras. GPU motion kernels need fp64 OpenCL. Test the actual operation. Metal painting capability alone does not establish motion support.

## Choose the task

- **New painting** — Start on blank stock. Choose what matters in the scene and how to see it before making the first marks. Use `tinghua guide start` for working examples. `tinghua guide practice` indexes studies, `tinghua studies` lists materials and brushes. Read only what helps this work. Borrow a technique, modify it, or write a temporary Python function.
- **Freehand ink on xuan** — For 写意 with continued wicking, use the `ink` sheet. See `tinghua guide xieyi` and `tinghua swatch xieyi turns.png` for changing the loaded edge, ink charge and bristle separation within one stroke.
- **Continue a work** — Preserve the original and inspect the current image and source strokes. For ordinary sheets use `tinghua agent --schema`. For action works use `tinghua work --schema`. Keep the original recipe and check replay on a copy. Preview the requested change, including affected overlaps and reflections. Respect the host's approval boundary before committing. Reopen the saved work and check it again.
- **Show the painting process** — Replay the surviving source marks in order with `tinghua desk work.th`. Use `tinghua guide pace` for stroke timing. This shows how a drawing is made.
- **Animate the subject** — Follow the complete-frame procedure below. If a stroke is still in progress, draw its visible part within the complete scene for that frame.

## Decide what to observe

For multiple views, match the same material points and events before consulting `route_views` in `tinghua guide motion`. Lock approved poses. Withhold observations for each interval. Prefer local motion unless another view earns its use there. A missing correspondence, failed review or unsafe layer change needs Astra to inspect the flagged span and draw the hidden connection and interacting surfaces again. Seek visual references when uncertain. Check both exposures around a switch with `layer_plan` and review the actual brush edges.

For a passage through an opening, declare the observed boundary, direction, protected marks and permitted sequence. Run `passage_check` from `tinghua guide motion` on the proposed span and again on the actual ordered marks. On `NeedsDrawing`, inspect the flagged drawings and their neighbors, re-observe and redraw the interacting shapes including hidden connections, then regenerate the span and check again. Never unlock a layer just because a frame number was reached.

Use generic public queries without sending the artwork. Record the source, relevant view or time and what changed. Separate visible evidence from inference. Use computation for shared edges, holes, gaps, visibility, fill paths and material detail. For editable motion use `tinghua guide motion` to select a solver by the available observations. Prefer the simplest adequate solver. For folded double sheets, see the motion guide for corner and contact checks. For a known moving support, check the motion guide for one-way contact. Verify both internal steps and output intervals. Treat thickness reconstruction as a candidate and recheck supports before drawing. Group source marks by observed motion, checking whether drawing owners belong together. Confirm joins. Keep structural spans independent of brush sizes. Bind new marks in stroke coordinates and review their coverage. Review each reveal. See `tinghua guide observation` for the Chinese workflow and runnable example.

## Make and check marks

Check `tinghua device --capabilities`, then render a real mark. Plain paper can use CPU. Studio media require a supported GPU and the atelier dependencies. Report a missing capability before changing materials. Use `tinghua guide studio` for editable trials.

Let style shape construction, edges, colour and order from the start. References guide observation. Do not trace sampled pixels, paste images, or substitute a finished image for engine strokes. Geometry and motion calculations may drive the pen. Render the artwork through Tinghua. Inspect the full image and important details while working. If you cannot view an image, report that limitation. Preserve the editable source alongside the result.

## Paint from a reference

Open the reference in the session that will draw the strokes. If another agent takes over, give it access to the approved image and the current work. A file path or a description alone cannot confirm visual access. If the image is missing, say what you can see and ask for the reference before claiming a visual study.

Choose the relationships that hold the picture together, such as the tilt of a figure against a doorway or where a foreground shape hides a distant one. Let the style guide which marks establish them. Keep the order, brush choice and number of strokes open.

At a useful stopping point, save a separate draft and open its actual image next to the reference. For a saved work, run `tinghua review draft.th check.png` with a fresh output name. Look at the whole composition and one area where the form turns or the material changes. If the same arc describes both a rounded mass and a hard edge, check whether that repetition belongs in the picture. Try changing direction, pressure or paint load where it helps.

Keep what works. Revise a passage or a brush function on a copy, then compare the result with the earlier draft. For two works with equal pixel dimensions and design aspect ratio, use `tinghua review draft.th pair.png --compare revision.th`. Open the resulting image. If a change loses an important relationship, return to the stronger draft or try another approach. Hand off the chosen editable work and its matching image.

## Redraw every animation frame

Choose key drawings and exposure by what viewers need to see. Inspect the preceding drawing before deciding the next short action, including the affected object. For supplied contours use `tinghua between keys.json` or `tinghua.inbetween.Take`. Optional `--match` uses the atelier dependencies for contour correspondence. Read the returned checks by exposure, resolve blocked intervals first, then check both neighbors of flagged candidates. Hold the last chosen drawing if the action still reads. If an arc, expression or contact is lost, draw a key there and solve both sides again. A risk flag does not delete a frame. Freeze the chosen geometry and painter for offline redraw.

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
