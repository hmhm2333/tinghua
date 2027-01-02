# Tinghua · 听画

**Make painting a core skill for AI agents.**

Tinghua is a programmable painting engine that runs locally. Your agent can start on a blank canvas, write its own brush techniques in Python, inspect the result and keep painting. You can change your mind along the way, right down to which strokes should stay.

[简体中文](README.zh-CN.md) · [Get started](#first-ten-minutes) · [Connect an agent](#connect-your-own-agent) · [Animate with Astra](#how-astra-and-tinghua-animate) · [Download 0.3.1](https://github.com/hmhm2333/tinghua/releases/tag/v0.3.1) · [MIT](LICENSE)

> Keep the flowers and the bicycle. Turn the awning blue and let an orange cat nap in the sun.

![Seaside flower market before and after an agent handoff. The red awning turns blue and a sleeping orange cat appears beside the bicycle.](assets/market-handoff.jpg)

*Seaside flower market.* A second agent worked on a copy using the strokes and a character grid of the scene. It changed 878 awning strokes and added 332 for the cat and sunlight. **The other 17,909 strokes kept their original values and order.**

## What makes a painting editable?

Two people can remember the same market differently. One remembers the flowers. The other remembers the light coming through the awning. As a painting takes shape, you can point out what you want the agent to notice.

A Tinghua `.th` file saves the picture and the strokes that made it, including their paths, widths, pressure, colors and order. To change the light, an agent can revise the early strokes beneath the flowers or lay new paint over them.

- **Direct the painting as it takes shape.** Watch strokes appear on the [browser desk](#optional-browser-desk). Pause, keep what you see and change direction. The CLI and Python can work on the same file without a window.
- **Invent a brush technique for one picture.** An agent can write a [small Python function](src/tinghua/guides/STUDIO.md) to vary pressure along a reed or break up a reflection. Tinghua renders the marks on the chosen material. Keep the script alongside the work if you want to change the function later.
- **Choose what to keep.** Preview an edit before saving it. A new agent can inspect the saved strokes and propose a change without the original conversation. Share any artistic intent that the marks alone cannot convey.

Connect your own agent for free-form prompts. The host controls which images the agent sees, what it may edit and where data goes.

## First ten minutes

The built-in demo paints **flowers in a blue jug**. The market above is a separate artwork. The demo works offline without a GPU, account or model. Tinghua doesn't bundle an AI model.

### 1. Install

**macOS quick start**　Download the matching wheel from the release above. Run these commands in its folder with Python 3.12 or later. Plain paper can also run on CPU. Metal is experimental and awaits testing on a Mac.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ./tinghua_engine-0.3.1-py3-none-any.whl
tinghua device --capabilities
tinghua demo flowers.th
tinghua desk flowers.th
```

Press Ctrl+C to stop the desk. For studio materials, run `python -m pip install "./tinghua_engine-0.3.1-py3-none-any.whl[atelier]"` in the same environment and follow the [Metal checks](examples/METAL.md). For CPU-only plain paper, set `export TINGHUA_DEVICE=cpu` before drawing.

**Windows**　Use Python 3.12 and PowerShell 7.4+ on Windows. Choose one route below and stay in the same window. Stop if a command fails.

**Wheel.** Download `tinghua_engine-0.3.1-py3-none-any.whl` from [GitHub Releases](https://github.com/hmhm2333/tinghua/releases/tag/v0.3.1) and open an empty working folder containing that file. This route uses uv and requires cached NumPy 2.x or network access. For offline docs, examples and the agent guide, also download and unpack the matching source archive.

```powershell
python -m venv --without-pip .venv
uv pip install --python .venv/Scripts/python.exe .\tinghua_engine-0.3.1-py3-none-any.whl
```

**Install from source.** If you already have a source checkout, run the following next to `pyproject.toml`. Pip may need network access for build dependencies and NumPy.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
```

**Check either installation.** This PATH change lasts only for the current PowerShell window.

```powershell
$env:Path = "$PWD\.venv\Scripts;$env:Path"
tinghua --help
tinghua device
```

For brush and GPU options, see [materials and rendering devices](#brushes-materials-and-animation). The following demo runs on ordinary paper.

### 2. Start a blank page and export the demo

Use fresh filenames throughout. Keep `sketch.th` for the optional desk below. The demo creates its own drawing in `still.th`.

```powershell
tinghua new sketch.th
tinghua demo still.th
tinghua export still.th --output still.png
```

Open `still.png`. Look for a red poppy on the left. The 960 × 720 image comes from 168 strokes. Keep the same PowerShell window open for the handoff.

To draw from scratch, try the [first stroke example](AGENT_GUIDE.md) on a separate `leaf.th` canvas.

### 3. Let an agent suggest a change

Here you play the host. Read the available tools and the first three stroke IDs in the `poppy` group. Check that both reads refer to the same saved revision.

```powershell
(tinghua agent --schema | ConvertFrom-Json).tools.name
$start = '{"op":"index"}' | tinghua agent still.th | ConvertFrom-Json
$flower = '{"op":"strokes","groups":["poppy"]}' | tinghua agent still.th | ConvertFrom-Json
if ($flower.current -ne $start.current) { throw 'Read the work again' }
$flower.strokes | Select-Object -First 3 id, rgb | Format-Table
```

Try this sample reply locally. It gives three strokes shades of violet. The host supplies the revision and output path.

```powershell
$edits = @(
    @{ id = 'still-123'; rgb = @(92, 46, 150) }
    @{ id = 'still-124'; rgb = @(141, 93, 223) }
    @{ id = 'still-125'; rgb = @(180, 138, 247) }
)
$trial = @{ op = 'preview'; current = $start.current; edits = $edits } |
    ConvertTo-Json -Depth 8 -Compress | tinghua agent still.th --output trial.png | ConvertFrom-Json
$trial.changes | Format-List
```

Compare `trial.png` with `still.png`. The upper left of the red flower should turn violet. Look for three IDs under `edited` and a positive `pixels` count. **To reject, stop here.** The drawing is still unchanged.

### 4. Save only if you like the result

Use the original edits, `current` and `confirm` in the same shell. A separate export reopens the drawing and checks the saved RGB against the preview. History should now show snapshots 0 and 1.

```powershell
$saved = @{ op = 'accept'; current = $start.current; edits = $edits; confirm = $trial.confirm } |
    ConvertTo-Json -Depth 8 -Compress | tinghua agent still.th --allow-accept | ConvertFrom-Json
$after = tinghua export still.th --output after.png | ConvertFrom-Json
if ($after.rgb_sha256 -ne $trial.view.rgb_sha256) { throw 'Check the saved painting' }
tinghua history still.th
```

To undo and redo this edit, pass the revision returned by each operation.

```powershell
$back = tinghua undo still.th --if-current $saved.current | ConvertFrom-Json
tinghua redo still.th --if-current $back.current
```

After any save, undo or redo, read the work again. If you get `Conflict`, discard the old proposal, reconsider the change and preview it against the new revision. Never attach a fresh revision to an old reply.

### 5. Reopen in a fresh window

Return to the folder where you created the work. Run the installed program directly, with a new output filename. These commands need no variables from the previous window.

```powershell
.\.venv\Scripts\tinghua.exe history still.th
.\.venv\Scripts\tinghua.exe export still.th --output reopened.png
```

Repeat the PATH line from step 1 to use the short commands below.

## Connect your own agent

Once Tinghua is installed, try this in an agent session that can run local commands and view images.

> Read `tinghua skill`. On blank paper, paint a reed bending over water. I want to see the wind in the gaps in its reflection. Show me a draft before you finish, and save the editable `.th` alongside the PNG.

### Give the painter the right context

- **Workflow.** Run `tinghua skill` for the [bundled Skill](src/tinghua/SKILL.md). If the host discovers skills in a folder, use `tinghua skill --export ./skills/tinghua` with a new directory it recognizes. Export leaves existing files and host settings alone. Refresh exported copies after an upgrade.
- **Revisions.** If the reed needs a new colour, keep the gaps that made the wind visible. Open the draft and source strokes the user chose for each effect. Compare the rough drawing and final image at the same scale. For motion, align the same event or beat. Keep experiments separate until the user chooses them.
- **Reference.** Open the image in the session that draws. Save a draft, run `tinghua review draft.th check.png` and open the PNG alongside the reference. The [reference workflow](src/tinghua/SKILL.md#paint-from-a-reference) explains how to compare revisions.
- **Technique.** Start with `tinghua guide practice`. For a short guide in Chinese and editable Python marks, try `tinghua guide vuillard --export reading --code`. To include two museum originals, extract the optional [originals archive](https://github.com/hmhm2333/tinghua/releases/tag/v0.3.1) first and add `--references references`. Product demos and rendered studies stay out of this handoff.

### Try a handoff

For the blue jug example, share only the approved IDs and colors from step 3. Ask the agent to “suggest three shades of violet for these strokes, keeping the lightest one light. Return a JSON array of objects with `id` and `rgb` only.” Check the IDs and RGB values (integers from 0 to 255) before using them in `$edits`. Never run a guest's reply as code.

- **Host** — Choose the trusted local work, permitted edits and fresh output paths. Pass one JSON object to `tinghua agent still.th` on stdin or use `--request request.json` with UTF-8. Use the tool name as `op` and put arguments beside it. Failures produce JSON on stderr and a nonzero exit code.
- **Guest** — The default `tinghua/1` tools are `index`, `strokes`, `view` and `preview`. A `view` request returns a character grid and palette by default. With `--output view.png`, the host can pass an approved image to a visual model. Discovering tools or writing a PNG doesn't send it to a model.
- **Approval** — Validate the reply locally. A group filter only limits what you read. The [example host](examples/agent_handoff.py) restricts color changes to one group. Run `python examples/agent_handoff.py --help` from the source root. Only the trusted host should use `--allow-accept`. The confirmation checks the proposal. A person or authorized host decides whether to save.

Use `edit` to keep a stroke in place. For `add`, choose `before`, `after` or `top: true`. The CLI accepts up to 8 MiB per JSON request or score. There is no fixed stroke or edit count. For larger jobs use confirmed batches or Python, subject to memory and [storage limits](FORMAT.md).

## Optional browser desk

Open the blank page from step 2. With an existing drawing, skip `new`.

```powershell
tinghua desk sketch.th
```

On default blank paper, enter `画一瓶花` (paint a vase of flowers). Once the red flower appears, try `把红花改成紫色` (turn it violet). Use `把紫花改成红色` to switch back. These are the offline demo phrases. Click the paper to insert coordinates. Pause, resume or keep just what you see with **保留所见**. Closing the tab leaves drafts unsaved.

Save the draft before handing the same file to another editor. After they save, choose **更多 → 重新载入** to reload. A stale save fails. **放弃并重载** discards the local draft. Use one active viewer and one writer at a time.

The desk uses a local loopback address. Use `--no-browser` to print the address and Ctrl+C to stop the process. Long top additions on simple plain works and all 15 studio materials appear in stages. Pause a proposal to keep the visible prefix or resume the original stroke. Use the desk menu to replay saved works on these papers read-only. Recoloring, deletion, pressing the two transfer faces and replaying a saved stop remain atomic. Files with new cutoffs or water controls may require an updated reader. See `tinghua guide ink` and [the playback contract](FORMAT.md#stages-and-painter-feedback). Use `--whole-strokes` for one edit per step or `--batch 3` to see three edits at a time.

From the source checkout, try `tinghua desk sketch.th --stream-painter examples/stream_painter.py` on a blank default sheet. Enter any prompt. This scripted example draws one wing, waits for the actual image and strokes, then joins the other wing at the first one's tip. See the [round-trip protocol](FORMAT.md#live-drawing) before connecting a trusted program.

Free-form prompts require a separate trusted program, e.g. `tinghua desk sketch.th --painter my_painter.py`. It runs with your permissions and receives the prompt, full PNG and all current strokes, including hidden ones. Check where it sends data before using it. See the [painter protocol](FORMAT.md).

## How Astra and Tinghua animate

Tinghua records what the artist sees. A stroke carries a small surface on the page. The artist can keep its identity across drawings or replace it when the viewpoint, material or style changes. Astra is the drawing agent in this example. You can use another agent with access to the work.

Suppose a bird picks up a loose thread. Astra draws the approach, the beak closing and the first moment of tension. It decides which point the bird holds and which part of the thread still hangs loose. If the grip is unclear, the agent looks for visual references from a similar angle when the host permits. The same habit applies to still paintings. Keep private images local.

| Decision | What to run | What still needs review |
|---|---|---|
| Establish the action | `tinghua skill` and `tinghua guide observation` | Astra compares each key with the reference and the previous drawing. Draw the actor and the affected object together, including hidden connections that affect the action. |
| Try inbetweens | `tinghua between keys.json` checks short face transitions on CPU. In Python use `assess_sparse` with matched points and known event windows. | Review the flagged span and neighboring drawings. An unseen turn can escape detection. Use `reduce_keys` only to simplify an existing take. |
| Keep the marks together | `SourceTake`, `StrokeMotion`, `Skin` and `solve_material` support stroke transport, attachments, texture and double sheets. | Astra chooses what belongs together and reorganizes strokes for each style. Check the grip and the slack again after changing brushes. |
| Check the interaction | `passage_check`, `layer_plan` and `route_views` check openings, layer changes and view proposals. | Use independent observations for each view. Read `feedback`, redraw uncertain shapes or add a key, then recompute both sides. |
| Finish each frame | `tinghua.frames.redraw` draws the whole scene from source strokes on blank paper, including holds. Repeat with `verify=True`. | Watch the motion and inspect the actual overlap and first visible marks. A reproducible frame can still convey the wrong gesture. |

Run `tinghua guide motion` for [Python examples](src/tinghua/guides/MOTION.md). The CLI does not automatically run every solver. The host controls search, file access and approval. No model or network connection is needed to replay saved source work.

**Choose the dependencies for your shot.** NumPy covers basic interpolation, explicit junctions and sparse checks. Install the wheel with `[atelier]` for SciPy junction suggestions, the default partial-guide solver and OpenCV-assisted `between --match`. Add `[contact]` for IPC Toolkit contact checks. From source, `python -m pip install ".[atelier,contact]"` installs both. GPU motion kernels require double-precision OpenCL. Verify the intended operation on a sample before a long take.

## Brushes, materials and animation

[First marks](src/tinghua/guides/START.md) · [Material samples](src/tinghua/guides/SAMPLES.md) · [Studies](src/tinghua/guides/PRACTICE.md) · [Brushes and techniques](examples/README.md) · [Painting in Python](ATELIER.md) · [Action works](ACTION_WORK.md) · [Agent guide (中文)](AGENT_GUIDE.md)

**Stroke replay** shows how the surviving marks build up a painting. **Animation** shows the subject changing over time. Use [`tinghua.frames.redraw`](src/tinghua/SKILL.md#redraw-every-animation-frame) to draw each complete frame from source strokes on a fresh sheet and verify the result.

Try `tinghua guide passes` for linked ink passes, `tinghua guide pace` for relative brush travel or `tinghua guide continuity` for repeatable variation across drawings. Add `--export study --code` for the reading and Python source. These three need no reference pack.

### Rendering devices

Ordinary sheets prefer OpenCL on Windows and Metal on macOS. The studio requires a supported GPU and the `atelier` extra. Windows NVIDIA OpenCL has been tested. Metal awaits Mac hardware validation. Linux has no studio backend.

**Rendering ordinary sheets**　`tinghua device` reports the selection and reason. The default `auto` prefers an OpenCL GPU with a compiler and `cl_khr_fp64` on 64-bit Windows. It uses NumPy when support is absent. On this Windows route the CPU prepares paths. The GPU computes coverage, texture and blending. Driver startup can dominate a small one-off drawing. Use `$env:TINGHUA_DEVICE = "cpu"` for CPU, `"gpu"` to require a GPU, or `"auto"` to restore selection. Build and runtime errors are reported. Keep the original and compare as described below if replay differs.

### Checking Metal on a Mac (experimental)

From the matching source archive, run `python3 examples/check_metal.py` in a Python 3.12+ environment with the atelier extra. To test from source with NumPy, SciPy and OpenCV available, run `PYTHONPATH=src python3 examples/check_metal.py`. This requires real Metal execution. It checks plain pixels against CPU, then compares mid-stroke previews, final frames and saved replay for all 15 studio materials in a temporary directory. See [kernel checks](examples/METAL.md).

On macOS, `auto` and `gpu` prefer Metal. Select `metal` to require it or `opencl` to try system OpenCL. Plain paper keeps FP64 brush coverage and texture on CPU and blends in order on Metal. The studio runs contact and material kernels on Metal alongside CPU processing. Legacy special papers outside the studio require FP64 and use CPU in `auto`. Only ordinary rendering in `auto` can fall back to CPU for a missing device. Compilation, execution and replay errors surface. Keep a copy when switching devices. Mac hardware results, speed and cross-device pixel equality remain unverified.

### Optional material studio

To try studio materials, add the `atelier` extra (SciPy and OpenCV) to the same environment. Run the commands below from the wheel folder on Windows. For a source installation, use `python -m pip install ".[atelier]"` instead of the first command.

```powershell
uv pip install --python .venv/Scripts/python.exe ".\tinghua_engine-0.3.1-py3-none-any.whl[atelier]"
tinghua guide start
tinghua sample wet-oil contact.png
tinghua guide wash-ink
tinghua sample wash-ink wash.png
tinghua swatch monet light.png
tinghua new-work paper.th --atelier ink --design 360 240
tinghua review paper.th blank.png
```

`sample` tries a material. `swatch` tries a way of painting. `tinghua studies` lists 15 material choices and seven optional studies. Borrow one brush, change the pressure or ignore the presets. Contact runs on the GPU. Some material response and color calculations run on CPU. Without a supported GPU, use `review` to inspect saved pixels. Studio replay needs its original material backend. Fourteen materials support custom design dimensions at 2× sampling. Transfer uses two registered 480 × 360 faces.

**Continuing a drawing.** Use `agent` for `new` and `demo` sheets. For `new-work` and `Painting.save` use `work`. Try `tinghua work --schema` and `'{"op":"index"}' | tinghua work paper.th`. After step 2, `tinghua new-work study.th --from-sheet still.th` copies the current sheet into a new action work. Keep the original for its history. Version 0.2 cannot read the new formats. See the [0.2 release](https://github.com/hmhm2333/tinghua/releases/tag/v0.2.0-alpha.3) for older installations.

## Coordinates, export and replay

```powershell
tinghua pick still.th 151 113
tinghua new tall.th --design 360 640 --pixels 1080 1920
tinghua export still.th --pixels 2880 2160 --output print.png
```

- `pick` finds nearby stroke geometry, which can include covered strokes or several groups. The origin is at the upper left, with x to the right and y down. The default design is 480 × 360 units. Pixel dimensions default to twice the design dimensions. Mismatched aspect ratios leave centered white margins.
- Plain `export` reads saved pixels. Adding `--pixels` renders the strokes again at that resolution. The source stays intact. Use `history` to find a snapshot and `--version` to select it for export.
- If local replay differs, run `tinghua compare still.th --output comparison`. Inspect `saved.png` and `local.png` in that new directory. To keep the local rendering as a separate work, run `tinghua copy still.th --output local.th --confirm PROOF` using the returned `confirm` in place of `PROOF`. For a resolution change, supply identical `--pixels W H` to both commands. The copy starts with one snapshot.

For a full replacement, `tinghua score still.th` returns `current` and the ordered `score`. Save only the edited array as UTF-8 `edit.json`. Preserve unchanged IDs and order. Substitute the returned `current` for `TOKEN` in `tinghua preview still.th edit.json --if-current TOKEN --output full.png`. After review, use that same token and the preview's `confirm` in `tinghua apply still.th edit.json --if-current TOKEN --confirm PROOF`.

## A custom brush stroke in Python

Save this as `reed.py` and run `python reed.py`. Inspect `reed.png` before answering. The last line prints 1 if you keep the stroke or 0 if you discard it.

```python
from tinghua.agent import session
from tinghua.brush import Stroke
from tinghua.model import Canvas
from tinghua.sheet import Sheet

canvas = Canvas(360, 640, pixels=(1080, 1920))
paper = Sheet.create("reed.th", canvas=canvas)
line = canvas.mark("tip", "reed", (60, 610, 81, 534, 135, 470),
                   w=(4, 2, 0.4), p=(0.5, 0.9, 0.2), pen="dry")
trial = paper.preview([Stroke(line, (49, 106, 87))])
trial.export("reed.png")
if input("Keep reed.png? [yes/no] ") == "yes":
    paper.accept(trial)
else:
    paper.reject(trial)

with session("reed.th") as call:
    info = call({"op": "index"})
    view = call({"op": "view", "box": [40, 450, 150, 630]})
    assert info["current"] == view["current"]
    print(info["count"])
```

Use `tinghua.agent.handle` for one request or `session` for sequential calls on one file. Check `current` across reads and close the session before moving the file.

## Scope and limitations

Use `tinghua device --capabilities` to check device eligibility. This does not compile kernels or verify a replay. Linux defaults to NumPy for ordinary sheets. Set `TINGHUA_DEVICE=opencl` to try an FP64 OpenCL device. Use trusted local files. Close a drawing before copying or syncing it. A `.th` can retain old branches and hidden strokes.

The current source supports ordinary sheets, material sheets and editable action works. See [format details](FORMAT.md).

## License and contributions

[MIT License](LICENSE) · [Artwork and dependencies](NOTICE.md) · [Testing and contributions](CONTRIBUTING.md)
