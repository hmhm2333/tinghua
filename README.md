# Tinghua · 听画

**v0.3.0-alpha.5** · [Start painting](src/tinghua/guides/START.md) · [Try materials](src/tinghua/guides/SAMPLES.md) · [Action works](ACTION_WORK.md)

[简体中文](README.zh-CN.md) · [Agent guide (中文)](AGENT_GUIDE.md) · [Brushes and techniques](examples/README.md) · [File format and protocol](FORMAT.md)

**Tinghua is a GPU-accelerated painting engine for people and AI agents.** Start with a blank page, preview each change, and choose what to keep. A local `.th` file preserves the path, width, pressure, color and order of every stroke.

Share one work across the CLI, Python and the local browser desk. Ordinary sheets prefer OpenCL on Windows and can run on CPU. The optional material studio requires Windows, NVIDIA OpenCL and additional dependencies. Bring your own agent.

![Two versions of a seaside flower market. The red awning turns blue and an orange cat appears beside the bicycle.](assets/market-handoff.jpg)

*Seaside flower market, before and after a handoff.* The second agent worked from a copy of the drawing, using stroke data and a sampled character grid. It changed 878 awning strokes and added 332 for the cat and sunlight. It left the other 17,909 strokes in place, unchanged.

## First ten minutes

The built-in demo paints **flowers in a blue jug**. The market above is a separate artwork. The demo works offline without a GPU, account or model. Tinghua doesn't bundle an AI model.

### 1. Install

Use Python 3.12 and PowerShell 7.4+ on Windows. Choose one route below and stay in the same window. Stop if a command fails.

**Download the wheel.** Get `tinghua_engine-0.3.0a5-py3-none-any.whl` from [GitHub Releases](https://github.com/hmhm2333/tinghua/releases) and open an empty working folder containing that file. This route uses uv and requires cached NumPy 2.x or network access. For offline docs, examples and the agent guide, also download and unpack the matching source archive.

```powershell
python -m venv --without-pip .venv
uv pip install --python .venv/Scripts/python.exe .\tinghua_engine-0.3.0a5-py3-none-any.whl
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

**Rendering ordinary sheets**　`tinghua device` reports the selection and reason. The default `auto` prefers an OpenCL GPU with a compiler and `cl_khr_fp64` on 64-bit Windows. It uses NumPy when support is absent. The CPU prepares paths. The GPU computes coverage, texture and blending. Driver startup can dominate a small one-off drawing. Use `$env:TINGHUA_DEVICE = "cpu"` for CPU, `"gpu"` to require a GPU, or `"auto"` to restore selection. Build and runtime errors are reported. Keep the original and compare as described below if replay differs.

### Optional material studio

For ordinary sheets, skip to step 2. To try studio materials, add the `atelier` extra (SciPy and OpenCV) to the same environment. Run the commands below from the wheel folder. For a source installation, use `python -m pip install ".[atelier]"` instead of the first command.

```powershell
uv pip install --python .venv/Scripts/python.exe ".\tinghua_engine-0.3.0a5-py3-none-any.whl[atelier]"
tinghua guide start
tinghua sample wet-oil contact.png
tinghua swatch monet light.png
tinghua new-work paper.th --atelier ink --design 360 240
tinghua review paper.th blank.png
```

`sample` tries a material. `swatch` tries a way of painting. `tinghua studies` lists 14 material choices and seven optional studies. Borrow one brush, change the pressure or ignore the presets. Contact runs on the GPU. Some material response and color calculations run on CPU. Without a supported GPU, use `review` to inspect saved pixels. Studio replay needs its original material backend. Thirteen materials support custom design dimensions at 2× sampling. Transfer uses two registered 480 × 360 faces.

**Continuing a drawing.** Use `agent` below for `new` and `demo` sheets. For `new-work` and `Painting.save` use `work`. Try `tinghua work --schema` and `'{"op":"index"}' | tinghua work paper.th`. After step 2, `tinghua new-work study.th --from-sheet still.th` copies the current sheet into a new action work. Keep the original for its history. Version 0.2 cannot read the new formats. See the [previous release](https://github.com/hmhm2333/tinghua/releases/tag/v0.2.0-alpha.3) for older installations.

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

For this example, share only the approved IDs and colors from step 3. Ask the agent to “suggest three shades of violet for these strokes, keeping the lightest one light. Return a JSON array of objects with `id` and `rgb` only.” Check the IDs and RGB values (integers from 0 to 255) before using them in `$edits`. Never run a guest's reply as code.

- **Host** — Choose the trusted local work, permitted edits and fresh output paths. Pass one JSON object to `tinghua agent still.th` on stdin or use `--request request.json` with UTF-8. Use the tool name as `op` and put arguments beside it. Failures produce JSON on stderr and a nonzero exit code.
- **Guest** — The default `tinghua/1` tools are `index`, `strokes`, `view` and `preview`. A `view` request returns a character grid and palette by default. With `--output view.png`, the host can pass an approved image to a visual model. Discovering tools or writing a PNG doesn't send it to a model.
- **Approval** — Validate the reply locally. A group filter only limits what you read. The [example host](examples/agent_handoff.py) restricts color changes to one group. Run `python examples/agent_handoff.py --help` from the source root. Only the trusted host should use `--allow-accept`. The confirmation checks the proposal. A person or authorized host decides whether to save.

Use `edit` to keep a stroke in place. For `add`, choose `before`, `after` or `top: true`. The CLI accepts up to 8 MiB per JSON request or score. There is no fixed stroke or edit count. For larger jobs use confirmed batches or Python, subject to memory and [storage limits](FORMAT.md).

## Optional browser desk

Open the blank page from step 2. With an existing drawing, skip `new`.

```powershell
tinghua desk sketch.th --batch 3
```

On default blank paper, enter `画一瓶花` (paint a vase of flowers). Once the red flower appears, try `把红花改成紫色` (turn it violet). Use `把紫花改成红色` to switch back. These are the offline demo phrases. Click the paper to insert coordinates. Pause, resume or keep just what you see with **保留所见**. Closing the tab leaves drafts unsaved.

Save the draft before handing the same file to another editor. After they save, choose **更多 → 重新载入** to reload. A stale save fails. **放弃并重载** discards the local draft. Use one active viewer and one writer at a time.

The desk uses a local loopback address. Use `--no-browser` to print the address and Ctrl+C to stop the process. Each browser request advances one batch. The default is one edit per step. A larger batch gives you fewer places to stop.

Free-form prompts require a separate trusted program, e.g. `tinghua desk sketch.th --painter my_painter.py`. It runs with your permissions and receives the prompt, full PNG and all current strokes, including hidden ones. Check where it sends data before using it. See the [painter protocol](FORMAT.md).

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

## Scope of this alpha

Windows is the initial test platform. Linux and macOS remain unverified. Use trusted local files. Close a drawing before copying or syncing it. A `.th` can retain old branches and hidden strokes.

The current source supports ordinary sheets, material sheets and editable action works. See [format details](FORMAT.md).

## License and contributions

[MIT License](LICENSE) · [Artwork and dependencies](NOTICE.md) · [Testing and contributions](CONTRIBUTING.md)
