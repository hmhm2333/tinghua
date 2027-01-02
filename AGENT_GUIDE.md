# Agent 第一笔 · 普通稿与操作稿

先用 `tinghua skill` 读取通用创作规则。如宿主支持 Skill，用 `tinghua skill --export ./skills/tinghua` 导出同一份说明。

静态图和动画遇到不确定的视觉关系，先看现有原相，必要时按宿主权限主动搜索和观察。命令行 `agent --schema` 和 `work --schema` 的 guidance 指向 `tinghua guide observation`。`between` 返回的 checks 按实际触发原因归集格号和复看动作，next 区分先处理阻断和进入试绘。它们只提供提示，不赋予联网、写入或取用权限。

多轮重绘时，`agent --schema`、`work --schema` 和 `between` 的 `guidance.revision` 提醒 Astra 找回各项认可效果对应的旧稿与源笔。先读作品已有的创作记录，说明保留什么、改什么、在哪里复核。按同尺度、同事件对照实画。用户反馈只更新涉及的部分。引擎不会自动读取作品记录或替用户确认取舍。

## 从起形到逐格复演

读 `tinghua guide observation` 和 `tinghua guide motion`。Astra 先观察原相和上一张实画，判断主动方、动作对象、回应和需要连续的笔面。动作可以没有对象。看不清的接触或遮挡要主动求证。换画风时按新笔刷组织笔群，保留有依据的对应关系。

1. 用少量原画表达转折，标出有依据的事件时间窗。短段面稿可用 `tinghua between keys.json` 做 CPU 检查。源笔、材料、开口和机位需要另调 [Python 运动接口](src/tinghua/guides/MOTION.md)。
2. 稀疏起步先用 `assess_sparse`。读 `feedback` 里的机位、笔群、区间与原因，缺转折就补画，内外冲突就连同交互对象重起形。算两侧，再查整段。已有密稿才能用 `reduce_keys` 做精简。
3. 基础插值与已知接点用 NumPy。需要自动寻找接点、部分引导稿默认求解或密集轮廓对应时使用 `atelier` 中的 SciPy 和 OpenCV。连续接触检查可选 `contact`。运动 GPU 算子依赖双精度 OpenCL，先实算再说明设备。
4. 每个曝光由完整源笔从空纸重绘。复核实际笔迹、遮挡和动作，保存原画、采纳理由与重演结果。重演一致性与动作是否合理分别报告。

## 临摹和看稿

让实际落笔的会话打开用户同意使用的原图。换画者时，确认接手者也能打开原图和当前稿。如果它只能读到路径、文字描述或字符网格，先说明这一点。听画只在本地写文件，传图由宿主负责。

先看哪些关系决定了这张画的主次。比如近树遮住了哪一扇窗，远近两个人相差多高。让画风决定从哪里落笔。画到能判断这些关系时，保存一份可编辑的中稿。假设中稿为 `draft.th`。下面的命令只读作品，输出 PNG 请用新文件名。

```sh
tinghua review draft.th check.png
```

打开 `check.png` 与原图对照。全幅看比例和遮挡，局部看笔触是否交代了转折和材质。比如树皮和石头都画成了平行色带，先判断这种重复是不是有意保留的，再决定是否调整方向、提按或含色量。

在副本上改笔或调整临时函数，保存为 `revision.th`。两稿像素尺寸和设计宽高比一致时，可生成左旧右新的对照图。

```sh
tinghua review draft.th pair.png --compare revision.th
```

打开 `pair.png`，检查改动是否也盖掉了原来画对的部分。交付时选择更合适的可编辑稿和对应成图。画者可以保留有意的简化，也可以换一种画法重新起稿。

## 交给另一位画者时

先说明本次是空白创作还是续画。空白创作可用 `tinghua guide practice` 选一个方向，只交导出的新目录和必要的绘画接口。续画再给用户指定的作品。宿主自行选择原作和局部源码，画者可舍弃、改写或自定笔法。不要把 README 的产品图、旧作品、试纸渲染或测试答案当范画发送。不会看图的宿主只交文字与可选代码，不声称读过原作。

遇到沿一条线分次落色、安排笔内轻重快慢、相邻画之间笔纹跳动，可分别查 `guide passes`、`guide pace`、`guide continuity`。一次选和当前问题相关的一项即可。它们不会替你设定镜头、自动补帧或改变画台默认速度。

用 `tinghua guide studio` 查看试笔、按需取色、局部修改与跨轮临时笔法。先确认是新画还是接画。整幅可批量提交，由画台逐笔呈现。做判断时以实际显示的新帧为准。

先读[从空纸作画](ATELIER.md)了解可选材料接口。普通稿用 `agent`，格式 10 的操作稿用 `work`。需要只读看稿时，两者都可用 `review`。

按需读 [看稿、试笔与交接](src/tinghua/guides/PRACTICE.md) 或 `tinghua guide practice`，只把与当前问题有关的一页交给画者。

格式 10 的操作稿走 [tinghua/2](ACTION_WORK.md)。用 `tinghua work --schema` 查看入口，先读当前版本、有效保护和画面，再提案。宿主保存正在审阅的候选，收到改口就撤掉旧批准。取用需要宿主单独传入 `--allow-accept`，不得将文字指令当成用户看过试稿的证据。以下示例保留给格式 7–9。

在白纸上试画一片青叶。宿主先看图，批准后再保存，最后从磁盘读回这一笔。任选下面一种入口，在空目录运行。两种入口都需要听画安装包（运行 `tinghua device` 查看渲染设备）、Python 3.12 和 NumPy 2.x。已有本地源码或 wheel 的安装方法见 [README](README.md)。

宿主选定可信的本地作品和未占用的 PNG 路径。只让来宾提交 JSON 数据。分组筛选只限制返回内容，宿主仍需校验允许修改的笔。用 `python -m tinghua agent --schema` 或 `tinghua.agent.tools()` 发现默认工具，把工具名放在顶层 `op`，参数与它并列。文件路径和接受权限由宿主单独控制。`confirm` 只校验提案，不能代替批准。

宿主可执行 `tinghua new drawing.th --paper graphite`、`tinghua new river.th --paper xuan` 或 `tinghua new lights.th --paper oil --ground 16 45 50`。先读 `index.canvas`，只使用 `pens` 列出的笔。普通稿没有此字段，只接受 ink、side、dry、lift，半宽上限 14。材质稿上限 144。改颜色可只发 id 和 rgb，其余笔锋参数保留。扁锋方向 `angle` 用弧度数组，宣纸省略 `charge` 会继续消耗余墨，显式 1 表示重新蘸满。油画空刀用 `pen: "blade", charge: 0`，仍能刮带前色。参见[材质说明](FORMAT.md#material-papers)。修改先前一笔可能改变后笔，请看整幅试稿再确认。

默认工具只有 index、strokes、view 和 preview。可信宿主可以用 `tinghua agent --schema --allow-accept` 查看保存所需字段。实际保存也要明确传入完整的 `--allow-accept`，并提供所批准试稿的版本和确认值。

## 命令行 · PowerShell 7.4+

每条 `python -m tinghua` 都启动新进程，也可换成安装后的 `tinghua`。每次 `agent` 从标准输入读一个 JSON 对象，或用 `--request 文件名` 读取 UTF-8 JSON。单次请求上限 8 MiB。

~~~powershell
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
python -m tinghua new leaf.th --design 160 100 --pixels 400 200
function Invoke-LeafTool($Request, [string[]]$Options = @()) {
    $Request | ConvertTo-Json -Depth 8 -Compress |
        python -m tinghua agent leaf.th @Options | ConvertFrom-Json
}
$base = Invoke-LeafTool @{op='index'}
$before = Invoke-LeafTool @{op='view'} @('--output','before.png')
if ($base.current -ne $before.current) { throw 'Read the work again' }
$leaf = @{op='add'; id='tip'; owner='plant'; top=$true
          xy=@(30,78,70,39,130,22); w=@(1,12,0.3)
          p=@(0.8,1,0.6); rgb=@(28,123,96)}
$patch = @{op='preview'; current=$base.current; edits=@($leaf)}
$trial = Invoke-LeafTool $patch @('--output','trial.png')
$trial.changes
~~~

查看两张 PNG。要拒绝就停在这里。只有宿主批准这张试稿后，才在同一 PowerShell 会话执行下一段。

~~~powershell
$take = @{op='accept'; current=$patch.current; edits=$patch.edits; confirm=$trial.confirm}
$saved = Invoke-LeafTool $take @('--allow-accept')
$after = Invoke-LeafTool @{op='view'} @('--output','after.png')
$read = Invoke-LeafTool @{op='strokes'; groups=@('plant')}
if ($saved.current -eq $base.current -or $after.current -ne $saved.current -or
    $read.current -ne $saved.current -or $read.count -ne 1 -or
    $read.strokes[0].id -ne 'tip' -or $after.view.rgb_sha256 -ne $trial.view.rgb_sha256) {
    throw 'Check the reopened work'
}
$read.strokes
~~~

## Python

保存为 `leaf.py`，执行 `python leaf.py`。在提示处查看 `before.png` 和 `trial.png`。输入 `yes` 保存，其他输入丢弃试稿，白纸仍在。

~~~python
from tinghua.agent import handle
from tinghua.model import Canvas, Conflict
from tinghua.sheet import Sheet

work = "leaf.th"
Sheet.create(work, canvas=Canvas(160, 100, pixels=(400, 200)))
base = handle(work, {"op": "index"})
before = handle(work, {"op": "view"}, output="before.png")
if before["current"] != base["current"]:
    raise Conflict("Read the work again")

leaf = {"op": "add", "id": "tip", "owner": "plant", "top": True,
        "xy": [30, 78, 70, 39, 130, 22], "w": [1, 12, 0.3],
        "p": [0.8, 1, 0.6], "rgb": [28, 123, 96]}
patch = {"current": base["current"], "edits": [leaf]}
trial = handle(work, {"op": "preview", **patch}, output="trial.png")
print(trial["changes"])
if input("Keep trial.png? [yes/no] ") != "yes":
    raise SystemExit()

take = {"op": "accept", **patch, "confirm": trial["confirm"]}
saved = handle(work, take, allow_accept=True)
assert Sheet.open(work).token == saved["current"] != base["current"]
after = handle(work, {"op": "view"}, output="after.png")
read = handle(work, {"op": "strokes", "groups": ["plant"]})
assert after["current"] == read["current"] == saved["current"]
assert after["view"]["rgb_sha256"] == trial["view"]["rgb_sha256"]
assert [s["id"] for s in read["strokes"]] == ["tip"]

# 只重试旧的试画请求，验证过期保护。
try:
    handle(work, {"op": "preview", **patch})
except Conflict:
    print("Conflict", handle(work, {"op": "index"})["groups"])
else:
    raise AssertionError("Stale preview succeeded")
~~~

## 看懂结果，再接下一笔

- 原点在左上，向右为 x，向下为 y。`xy`、半宽 `w` 和裁剪框 `box` 都用设计单位。读 `index.canvas` 的 `offset` 和 `scale`，按 `像素位置 = 偏移 + 设计位置 × 比例` 换算。这里 160 × 100 的纸居中放进 400 × 200 像素，比例 2，偏移 [40, 0]。起点 (30, 78) 映到 (100, 156)。
- 试稿应比白纸多一笔 `tip`，`changes.pixels` 大于零。试画返回的 `count` 仍是已存的 0。接受后重开应为 1。无 PNG 目标时，默认读 `view.rows` 和本张图的 `palette`。裁剪只影响返回的视图，`changes.pixel_box` 始终覆盖全图差异，用左上含、右下不含的像素边界。
- 已有作品跳过新建。先读 `index` 和 `view`，再按 `groups` 读 `strokes`。多次读取须核对同一 `current`。下一次改色只需把 `edits` 换成 `[{"id":"tip","rgb":[42,88,135]}]`，保持原绘制顺序。每次试画都从已接受版本出发。
- 接受后再执行 `Invoke-LeafTool $patch` 应失败。CLI 返回非零退出码，标准错误中的 JSON 含 `"error": "Conflict"`。Python 抛出 `Conflict`。保存、撤销或重做后，即使画面看起来一样，也要丢弃旧提案和确认值，重读当前图与笔，重新决定、试画和审批。不要给旧请求换上新版本号直接提交。

更多插笔位置、格式和重演约束见 [FORMAT](FORMAT.md)。

## 连续观察与短段重画

先写下下一步的意图，限定这一轮可以看哪些稿。保留单格绘画函数与纸张、笔刷、随机种子。下面的 `paint` 每次只拿一格的 JSON 数据，返回完整的 Painting 或普通纸和笔序列。`box` 由作品提供，返回纸面坐标 x、y、宽、高。所有局部框保持同样大小，纸外空白以灰色标出。

~~~python
from tinghua import sequence as seq
from tinghua.frames import redraw

token = seq.propose("take1", paint, known, focus=box, reduce=2)
# 在调用 accept 前看 full.png 与 detail.png，判断是否采用。
seq.accept("take1", token, observation)
token = seq.propose("take2", paint, next_pages, parent="take1",
                    note=intent, context=2, focus=box, reduce=2)
# 先翻看包含接缝的图，再决定是另起一稿，还是继续用这一稿。
seq.accept("take2", token, next_observation)
pages = seq.read("take2")
log = redraw("frames", len(pages), lambda i: paint(pages[i]))
seq.verify_history(["take1", "take2"], log)
~~~

局修时另选新目录，传入已取用的 parent 和从零开始的 start。只替换连续的等长片段，追加另开一轮。单格数据须可稳定往返 JSON，画法与投影须保持一致。每轮保留完整的数据快照，适合短段。用相同环境冷重开并以 `redraw(..., verify=True)` 验全片。再用 `verify_history` 检查各轮重复画的前后格及最终选定的源笔和像素摘要。若画法已变，另出一版全段重新审看，保留原稿。

`seq.Ruler(a, b).local(p)` 给出点沿基线的位置和偏离量，单位为基线长。用 `paper` 换回纸面。`seq.track(times, points, rulers=refs)` 可逐格换参照系，返回速度、顺时针为正的转角和相对前速预测的偏差。点或参照缺失填 None，缺口两侧分开算。点的身份、遮挡和动作判断由画者负责。


## Observing between drawings

Run `tinghua guide motion` for editable source interpolation, sparse guides, loop corrections, explicit junctions and optional motion solvers. Choose the lightest method that preserves the observed relationships. Check motion groups independently of drawing owners. Keep brush sizes out of motion and bind extra marks to their parent strokes. See [motion](src/tinghua/guides/MOTION.md) and [local acceleration](extensions/README.md).

Run `tinghua guide observation` for the procedure, including still work, reference search in the host and a minimal input generator. Run `tinghua between keys.json` for JSON diagnostics. Add `--output pages.json` for proposed geometry. A request contains `count`, `keys` (a list of objects with integer `frame` and `faces` from `freeze`), and optional `hold` indices. The CLI takes up to 8 MiB and 4096 exposures per request. An unresolved interval is reported in `blocked` and cannot be exported. Inspect candidates before accepting anything.

The NumPy path uses ordered `tinghua.topology.Face` values, each with named identity, closed contours of `Line` edges and optional internal lines. A seam has straight, reversed counterparts. `visible`, `clip`, `Face.distance` and `Face.spans` operate in paper units independently of the brush. A line on disk is [points, style, width, seam]. Use `Line.pen_paths()` for flattened coordinates respecting the 32-point limit and minimum spacing of `Canvas.mark`. See `examples/paper_window.py` for a complete inspection and replay. Stroke footprints, material response, depth decisions and pose remain with the painter.

Use `Take(keys, count)` from `tinghua.inbetween` with a mapping of exposure number to drawing. The default solver expects corresponding contour starts, directions, segments and layer order. `--match` or `solver=tinghua.correspondence.Interval` selects an optional dense-path matcher using the existing atelier extra. It estimates phase and orientation, internal stroke correspondence, depth transitions and double-seam joins. Use ordered, consistently sampled outlines in the same units. It does not infer object identity, guarantee rigidity or solve arbitrary changes of topology.

A replacement solver is a callable on two drawings returning an interval with `measures()` for JSON readings and `draw(t)` for a complete ordered drawing. Raise `NeedsDrawing` on unresolved correspondence. Inspect `take.report(probe=True)` and render `take.candidate(i)`. Thresholds in `review` are study heuristics. Override `advise` when appropriate. Give `take.pages(hold=[...])` to `sequence.propose` with a painter that calls `thaw(page)`. Redraw holds from source. Rebuild with an inserted key if a hold drops important action. Save the chosen pages and painter. Neither search nor the matching extension is required by `thaw`.

The figure-specific source and private reference material stay outside the package. The geometry code and examples were developed with AI assistance.

The `structure` report compares adjacent keys even when no inbetweens are requested. It locates changes in face identity, ring count, seam multiplicity and depth order, and lists one-hop seam neighbors. A key may supply contact triples in `contacts`, e.g. `[["palm","prop","grip"]]`. In Python use `take.structure({0: [], 4: [("palm","prop","grip")]})`. Compare only explicitly annotated endpoints. An absent annotation is unknown. This is a starting point for reviewing the coupled pose, not physical contact detection. See the construction handoff in `tinghua guide observation`.
