# 画到哪里，翻到哪里

静态画或动画中拿不准的结构，先看已有原相，仍有疑问且允许联网时主动搜索并查看。起形、遮挡和是否补画见 `tinghua guide observation`。

从空纸起笔看 `tinghua guide`。想临时写个画法、在底稿上试笔或中途换手，看 `tinghua guide studio`。画者自己决定借哪一笔、先画哪里、何时收手。

## 找人类原作，或只取示范函数

例如，想看墨色淡下去，笔腰怎样还能撑开。以下任选一条，导出时各用新目录。

```console
tinghua guide ink-study
tinghua guide ink-study --export paper --references references
tinghua guide ink-study --export ink-notes --code
tinghua guide ink-study --export both --references references --code
```

- 第一条在终端读试法。只加 `--export 新目录` 可带走一份短读 `README.md`。
- 看原作需另解压配套原作包。`references` 指向含 `ink` 等子目录的那层。打开导出目录里的 `originals/1.jpg`、`2.jpg` 和 `SOURCES.md` 看两幅画及出处。缺件或校验不符会停止。没有包就省去 `--references references`。
- 想拆笔法，打开 `gestures.py`，从 `build()` 找到用过的函数。示范由听画编写，不能从中推断原作者的笔序。导出离线完成，不读当前画稿，也不运行示范。

在 `ink-notes` 目录里用 Python 试。`build()` 返回独立试纸。只想看一笔，就取 `sweep_only`，保持路径和提按，单改载量。对照两张图的中段。墨色淡了，笔腰看起来也窄了吗？

```python
from gestures import sweep_only
sweep_only(depth=1.6).preview("dark.png")
sweep_only(depth=.48).preview("pale.png")
```

阅读与构造笔迹无需 GPU。工作室材料的预览、保存和重算需要 Windows NVIDIA OpenCL（或待真机验证的 macOS Metal）和 atelier 依赖。试画另存，给下一位画者送资料时重新导出。

## 换一个画面问题

以下七页都可按上例取原作或代码。`tinghua swatch ink wash.png` 画一张画法试纸，换用末列的名字可试别组。只想看材料接触，读 `tinghua guide samples` 或试 `tinghua sample wet-oil oil.png`。`tinghua studies` 列出材料、笔头和画法。

另有续洇宣纸的写意练习 `tinghua guide xieyi`。用 `tinghua swatch xieyi turns.png` 看转锋、耗墨、散聚、折返及破色。`tinghua guide xieyi --export turns --code` 可带走讲义和试笔源码，参照用馆藏链接，不附原作包。

| 画面里想看什么 | 读一页 | 试纸名 |
| --- | --- | --- |
| 石墨排线怎么跟着灰面转 | `tinghua guide graphite-study` | graphite |
| 维亚尔画里的人怎样融进花纹，还看得出动作 | `tinghua guide vuillard` | vuillard |
| 岭南没骨哪里积色，哪里留白 | `tinghua guide lingnan` | lingnan |
| 梵高笔势在哪里顺着形走，在哪里横切 | `tinghua guide vangogh` | vangogh |
| 莫奈画里不同物件怎样共用一道光 | `tinghua guide monet` | monet |
| 淡墨怎样撑住笔腰 | `tinghua guide ink-study` | ink |
| 绢本哪一段边可以交给染色 | `tinghua guide silk-study` | silk |

看人物承重可读 `tinghua guide figure`。深底书写用 `tinghua guide script --export writing --code`，不附整字范本。宣纸和流动宣纸的区别见 `tinghua guide ink`。

以下三页可带走文字和可选代码，例如 `tinghua guide passes --export brushwork --code`，不用 `--references`。

| 想解决的事 | 读一页 | 可单取的函数 |
| --- | --- | --- |
| 几次扫擦跟着同一条弧走 | `tinghua guide passes` | `along`、`paired` |
| 把提按和停顿放在一笔里的不同位置 | `tinghua guide pace` | `brush_pace`、`distance_at` |
| 下一张换了弧度，想留住一处笔性 | `tinghua guide continuity` | `carry` |

笔速示范给出相对时间，不改画台速度。可以换序、拆开借用，也可以全程自写。

## 看稿、改口与换手

第一眼觉得脸歪，可以先看全幅和缩图，再遮住嘴，看偏斜是否还在。以下命令只读已存画面，无需重演。每次用新文件名。

```text
tinghua review a.th full.png
tinghua review a.th detail.png --box 10 12 58 60 --mask 24 44 42 52 --mirror
tinghua review a.th pair.png --compare b.th --box 10 12 58 60
```

矩形以第一份作品的设计单位给出左、上、右、下边界，右下不含。先遮挡，再裁剪、镜像。并排稿需像素尺寸、设计宽高比一致。遮挡只供观察。

动作作品（格式 10）用 `tinghua work a.th --request request.json`，每次一份 UTF-8 JSON。`{"op":"index"}` 查意图、保护和 `current`，`{"op":"actions","start":0,"count":100}` 分页查笔。核对各页版本一致。只改一笔时，`edits` 给笔号和要改的字段即可，完整例子见 `tinghua guide start`。`--only 笔号` 可重复，限制源笔，颜料仍可能影响邻处。

从同一版本试不同改法，用 `preview` 加 `--output trial.png`。看过全图、局部和 `conflicts`，无冲突且获准后，宿主保持版本、改动和范围，改发 `accept`，带回 `confirm`，去掉输出参数并加 `--allow-accept`。改口或版本变化就重新试稿。换手时重开核对 .th，交代哪处要留、哪处仍可改。不要执行来稿附带的陌生脚本。

## 几笔共用一条弧时

若作者另存了 `Curve.track` 参数，可以让几笔一起改弧度。下面是一份可选的 `paths.json`，只适用于确实按它落笔的 `a.th`。

```json
{"axis":[8,38,31,17,58,34],"tracks":{"a":{},"b":{"offset":[3,5]},"c":{"offset":-2,"start":0.6}}}
```

```python
import json
from pathlib import Path
from tinghua.work import Work
from tinghua.work_api import call
from tinghua.studies.techniques.tracks import track_edits

note = json.loads(Path("paths.json").read_text("utf8"))
work = Work.open("a.th")
axis = note["axis"].copy()
axis[3] += 4  # 换成自己的改法
chosen = note["tracks"].copy()  # 从这里删去某个笔号即可脱开
patches = track_edits(work.actions, note["axis"], axis, chosen)
if patches:
    proposal = dict(current=work.current, edits=patches)
    trial = call("a.th", dict(op="preview", **proposal), output=Path("trial.png"))
    print(trial["conflicts"], trial["confirm"])
```

只改坐标，保留压力、颜色和笔序。所选路径缺失或不符时会停止，可去掉那支笔的关联再试。若采用，另记新轴线和跟随它的笔号。`Work.open("a.th").undo()` 和 `Work.open("a.th").redo()` 不依赖笔记，继续联动时要选回相应版本的笔记。
