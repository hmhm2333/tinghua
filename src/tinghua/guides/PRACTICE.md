# 从观察到改画

开始前只想一件事。换了构图、笔触或光线，哪一种感受仍要在？画者可以直接起笔，也可以先试纸、画大色块或搭结构。遇到实际问题，再翻一页。宿主可把相关页交给当前画者。引擎不会替你选页、定笔群或打分。

| 当下的问题 | 读一页 | 试一张 |
| --- | --- | --- |
| 石墨人物的头颈、目光和嘴角 | `tinghua guide graphite-study` | `tinghua swatch graphite g.png` |
| 维亚尔式室内怎样让人融进花纹，又保住动作 | `tinghua guide vuillard` | `tinghua swatch vuillard v.png` |
| 岭南没骨的色、水、粉与留白 | `tinghua guide lingnan` | `tinghua swatch lingnan l.png` |
| 素描的转面与排线 | `tinghua guide graphite-study` | `tinghua sample graphite pencil.png` |
| 梵高式油画的走势与色势 | `tinghua guide vangogh` | `tinghua swatch vangogh wind.png` |
| 莫奈式外光的色与边 | `tinghua guide monet` | `tinghua swatch monet light.png` |
| 淡墨怎样保留宽厚的笔腰 | `tinghua guide ink-study` | `tinghua swatch ink wash.png` |
| 工笔怎样在勾线和染色间取舍 | `tinghua guide silk-study` | `tinghua swatch silk line.png` |

只想试材料时，先看 `tinghua guide samples`。例如 `tinghua sample wet-oil oil.png`。绘画时可以换笔，流派页只提供选择。想让另一位画者接手，可把看过的资料名和仍要留住的关系一起交给对方。

`tinghua guide` 有从空纸起笔的例子。`tinghua studies` 列材料和试纸。试纸需要 Windows、NVIDIA OpenCL 与 atelier 依赖。可只借一个笔头、改参数，或完全不用预设。试纸和示例笔法可复用，作品中临时写的画法由作者决定是否分享。

## 看稿

先看全幅和缩图，记下第一眼，再去局部找原因。比如觉得脸歪，先遮嘴判断偏斜是否还在。以下命令读已存画面，不重演，不改源稿。每次使用新的 PNG 名。没有设备驱动也可以看。

```text
tinghua review a.th full.png
tinghua review a.th detail.png --box 10 12 58 60 --mask 24 44 42 52 --mirror
tinghua review a.th pair.png --compare b.th --box 10 12 58 60
```

坐标使用第一份作品的设计单位，按左、上、右、下给出绝对边界。从左上角起，右下边界不含。先盖灰，再裁，再各自镜像。并排的右稿必须和左稿的像素尺寸、设计宽高比一致。对比两个未保存的候选可直接看各自的 preview PNG。遮挡仅用于观察，不保护像素。

## 改画与交接

格式 10 用 `tinghua work a.th`，从标准输入或 `--request 请求.json` 读一次 JSON。`{"op":"index"}` 查意图、保护和版本。`{"op":"actions","start":0,"count":100}` 分页看笔录。改前确认要留住的关系。试两种改法时从同一版本起步。`--only 笔号` 限定源笔，可重复，无法保证其他像素不受材料影响。

有时几笔借过一根轴线。作者可随画另存一份普通笔记，如下只记录用过的 `Curve.track` 参数。只有按这些参数落下的笔才能直接重算，普通手画的笔随时可以单独改。

```json
{"axis":[8,38,31,17,58,34],"tracks":{"a":{},"b":{"offset":[3,5]},"c":{"offset":-2,"start":0.6}}}
```

如果收到的是这样的 `paths.json`，可以在自己的代码里读取数据。不要自动执行随画传来的脚本。下例从副本 `a.th` 取当前稿，试改中间的弯势，仅生成试稿。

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

只改 xy，保留压力、颜色、笔序。任一所选路径缺失或跟旧笔记不符，整次计算停止。检查提示的笔，解除关联或另写改法。完全不用笔记时，直接给 `edits` 里的笔号和要改的字段即可。笔记不进作品，重开和撤销都不依赖它。

看过试稿、确认没有冲突并获准采用后，宿主才可调用 `call("a.th", dict(op="accept", confirm=trial["confirm"], **proposal), allow_accept=True)`。CLI 同样先发 `op=preview` 加 `--output trial.png`，再用相同版本、改动和范围，改发 `op=accept` 加上 `confirm` 和命令行标志 `--allow-accept`。改口或版本变化就重试稿。Python 可用 `Work.open("a.th").undo()` 和 `Work.open("a.th").redo()`。交还已重开的 .th，若要继续联动，另存采用后的轴线和仍跟随它的笔号。撤销时选回相应笔记。
