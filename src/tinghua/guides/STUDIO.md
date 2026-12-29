# 工作室 · 试一笔，看看，再决定

## 只为这张画写个函数

想让一笔有弧度，末端又轻轻离纸，可以只写这几行。半宽和压力分开给。单笔、示范函数和自己的函数可以混用，不必登记成预设。

```python
from tinghua.painting import Painting

def lift(p, key, xy, tip):
    return p.stroke("写", "#425146", xy, [1, 5, 2], [.25, .84, tip], id=key)

p = Painting("ink", 180, 96)
lift(p, "arc", [16, 65, 61, 26, 107, 44, 164, 28], .16)
p.preview("arc.png")
p.save("arc.th", intent="留住收锋时的轻劲")
```

`preview` 出图，`save` 另建可改的作品。每次用新文件名，同一张画里每笔用不同的 `id`。试把 `.16` 换成 `.48`，看末端是接住了下一段，还是显得太重。找人类原作和可拆的示范函数，读 `tinghua guide practice`。

`tinghua device --capabilities` 可查设备。写下笔迹无需 GPU。渲染本页示例需要 Windows NVIDIA OpenCL（或待真机验证的 macOS Metal）和 atelier 依赖。想让墨随水流动，先读 `tinghua guide ink`。新画可选流动宣纸（湿宣 `wash-ink`），与 `ink` 共用笔头，不支持 `settle`。旧画仍按原材料重演。

## 在底稿上试一笔湿油彩

```python
from tinghua.painting import Painting
from tinghua.observe import observe, try_strokes
from tinghua.studies.palettes import oil

p = Painting("wet-oil", 160, 100)
w = p.save("trial.th")
oil.sweep(p, "#85655c", [6, 45, 58, 41, 148, 54], 13)
draft = try_strokes(w, p.actions)
result = observe(w, draft=draft, box=[4, 17, 154, 84],
                 points=[[52, 43]], output="trial.png")
print(result["change"])
w.reject(draft)
```

这里 `w` 保存的是空白底，`p` 仍有横刷的一笔。`try_strokes` 把传入的笔追加到实际底稿上。续画时用 `from tinghua.work import Work` 和 `w = Work.open("trial.th")` 打开已有的湿油稿，再用同纸同尺寸的空白 `Painting` 单写新笔。只传新笔，笔号不能和旧笔重复。

看 `trial.png` 的刷边，也看 `change` 里全幅与框内的变化像素数。`points` 取可见 RGB，附近笔号可能来自被遮住的笔。用 `tinghua.handling.coverage(w, draft, box)` 可量一段显色宽度，不能据此推算剩余颜料或湿度。

示例末行放弃了试笔。若决定保留且无冲突，在执行末行前改用 `w.accept(draft)`。每次新试稿会替换上一份待审稿。照例放弃后，读已存稿会看到空白。要查已存稿，可用 `tinghua work trial.th --request region.json --output detail.png` 查看，`region.json` 如下。

```json
{"op":"observe","box":[4,17,154,84],"points":[[52,43]],"limit":5}
```

## 想把一组亮笔从九笔改成七笔

接上面的湿油代码，沿用 `p` 的横刷作底色。下面先在内存里画九笔，再把整张候选换成七笔亮色试给 `w` 看。需要独立修改的另一片水面可以另取调用名。

```python
from tinghua.curves import Curve
from tinghua.handling import local, variation
from tinghua.motif import Motifs

m = Motifs(p, seed=70)
m.palette("dusk", ["#726d87", "#e4b897", "#e8a665"])

def glints(c, n):
    line = Curve([12, 49, 48, 51, 133, 58])
    light = variation(c.rng, 3, .8, 2.3)
    for i in range(n):
        t = (i + .5) / n
        xy = local(line, t, [-4, 0, 0, -.4, 4, .3])
        oil.turn(c, c.rng.choice(c.palette("dusk")), xy, light(t))

m.define("glints", glints)
ids = m.call("near", "glints", n=9)
print(m.source(ids[0]))
change = m.redo("near", n=7)
test = w.preview(change.actions)
print(observe(w, draft=test)["change"])
w.reject(test)
```

想看全幅，可在拒绝前调用 `observe(w, draft=test, output="glints.png")`。若获准采用且无冲突，用 `w.accept(test)` 和 `change.apply()` 依次代替末行，前者保存，后者更新本地笔录。`change.edits` 只适用于已有原九笔的底稿。

调用名隔离随机流与笔号，同一调用内按输出顺序认笔。插删可能影响后面的笔。`m.data()` 可另存 JSON，`Motifs.from_data(data)` 恢复笔录和调用记录。重新生成才需要由可信脚本绑定原函数版本。打开 .th 不执行附带代码。

## 行笔时改口，或交给另一位画者

用 `tinghua desk arc.th` 打开有笔迹的画。普通纸的简单笔画与全部 15 种工作室画材支持笔内行进。短点可能一步完成。双面压印的落笔能分段，合压一次完成。已保留的半笔再次回放时一步完成。默认单步下，在“更多”里选“逐笔回放”。回放只读，暂停或播完后点“返回原作”再接画。

若已有可信的常驻画者脚本，可用 `tinghua desk arc.th --stream-painter painter.py` 接入。试画时可以暂停。想让半笔就停在眼前的位置，选“保留所见”，重开核对后交出 .th。想换个走向，可以直接改口，让画者按当前所见继续，或“放弃”后从已存稿另试。告诉接手者想留哪一段、从哪里改。常驻画者以画台已显示的帧为准。
