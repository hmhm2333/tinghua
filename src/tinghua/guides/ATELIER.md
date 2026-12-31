# 听画 · 从空白纸作画

拿不准姿态、形体或材质时，先查允许使用的视觉原相。静态画和动画的观察分工见 `tinghua guide observation`。

材料决定接触和显色。观察什么、先后顺序、临时笔法和何时停笔都由画者决定。没有自动选择笔群或题材的步骤。

先查 `tinghua guide practice` 可找到七组画法和材料小样、局部审阅、改画和接手示例。按需选读，无需走固定流程。

## 最小流程

```python
from tinghua.painting import Painting
p = Painting("ink", 360, 260)
p.stroke("写", "#492E29", [25,68,103,36,182,70], [.2,3,.6], [.18,.8,.2])
p.preview("first.png")
p.stroke("勾", "#97412B", [119,57,110,91,141,135], 1.3, .7)
work = p.save("work.th", intent="两笔试压")
work.export("final.png")
```

preview、save、export 均要求新路径。试画时按版本命名。preview 只出预览，save 生成包含所有笔和材料参数的可编辑操作稿。查看 PNG 后可以修改脚本重画，也可以用已保存的笔继续修改。大图每次预览全量计算，按需要分阶段看画。无需在每笔后保存。纯 Python 可自由编写临时运笔或配色函数，直接调用 stroke。只画一张也无需登记画法。

## 画布与一笔

- 构造 `Painting(material, width, height)`。宽高是整数设计单位，各至少 64，输出宽高各乘 2。输出单边至多 32768 像素、总像素至多 33554432。纸内坐标从左上向右、向下，横纵幅任意。双面压印单独限定。材料版需要 Windows NVIDIA OpenCL（或待真机验证的 macOS Metal），以及 NumPy、OpenCV、SciPy。未加载驱动时可以用 tinghua.saved.raster(path) 读取已存图像。其他普通操作稿的分辨率与 CPU 路径仍独立可用。
- `key = p.stroke(brush, color, xy, w, p, depth=1., mode="opaque", id=None, owner="hand", seed=None, pen="ink", **options)` 追加一笔，返回笔号。xy 为 [x0,y0,x1,y1,…]，2 到 32 个控制点，点距至少 0.5。半宽 w 在 0.1–14 之间，压力 p 在 0.015–1 之间，分别传单值或 1–32 个数，随笔路进度插值。笔头还会扩锋。颜色用 "#rrggbb"，不加透明度通道。depth 大于 0 且不超过 100，调整载色浓度，非透明度。部分工具有专属参数和曲线要求，见各页。数值用 Python 内建 int、float，序列用列表。id、owner、seed 为 1–64 字符的文字、数字、点、短横线或下划线。id 在一幅作品中唯一。默认依次编号，seed 默认同 id，改名保留 seed 可保留采样。落笔和材料校验分别发生在追加、渲染时。
- 普通色样使用线性反射率反推三通道吸收与散射，是屏幕色近似。允许直接传入 `tinghua.atelier.pigment.Pigment(k, s)`，两项各有三个非负系数。也可用同模块的 `mix([颜料一, 颜料二], [2,1])` 配色。opaque 按覆盖上色，glaze 在当前底色上叠膜，两者都受纸与笔影响。油画只接受 opaque。重复加深和改第一笔会产生不同结果。

## 材料和笔法

- [宣纸与干湿笔法](INK.md) 用 ink。
- [绢本和油画](SILK_OIL.md) 用 silk、fine-silk、wet-oil、relief-oil 或 impasto。
- [蜡笔、粉彩、装饰、排笔、点彩与书写](DRY.md) 用 wax、pastel、ornament、plane、dots、script。
- graphite 从正向空纸起笔，颜色填 None。hb、side、coal、nib、dry、ink、lift 分别可试铅笔、侧锋、炭、细尖、干锋、墨线与提亮。提亮只移除已有沉积，适合从暗面里提回纸色。示意 `p.stroke("side", None, [30,40,80,58], [2,5], [.15,.35])`。旧横纸左旋稿重开时继续按其原坐标解释。
- transfer 仅限 960 × 360，两面各用 480 × 360 的局部坐标。用 ink、hb、side 等接触笔名，额外指定 face="left" 或 "right"。可将同面连续的最近数笔用 `p.press("left", [key1,key2], 0.35)` 向另一面压印一次。比例为 0 与 1 之间的浮点数。供面扣下的整数接触量与受面增加量相同。

## 只取坐标

用 `from tinghua.curves import Curve`。这些操作只返回坐标，不设置笔头、压力、颜色与次序，也不自动裁边。

- **沿一条轴走**　`a = Curve([35,71,92,46,163,75,240,53])`。平滑经过指定点，`a.length` 给出近似弧长。按弧长比例 0–1 定位，`a.point(.38,-4)` 沿局部法线偏移 −4 个设计单位。轴向右时正值向下。同一条轴上连续取笔时，先建一次 Curve，再反复取段。
- **只取一段**　`xy = a.track([0,-5,2], .23, .74, n=9)`。偏移可以是标量，也可以在本段上等距插值。起止颠倒可反向走，偏移左右仍依原轴。n 为 2–32，默认 12，过密邻点会合并。整段太短会报错。急转处偏移太宽可能折返，可调窄或分段。
- **两边已经分别画好时**　先按转折配对两条边上的点，逐对用 `[x+(u-x)*t, y+(v-y)*t]` 取一条中间路径，t 从 0 到 1。这样可以留住打褶、翻面和不等宽的地方。手写一两笔时，普通坐标往往更省事。
- **直接落笔**　`p.stroke("写","#5d4335",xy,[.2,2,.3],.7)`。这里用的是 ink。手写坐标仍然可用。

## 可选技法与改笔

```python
from tinghua.studies.techniques import expand
paths = expand("double", "me", "pair", canvas=p.canvas,
               axis=[24,32,55,40,99,22], plus=[1,4,2], minus=2)
for m in paths:
    p.stroke("勾", "#46342C", list(m.xy), list(m.w), list(m.p), id=m.id)
```

上例使用 ink。expand 只给候选轨迹，可删、可偏移、可不用。sweep 用 xy，double 在轴两侧分开，hatch 在同点数的 first 和 last 间展开 count 条，daubs 用 axis、span、tilt 从沿途各点发出短笔。平行笔是否该重复由作者判断。临时动作不会自动入库。

```python
from tinghua.work import Work
w = Work.open("work.th")
actions = w.actions
actions[0]["p"] = [.2,.5,.2]
trial = w.preview(actions)
w.reject(trial)  # 若要采用，改为 w.accept(trial)
```

可以改 Painting 实例的 actions 中的单笔再另存。CLI 也可从空纸起稿，例如 `tinghua new-work fresh.th --atelier ink --design 360 260`。可加 --score 读取显式动作数组。历史成画、旧脚本和专用画谱导入器单独保管，运行时不会查找它们。
