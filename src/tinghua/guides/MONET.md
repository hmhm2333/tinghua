# 莫奈式外光油彩 · 一束光能走多远

`tinghua guide monet --export outdoor --code` 给出可去掉柔擦的一小段。中稿复看同一刻的光还能否联系不同表面，再决定柔擦或保留原来的厚笔。

看看浅墙和墙脚的草。日光下，墙上的粉黄和草上的黄绿能否合成一片亮？再看同一面墙从日照转进阴影，哪一小段忽然偏紫？先分清这两种变化，再决定墙脚要画清多少。

```text
tinghua guide monet
tinghua swatch monet m.png
```

**远看光，近看色。** 试纸上方是蓝紫，下方是青绿。沿右上到左下看，横刷 `sweep` 铺出的桃色和黄绿接成一道斜光。厚刷 `turn` 从左边送进一段灰紫，刚够认出两面的交界就停。若光带像剪纸，试让右侧的蓝绿多探进来一点。

**碎色太齐时。** 挑刀 `ridge` 只在光最集中的地方抬起几小段。远看若先数出一排亮点，撤去一两刀，让宽笔间露出的底色接上。也可以全留平光。试把一段边拉长，方向会更清楚，代价可能是光断了。

## 只改一笔的去向

```python
from tinghua.studies.palettes import monet
from tinghua.work_api import edit

p = monet.swatch()
p.actions = edit(p.actions, [
    dict(id="s7", xy=[23, 72, 56, 70, 81, 64, 125, 63, 184, 53])
])
p.preview("m-across.png")
```

和 `m.png` 比较，看两片亮黄之间还剩多少暖色。想保住斜光，试让这笔在 `[108, 64]` 收住，删掉后面的点。若更在意两面的分隔，可以留长边。改光线时也回头找找，哪一笔还在说前一个时刻？

**油色发脏时。** 别急着补白。让暖色和冷色并排露出，少来回覆盖。太透可加用色量 `depth`，亮边太硬可减新增膏高 `thickness`。`wipe` 压低旧膏，不会把混在一起的颜色分开。

`monet.swatch()` 只建可改的 `wet-oil` 试纸。单笔可从 `tinghua.studies.palettes.oil` 单独借用，按画面改压力或舍去。出图需 Windows NVIDIA OpenCL（或待真机验证的 macOS Metal）和 atelier 依赖，每次用新文件名。材料参数见 `tinghua guide wet-oil`。
