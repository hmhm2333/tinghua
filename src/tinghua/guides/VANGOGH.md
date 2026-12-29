# 梵高式户外油彩 · 哪一片颜色在用力

`tinghua guide vangogh --export direction --code` 给出宽刷、转折和挑脊的局部笔迹。画者决定是否停在较薄的一层。

眯眼看一段斜坡。土色顺坡往上走，到了坡肩，草色是跟着翻过去，还是往下压？先用宽笔画出这两股劲。若暂时拿掉最亮的短笔，坡还立得住吗？

```text
tinghua guide vangogh
tinghua swatch vangogh v.png
```

**看交界。** 试纸左侧的蓝往右上托，右侧的黄折回来，橙红从下方接住。试着一路只看蓝与黄的交替。左上那点黄让眼睛回到蓝里。若它抢走了相抵的那一处，尽可省掉。

**笔触排成队时。** 用横刷 `sweep` 一口气带过朝向没变的面。要翻面才用厚刷 `turn`，把最重的一按放在弯前或弯后，各看哪一边更有分量。若重复本来就在量距离，留它，旁边少动几笔。

**边太硬或发灰时。** 先看能否让邻色切入半截。形散了，再用挑刀 `ridge` 压实最要紧的一小段。亮脊像塑料条就减 `thickness`。两色搅灰了，试缩短盖过交界的那一笔，保住两边各一块干净的颜色。

## 试着撤刀

```python
from tinghua.studies.palettes import oil, vangogh

p = vangogh.swatch()
p.actions = [a for a in p.actions if a["brush"] != "挑"]
p.preview("v-brush.png")
key = oil.ridge(p, "#ffda53", [195, 62, 169, 54, 158, 59, 155, 67], 5,
                thickness=1.4)
p.preview("v-one.png")
```

和 `v.png` 比较，只有一段黄脊时，哪里先吸引你？也可以停在无刀版。三个单笔共用 `(p, c, xy, w)`，返回笔号。`xy` 依次写画内的 x、y，`w` 是计入笔头倍率的近似半宽，按设计单位计。可另给沿途的压力 `pressure`、用色量 `depth`、新增膏高 `thickness` 和压低旧膏的比例 `wipe`。

`swatch()` 只建一张可改的 `wet-oil` 试纸。出图需 Windows NVIDIA OpenCL（或待真机验证的 macOS Metal）和 atelier 依赖，每次用新文件名。更多材料参数见 `tinghua guide wet-oil`。
