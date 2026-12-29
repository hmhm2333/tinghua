# 岭南二居没骨 · 让色自己长出边

`tinghua guide lingnan --export petals --code` 演示偏侧积色与留白。可选原作是纸本观察，例子用细绢分笔近似，不还原原作材料。

**画前**　先看一片叶从哪里长出来，在哪里翻了面。相邻两片能否共用一种绿，只靠笔腹的走向、重叠和缺口分出正反？留下哪一段绢底，光就能穿过去？

**看稿**　如果每片都镶了一圈深边，挑一个转折，只让沉色积在偏侧。再比较露绢的亮、湿色里浮起的浅粉和最后点上的白，三处边缘能否看出区别？底色已经说清方向，筋脉就可以少补一段。

## 在 `fine-silk` 细绢上试笔

`tinghua guide lingnan` 读本页，`tinghua swatch lingnan OUTPUT.png` 生成试纸。从左至右看柔色、加侧积、再加浅粉和细线。这里用几笔叠色近似撞水、撞粉的外观，没有模拟清水搬运颜料。

```python
from tinghua.painting import Painting
from tinghua.studies.palettes import lingnan

p = Painting("fine-silk", 224, 112)
key = lingnan.bloom(p, "#bf4754", [11, 77, 30, 53, 53, 38, 63, 19], 13)
lingnan.pool(p, "#73264b", [19, 74, 38, 56, 58, 36], 5.5)
```

`bloom` 承色，`pool` 积色，`powder` 浮粉，`thread` 收细线。每笔都是 `(p, 颜色, 路径, 半宽)`，返回笔号。半宽可从 1–14 个设计单位试起。偏侧路径和浅粉位置由你另选。可自配 `pressure`、`depth`，前三笔还可调扩散比例 `spread`。只用其中一笔或全换成自己的笔都可以。
