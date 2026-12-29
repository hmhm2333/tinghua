# 维亚尔的纳比派室内画 · 人和房间在哪里连成一片

`tinghua guide vuillard --export surface --code` 给出局部笔迹。退远看，物件靠在哪里还有没有依据？让墙纹跨过轮廓时，可保留一个受力点。不要把每个色面都排成等距横条。

**画前**　眯眼想一想，衣袖、椅背和墙上的暗花，哪两处可以共用一片暗色？再挑一处能让人读出动作的接触。比如袖口融进椅背，手腕压住扶手的那一小段还清楚。

**看稿**　缩小看，若人物像剪下后贴上去的，试让墙色越过一段衣缘。若手势被花纹淹没，先盖掉靠近手腕的两三片碎色，再看那段接触够不够。近看时，露出的麻布也算一种颜色。花纹转过夹角，可以换个疏密，也可以停住。

## 在 `plane` 亮麻布上试笔

`tinghua guide vuillard` 读本页，`tinghua swatch vuillard OUTPUT.png` 生成试纸。看褐色和橄榄色怎样叠接，再看五片暖色怎样从深底走到露布处。

```python
from tinghua.painting import Painting
from tinghua.studies.palettes import vuillard

p = Painting("plane", 224, 112)
key = vuillard.field(p, "#795644", [14, 48, 127, 48], 30, tilt=-.05, depth=1.05)
```

单笔都返回笔号。`w` 是近似半宽，按设计单位计。`field` 只接起、收两点，半宽可从 6–42 试起。`tilt` 用弧度控制横锋偏转，`taper` 是收笔与起笔的宽度比。四个压力值依次给起笔根、梢和收笔根、梢。`drag` 侧抹可试 1–24，`fragment` 短搭可试 0.4–12，两者都能转折。可单借一笔，另配 `pressure` 和 `depth`，也可全用自己的笔。
