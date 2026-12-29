# 石墨写实人物 · 头转到哪里，目光又落在哪里

`tinghua guide graphite-study --export folds --code` 给出排线、提灰和同一边下方承影的局部代码。先看灰和线哪一处互相抢，再决定是否需要提亮。

**画前**　先把头发想成能摘下的帽子。从颅顶经耳根、下颌走到颈窝，两侧脸颊各余多少？再沿眉间、鼻底中隔、人中、唇珠走向颏。鼻尖会向前凸，别拿它当中线。头的俯仰、眼睛的注视和先动的一侧嘴角，可以各有方向。

**看稿**　若第一眼觉得歪，先缩小看正向和镜像，试着遮嘴。遮住仍歪，就把耳根、下颌与颈窝放在一起看，远侧眼窝和脸颊的缩短能否由同一次转头解释？露出嘴才歪，再按原寸看哪侧口角粘住了颊影、唇下的灰把下巴拉向哪里。试着只减那一笔，退回整幅看神情还在不在。自然的不对称可以保留。

## 在 `graphite` 上试笔

`tinghua guide graphite-study` 读本页，`tinghua swatch graphite OUTPUT.png` 生成试纸。左栏侧锋铺灰，中栏添 HB 边，右栏再用炭笔压深一小段。三栏都提高了铺灰压力，方便在纸纹上比较。

```python
from tinghua.painting import Painting
from tinghua.studies.palettes import graphite

p = Painting("graphite", 224, 112)
key = graphite.tone(p, [11, 79, 19, 52, 37, 32, 58, 24], pressure=(.18, .64, .39, .1))
graphite.edge(p, [10, 79, 17, 51, 36, 30, 59, 22])
```

三笔都不传颜色，返回笔号。`tone`、`edge`、`accent` 默认半宽依次为 4、0.62、0.65 个设计单位。`tone` 默认很轻，适合逐笔积灰。可以自配半宽 `w` 和提按 `pressure`，也可只取一笔或不用预设。

## 袖子像套了好几只环

遮住最长的几道弧。肘尖还朝原来的方向吗？先放回最能交代挤压的一道。挤紧的地方，短线挨在一起也说得通。沿着布料松开的方向看，哪一束还在照抄上一道弯？让它提前停下，或把末端转向另一块面。若是有硬折的厚布，整齐排线反而能让人看清折角。

再看袖口贴手腕的那一小段。先想清哪一侧接住影子，往那一侧送灰。整条压深容易画成滚边，试试只在贴紧处用 `accent`。若衣料本来就缝着深色滚边，可以保留长线。

## 折脊埋进灰里了

换一张对折的纸。下例在右面铺灰，沿折脊排开一束线，越往下，线越短，方向也渐渐转陡。看 `fold.png` 和 `ridge.png` 的上端。第一张灰跨过了脊，第二张用一笔提回。两张都由源笔生成。运行各例和试纸需要 Windows NVIDIA OpenCL（或待真机验证的 macOS Metal）和 atelier 依赖，输出请用新文件名。

```python
from tinghua.painting import Painting
from tinghua.studies.palettes import graphite as g

p = Painting("graphite", 144, 112)
for xy in ([10, 85, 27, 56], [27, 56, 64, 12], [10, 85, 53, 48],
           [64, 12, 134, 64], [134, 64, 98, 97], [98, 97, 53, 48]):
    g.edge(p, xy, pressure=(.45, .61, .39))
g.tone(p, [64, 13, 59, 29, 53, 48], w=8, pressure=(.62, .84, .67))
for i in range(9):
    g.tone(p, [64-i*1.3, 16+3.8*i, 129-4*i, 65+3.6*i],
           w=4.4, pressure=(.48, .58, .24))
for i, cut in enumerate([0, 3, 8, 2, 5, 13, 10, 6, 4, 9, 12, 15]):
    g.hatch(p, [64-i, 13+3*i, 132-3*i-cut, 64+2.9*i-.8*cut])
g.accent(p, [53, 48, 61, 57, 72, 69])
p.preview("fold.png")
key = g.lift(p, [64, 13, 59, 29, 53, 48], w=6, pressure=(.82, 1, .72))
p.preview("ridge.png")
```

`hatch` 每次只排一根 HB 线。改 `cut` 所在列表的一项能单独缩放那一根的行程，弧面可以再给它一个中间点。`lift` 只提走路径下已有的粉，先提后铺留不住这道亮。两笔都返回笔号，半宽 `w` 和压力 `pressure` 都能沿路变化。这里为看清差别用了重压。若折脊亮成一道白绳，先把中段压力从 `1` 降到 `.55`，或删去提灰这笔，直接减轻越过折脊的侧锋。
