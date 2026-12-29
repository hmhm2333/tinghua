# 可借用的笔法

进入本目录执行 `python motif.py sea.th` 可试局部重做。用 `python observe.py swatches` 在新目录生成四种画材的覆盖试纸。两者需要支持工作室的设备与依赖。

[从空纸作画](../ATELIER.md)介绍材料版本。下面六种笔法用于普通纸，生成可改的独立笔触。它们不需要下载画稿或指定对象。

```python
from tinghua.model import Canvas
from tinghua.sheet import Sheet
from tinghua.studies import brushes

paper = Canvas(240, 120)
path = [25, 98, 112, 37, 212, 34]
lines = brushes.shade(paper, "edge", "study", path,
                      [6, 12, 8], 2, [.2, .6, .3], "side", (100, 105))
work = Sheet.create("edge.th", tuple(lines), canvas=paper)
```

朝向点决定承影落在哪侧，省略时覆盖两侧。用下列动作时，前三个参数依次为画布、独立笔号前缀和分组。色值是六位十六进制字符串，不带 #。

|函数|后续参数|选择依据|
|---|---|---|
|pen|xy, width, pressure, tool, color, alpha|直接控制路径与颜色|
|pencil|xy, w, p, tool|以用力变化调节深浅，精细纸齿请用材料版 graphite|
|flat|xy, ends, angles, pressures, color|两端的跨度与腕角不同，角度为弧度|
|silk|guide, spread, color, shape|用三点导线和 open 或 close 控制开合毫|
|blade|xy, w, color, gesture|按 KNIFE 中收笔与施力方式选择刀势，真实堆高请用材料版油彩|
|shade|path, spread, half_width, pressure, tool, toward|用一点选择承影方向|

[接力示例](agent_handoff.py)演示宿主如何限定修改范围。历史画谱、对照图片和特定作品的解析规则不在默认包中。

## 需要空间参考时

`tinghua.studies.techniques.projection.project(canvas, rows, angle, pitch=-19)` 可选地把空间笔投成一组普通纸铅笔。角度用度。每行提供 id、group、xyz（三维坐标序列，以画布中心为原点）、w、p、pen、yaw、tilt、edge、face、radius。宽度、压力、偏航和俯仰各自用数列，edge 和 face 为真时分别按边缘和朝向减弱笔触，radius 控制遮挡范围。可加 clearance 来放宽同一组的自遮挡。分组名只标识是否同组。输入不需要对象名。按组分配设计尺寸的深度图，适合少数组的小稿。输出只有可见笔段，需另留原三维路径才能换角度。

[空间笔路的两种视角](views.py) · 在干净的源码目录运行 `python examples/views.py`，生成两张可编辑的二维稿和并排图。保留空间笔路才可以再换视角。平面作画随时可以绕开这一步。
