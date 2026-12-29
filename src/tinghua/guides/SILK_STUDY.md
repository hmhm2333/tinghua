# 绢本 · 染过以后，哪一段还要勾？

`tinghua guide silk-study --export edge --code` 给出矾路、润、染、罩和一小段复勾，另起局部练习。内点必须在闭合区里，普通勾线不封界。

`tinghua guide silk-study` 读本页，`tinghua swatch silk s.png` 生成羽片试纸。试纸和下面的例子需要 Windows NVIDIA OpenCL（或待真机验证的 macOS Metal）和 atelier 依赖，每次换新文件名。

从左往右看。白描里羽片边缘开了几处口，先别接上。中栏的青色已经把两侧带到梢上，羽轴两边还露着绢。右栏在根部添了几根短线。遮住这些线，若仍能分清两侧朝向，停在中栏也好。要交代一片羽枝翻到了另一片上面，再挑相压的那一小段复勾。

## 留一道绢色

下面只画轴和一侧。看 `space.png` 里轴与青色之间的缝，再把染笔往轴上挪，比较 `close.png`。哪一处合起来更厚，哪一处断开更轻？

```python
from tinghua.painting import Painting
from tinghua.studies.palettes import silk
from tinghua.work_api import edit

p = Painting("silk", 112, 128)
silk.outline(p, "#493928", [17, 115, 39, 77, 65, 44, 90, 16])
silk.outline(p, "#67432c", [51, 85, 69, 73, 78, 55])
key = silk.wash(p, "#417978", [39, 88, 59, 69, 76, 45, 88, 23])
p.preview("space.png")
p.actions = edit(p.actions, [{"id": key, "xy": [34, 86, 52, 62, 70, 41, 87, 21]}])
p.preview("close.png")
```

`outline` 用“勾”由实转轻。想留缺口就分两笔，收笔处减小半宽或放轻压力。若边缘已经靠色差立住，可以整段省去。

`wash` 用“晕”分笔染色。想留出底绢，先移动路径或收窄半宽 `w`。要看边缘软硬，固定笔路再改 `spread`，默认 `.26`，范围大于 0、至多 1。需要整片浑成一色时，可以有意让两侧相接。这里的勾线不挡色，留白来自落笔位置。需要封界时另看 	inghua guide silk 里的矾路和润绢。

两笔都返回笔号，可改颜色、路径、半宽、压力 `pressure` 和载色 `depth`。这张用 `silk`。换到 `fine-silk`，先试宽窄再排下一笔。
