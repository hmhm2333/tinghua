# 宣纸 · 墨淡下去，笔腰还能撑开吗？

`tinghua guide ink-study --export wash --code` 可在同一路径比较载量与提按，再试相交的下一笔。淡不必等同于窄。

如果扫笔与偏锋需要一起改弧度，另读 `tinghua guide passes`。

`tinghua guide ink-study` 读本页，`tinghua swatch ink i.png` 生成宽叶试纸。试纸和下面的例子需要 Windows NVIDIA OpenCL（或待真机验证的 macOS Metal）和 atelier 依赖，每次换新文件名。

先遮住叶尖和叶根，只看中段有没有铺开。左边的墨很实，中间的墨透出纸纹。两笔的半宽和提按相同，载色 `depth` 从 `1.6` 减到 `.48`。右边沿着淡墨擦入一小段深色，把根部接住。若一眼先看到黑杠，缩短这段，或停在中栏。

## 同一处再试一遍

三栏的位置、纸纹和笔号不同。要单看载色，就把同一笔留在原地改。下例保留颜色和混色方式，第二张再淡一点，第三张才落渴笔。

```python
from tinghua.painting import Painting
from tinghua.studies.palettes import ink
from tinghua.work_api import edit

p = Painting("ink", 112, 128)
key = ink.sweep(p, "#183533", [21, 104, 38, 65, 60, 40, 97, 17], depth=1.6)
p.preview("dark.png")
load = dict(p.actions[0]["load"], depth=.32)
p.actions = edit(p.actions, [{"id": key, "load": load}])
p.preview("pale.png")
ink.scuff(p, "#162724", [16, 115, 32, 81, 54, 53, 75, 34])
p.preview("root.png")
```

- `sweep` 用“扫”铺开再收锋。减 `depth` 保留输入笔势，边缘变淡后看得见的宽度仍可能变小。若想让叶片本身变窄，可改半宽序列 `w` 的中段。若希望它提早离纸，就提前下调 `pressure`。这两种做法都值得另画一张比较。
- `scuff` 用“渴”擦出碎边。把路径偏向一侧，留意另一侧是否还够松。若要一条光洁的细线，可改用原生“勾”，也可以省掉深痕。

两笔都返回笔号，可改路径、颜色、半宽、压力和载色。这里每笔单独指定载色，前一笔变淡不会从下一笔扣墨。“扫”会润纸，再叠湿笔时还要看交叠处。更多笔头见 `tinghua guide ink`。
