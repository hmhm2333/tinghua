# 听画 · 从观察到落笔

先想清楚观众在这一张或这一小段要看懂什么。画者（如 Astra）决定动作、视点、起形、关联和取舍，听画提供计算、试绘和复演。任何一笔都可以重新组织。稳定身份只留给需要延续的关系。

## 静态画也从观察开始

1. 看用户给的原设和原相。先说清最容易画错的一处关系，如“远端指节从杯柄哪一侧露出”。明确哪些看见了、哪些是推测。任务只要一幅画时，无需制作动画资料或建全身模型。
2. 对结构、姿态、接触或材料表现拿不准，默认主动用宿主搜索并查看视觉原相。静态画找相近视点，动作看转折前后连续片段。记录实际看过的来源、位置或时间段和改变的判断。只读到标题、说明或单帧时，如实限定观察。优先尊重用户限定的资料、离线和保密要求。只用不泄露作品的通用查询，不上传画稿。资料不足先换角度或画两个候选，保留未确定处。
3. 起形时把决定连接和遮挡的被挡部分也想清、必要时画全。实体相连、暂时接触、画面重叠是三件事。袖身有共边，手抓布只在局部接触，前领与后领可以分开遮住同一张脸。主动对象和受动作直接影响的对象一起判断。纸面投影、重复纹理、铺色与可见段交给计算。
4. 看全幅、缩图和关键局部。形不对先退回结构，证据不够再搜索。线稿、上色、换笔刷后各自检查接触和轮廓。参考资料用于观察，成图从空纸用听画落笔。

## 在动作中分工

先看上一张实际画面和接下来要发生的事。选能交代表演、接触、遮挡变化的少量原画，逐张完整起形。让新观察有机会改变下一张，不预写整段的躯体轨迹。原画时点、停留和交付帧率分别决定。

- 画者先给需要保留身份的面、孔、共边和从后到前的层序。隐藏部分保留在源稿中。手掌转向、抓握和发力顺序由画者判断。只有确实要精确换机位时才引入更多空间参照。
- 对应已经明确，可用内置等弧长分段插值。需要在密集轮廓上找起点、配细节、估算换层时机或处理双共边分合时，显式选择 correspondence 扩展。其他专业运动、布料及画风方法以候选几何或笔法接入，不能绕过看稿。
- 先计算中间起形，再连同左右原画在同尺度下看。把容易误读的局部放大，正常速度检查动作，慢放查闪跳。候选有风险不代表应该删除。难补但省掉仍读得懂时，明确延长上一张。跳过后丢了弧线、表情或接触时刻时，画者在此补一张完整原画，重新计算相邻两段。若仍拿不准，回到视觉原相。
- 通过以后，再按照每格的完整起形计算可见笔路和填色。画风和笔刷可换，结构判断可以共用。每格从空纸重画，包括停留格。存下采用的几何、画法、时表和随机种子，离线复演不重新搜索或询问模型。

## 引擎入口

以下程序在 NumPy 基础包中可运行。以悬挂的纸环为例，检查某个点相对孔和实体的关系。坐标使用画纸单位。

~~~python
import json
from pathlib import Path
from tinghua.topology import Line, Face, visible
from tinghua.inbetween import Take, freeze, thaw

def card(x):
    def ring(a, b):
        return (Line([(x+a,a),(x+b,a),(x+b,b),(x+a,b),(x+a,a)]),)
    return (Face('paper', [ring(0, 40), ring(10, 30)]),)

keys = {0: card(0), 4: card(16)}
take = Take(keys, 6)
print(take.report(probe=True))
print([take.candidate(i)[0].distance((20, 20)) for i in range(6)])
pages = take.pages()  # after inspection, try take.pages(hold=[2]) for comparison
print([owner for owner, path in visible(thaw(pages[2]))])
request = dict(count=6, keys=[dict(frame=i, faces=freeze(f)) for i,f in keys.items()])
with Path('keys.json').open('x', encoding='utf8') as stream:
    json.dump(request, stream)
~~~

运行 `tinghua between keys.json` 只读检查。加 `--match` 选用依赖 SciPy、OpenCV 的扩展。指定 `--output pages.json` 写到新文件。输入是短段，首张在第 0 格，count 包括尾部停留。需要停留时由画者在请求顶层增加 `"hold":[2]`，或直接在 keys 中增加原画再算。输出是起形数据，不是已验收的画。可用 `tinghua guide observation` 随时查看本文。

| 返回的 action | 画者接着做什么 |
| --- | --- |
| candidate | 试绘并检查上下文。没有触发提示不等于运动一定合理 |
| inspect | 根据 inspect 指出的变化看中间画，比较保留和停留两种读法 |
| draw_or_hold | 读 reason，检查身份、面与共边，补画或明确停留。未处理时禁止导出缺失的中间画 |
| hold | 核实停留没有吞掉动作转折，保留源画并再次落笔 |

measures 是整段测量。patches 表示面或环数变化，visibility 是换序时的轮廓可见差异，rotation 是单共边面转角（度），distortion 是对应切向的不一致程度。不同算法提供的项目不同。inspect 按候选在区间中的位置加权，仅供排查，阈值来自有限试画。Python 可传入自选 advise(measures,t)。

## 在哪里接上画笔和审稿

- Line 的点列、样式名、宽度、是否为共边组成一条边。Face.contours 每圈首尾相接，环按奇偶填充，Face.details 为内部线。两片间同一条直共边要反向各提供一次。drawing 检查关系。distance 是点到最近边的有符号距离，实体内负、孔和外部正、边界零。几个测点不能证明整片没有穿插。
- visible 返回按层裁好的中心线，clip 可把一条线裁在面内或面外，spans(step) 给每行的起止、纵坐标和间距。对每段调用 Line.pen_paths() 得到满足 Canvas.mark 点距与点数限制的坐标组，短于半单位的微段可能不落笔。画者选择笔宽、色料、压力和收锋。中心线裁切不保证有宽度的湿笔不会透过去。
- 将画法写成 paint(page)，用 thaw(page) 读出完整起形，再返回 Painting 或 (Canvas, strokes)。先用 sequence.propose(folder, paint, pages, focus=...) 检查短段的 full.png、detail.png 和两端衔接。看过以后才调用 sequence.accept。改稿放到新目录，保留旧稿。
- 取用 sequence.read(folder)，将每张交给 frames.redraw，随后独立 verify=True，并以 sequence.verify_history 核对选稿链。真实画面、重演结果和动作判断分别记录。保留原画、选择依据、参考来源及不足，不让联网成为复演条件。
