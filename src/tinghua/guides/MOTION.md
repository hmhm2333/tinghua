# 听画 · 从已观察的原画计算候选

先读 `tinghua guide observation`。Astra 观察原相和上一张，决定这次谁主动、作用到谁、哪些形和连接要重起。看不准时按权限主动查同类视觉原相，仍缺依据就补画、停留或跳过。确定关系之后，试能满足需要的最简单解法。每个曝光用完整源笔从空纸重演，保存候选和采纳理由。

## 选择入口和设备

`tinghua between` 在 CPU 上检查短段面稿，可选 `--match` 做轮廓对应。下面的稀疏原画、笔群、材料与多机位运算通过 Python 的 `tinghua.motion` 调用。执行 `between` 不会自动运行这些检查。

先用 `tinghua device --capabilities` 查看绘制后端。它只检查设备选择。需要双精度 OpenCL 的动画算子要另用实际样本验证，Metal 绘制可用不代表这些算子可用。下例使用 CPU。已验证 OpenCL 时可显式传入 `device="gpu"`。仅支持 GPU 的扩展见各节。

## 从少量原画出发

每个区间只放身份一致的同一笔或笔群材料点，形状为 `[点, xy]`。随角度转动的量先展开，再用 `project` 还原成可比较的纸面点。按画面尺度和观众能察觉的程度选容差。下例中的点已在同一观察平面，横向零点是一条有方向的观察线。

```python
from tinghua.motion import Transition, assess_sparse, feedback, reduce_keys, replaceable

keys = {10: [[-6, 1]], 17: [[2, 4]], 22: [[6, 2]]}
cue = Transition("edge", 15, 16, lambda p: p[:, 0, 0])
trial = assess_sparse(keys, 1., transitions=[cue], device="cpu")
for task in feedback(trial, "A / foreground"):
    print(task.first, task.last, task.probe, task.gate, task.reason, task.action)
if not trial.requests:
    candidate = trial.require()
```

保形曲线与等速直线分歧大时，返回区间、点和分歧峰值时刻。这是敏感性提示。两端都看不到的转折可能完全漏掉。可选的 `Transition` 要求带符号量由非正变正一次，转换后的第一格落在闭区间内。反向时取负，反复通过先分段。计时与显笔分别检查，移动开口仍需 `passage_check`，独立机位证据仍需 `route_views`。没有见证画时保留不确定性，禁止用自己补出的画自证。

对 `SparsePlan`、`ViewPlan`、`PassageReport`、`Visibility`、材料角点、球体间隙或接触报告，调用 `feedback(report, scope, offset=起始格)` 取得同一格式的退回信息。局部零基时间才加偏移，稀疏检查已经使用传入的原画时间。材料子步先按对应时钟解释。可捕获 `IdentityError` 和 `InfeasibleMaterial` 交给同一入口。扩展可以交回 `DrawingRequest` 并明确 kind，使用 identity、turn、view、passage、material 或 ink。按 observation 中的分工处理后复算。数值检查没有退回仅代表已检查的条件成立，不能替代实际落笔、连续碰撞验证或 Astra 的审看。引擎不会自行联网或调用模型。

## 已有密稿的精简

`replaceable(keys, time, tolerance, device="gpu")` 只试去掉一个时点。多个时点分别可删，未必能一起删。`reduce_keys(keys, tolerance, locked=事件时点, check=区间检查, device="gpu")` 返回保留时点，包括首尾。误差按原始全套画的逐格保形曲线和每个对应点的欧氏距离计算。需要从材料参数还原纸面点时，传入逐格独立的 `project(xy)`。可用 `check(first, xy)` 验证该段含两端的每格关系，返回真才允许。两端外另有切线参考时一并传入并锁住内侧边界。无可行解会抛出 NeedsDrawing。

四个相邻保留时点决定中间一段。GPU 批算候选，CPU 保存末三点的最短路径。仅在固定时点、同一插值和区间独立约束下保证最少张数，候选数最坏随时点数量的四次方增长。先按动作关系分短段。跨段的换层净空、连续碰撞、多个笔群同步及实际源笔需整段再验。拒绝后保留原稿，补充证据或锁定必要转折重新求解。不能宣称整镜的绝对下限。

## 多机位的局部约束与换层

先由 Astra 对齐事件、同一材料点和可分开的笔群，确定转折、遮挡次序和不能移动的原画。视角变化、身份或接触关系不清时，先找同方向的视觉原相。每个判断区间只覆盖同一段运动关系。点序依照材料身份，不跟着轮廓极值跑。

```python
import numpy as np
from tinghua.motion import route_views
from tinghua.motion.multiview import projections

# 一个移动纸片的四角。第 2 张留出作判断，第 3 张独立复核。
p = np.array([[1., 1.], [6., 1.], [6., 4.], [1., 4.]])
other = np.stack([p + [i, 0] for i in range(5)])[:, :, None, :]
plan = route_views({0: p, 4: p+[4, 0]}, {2: p+[2, 0]}, tolerance=.5,
                   review={3: p+[3, 0]}, others=other, calibration=[0, 4],
                   provider=projections, device="cpu")
xy = plan.require()
```

- 从 0 开始按曝光计时。keys 是锁定的笔面点，形状为点数 × 2。checks 是不参与拟合的观察，review 是只可否决的独立观察。三组时点互斥。两组检查画都不会自动成为落笔依据，要保留的画应升为 keys，再另留检查画。没有独立观察时，不能用投影自己给自己验收。
- 每个缺口先试本机位保形三次插值。需要多视角时，others 按时间 × 点 × 其他机位 × 2 排列，calibration 仅列出已锁定的校准帧。可替换的 provider 接收校准目标、配对观测、其他机位全段及 device，依次返回名称到目标纸面坐标的映射。内置 projections 先试每个单视角，再试联合仿射，最后试秩三分解和稳健迭代。欠定解跳过。低秩坐标不提供真实深度。校准、留出和复核应覆盖不同动作样本。
- 取投影偏离自身插值的半量做局部修正，锁点不动。tolerance 按允许偏离的画面距离给定，参考局部结构和净空，不能随笔刷变粗而放宽。所有检查点最大误差都要达标。已有合格方案时，后来的方案需均值再降超过 gain（默认 10%）且峰值不增。decisions 记录每段方法、均值和峰值。无观察、没有合格解、复核超差时区间内部留空，require() 抛出 NeedsDrawing。按 request 的时段和点号重看动作，补原画后重新计算。不能据少量观察推断未见时刻都正确。
- section_distance 接受时间 × 材料截面 × 采样 × 2 与每帧有向闭环。layer_plan 在允许的闭区间先试整组从后到前，再按需用 ordered=True 尝试末端先行。反向运动先倒放输入，换层索引按总帧数减去反向时点换回。visibility 检查指定方案，popped 只统计换层前后都在遮挡中的采样点，require() 要求两侧均有净空。粗笔应另采笔缘。
- 只有 Astra 确认允许局部绕行时才调用 tinghua.motion.bypass.bypass，给出方向、预算、可见连接和持续时长。它在换层周围检查四张，返回时点和逐帧位移。重算连接、穿行与实际画面。不可行就退回重画。先按材料身份分出必须完整移动的笔组，只让确实跨层的笔进入切分。不能让一块屏幕区域带走投影重叠的其他材料。split_strokes 按局部有向环切开完整源笔，分别返回外侧与内侧的笔序，按弧长重采宽度和压力。小于半个画面单位的短段归到邻段。笔心折线的切点无法保证湿笔或粗笔的最终覆盖，需看重演结果。分笔不接收部分、带蓄墨或笔角的笔触。
- device="gpu" 使用双精度 OpenCL 计算插值、空间迭代、截面距离、绕行采样和分笔交点。小矩阵分解、候选排序、换层规划及源笔组装留在 CPU。

## 开口、内外与前后层

Astra 指明相关笔组、同一观察面内有对应关系的有向边、允许的通过顺序，以及哪些笔在通过前不能画到前面。穿回原处也可声明。不要把投影相交自动当作穿行。下面的线头在一个间隔内依次穿过两道开口。

```python
from tinghua.motion import passage_check

paths = [[[[-1, 1]]], [[[5, 1]]]]
gates = {"entry": [[[0, 0], [0, 2]]] * 2, "exit": [[[4, 0], [4, 2]]] * 2}
report = passage_check(paths, gates, [[("entry", -1), ("exit", -1)]], margin=0.2)
report.require()
assert report.progress[-1, 0] == 2
```

- 路径轴依次为曝光、笔组、控制点、平面坐标。末点代表穿行点。边与点在相邻曝光间线性移动，有向边到点的叉积由负转正记 +1，反向记 -1。可用 `solid` 列出禁止穿越的边名。遇到切触、顶点、同步事件、退化边或开口余量不足时复查。
- `faces[t]` 是有向闭环列表，孔与外环反向。`paper_distance` 内正外负。用 `foreground[t][k]` 传落在受保护面之后绘制的相关源笔点，空组传形状 (0, 2) 的数组。检查以整条路线完成为解锁条件。空路线始终锁定。用 `radii` 给各段端点半宽，`enclosed[t,k]` 声明必须完全容纳的曝光。轮廓与宽度按曝光采样，不能据此保证任意时刻、任意三维面的无碰撞。
- `device="gpu"` 用双精度 OpenCL 做移动边求交与面距离，CPU 整理事件和回执。默认 CPU 可独立复核。`report.requests` 给出零基笔组、局部起止曝光、原因和相关边名。保留失败记录，调用 `report.require()` 阻止冲突稿继续。Astra 对照前后原画重起形，重新计算中间画，用实际笔序再查并审看成片。引擎不调用模型或替画者决定意图。

## 同一组源笔

下面用两张石墨稿示范相同笔迹的平移。换成自己的画时用 `Work.open(path)` 读回原画。源稿必须只含独立落笔动作，画布、笔序、身份、材料、压力和采样对应保持一致。可选 owners 之外的笔在各原画之间必须相同。若有新画的形、换层或笔数改变，分段或使用完整面稿。不要伪造同名笔来通过检查。

```python
from tinghua.motion import SourceTake
from tinghua.painting import Painting
from tinghua.frames import redraw
from pathlib import Path

a = Painting("graphite", 128, 96)
b = Painting("graphite", 128, 96)
a.stroke("hb", None, [18, 32, 29, 26, 47, 31], 1., .6, owner="leaf", id="vein")
b.stroke("hb", None, [30, 38, 41, 32, 59, 37], 1., .6, owner="leaf", id="vein")
take = SourceTake({0: a, 6: b}, owners={"leaf"})
take.draw(3).save(Path("middle.th"), intent="检查叶脉位置")
redraw(Path("leaf-take"), len(take.query), take.draw)
```

原画编号从零开始时可直接把 draw 传给 redraw。其他起点用 `lambda i: take.draw(int(take.query[i]))`。输出目录使用新路径。默认 linear 只做对应插值。源笔的半宽按其原有独立采样线性过渡，笔序、颜色、压力、随机种子均取自原稿。

## 逐笔控制形变、连接和节奏

当一笔的弯曲、附着位置或局部节奏会影响动作时，在 SourceTake 中显式传入 motion。下面在上例的两张叶脉稿中各加一根支脉，根部在第一个控制点，沿主脉同一材料位置移动。两端的源稿保持原样。

```python
from copy import deepcopy
from tinghua.motion import Attachment, StrokeMotion

first, last = deepcopy(a), deepcopy(b)
for sheet, x, y in [(first, 18, 32), (last, 30, 38)]:
    sheet.stroke("hb", None, [x, y, x + 6, y + 9, x + 11, y + 12],
                 .7, .6, owner="leaf", id="branch")
spec = StrokeMotion(
    shapes={"branch": .6},
    rates={"branch": {6: .5}},
    attachments=(Attachment("branch", "vein", u=0., radius=10),),
    device="cpu",
)
trial = SourceTake({0: first, 6: last}, motion=spec)
print(trial.folds, trial.contacts)
middle = trial.draw(3)
```

- strength 是所有活动笔的默认形状权重，shapes 按笔覆盖。0 为逐点保形三次插值，1 为按笔段长度与展开方向重建并对齐控制点均值，中间值混合两种结果。段转过半圈或视角变化导致真实缩短时，复查中间画，必要时补原画。权重高的笔可能带偏端点。
- rates 按笔名和原画格号给出局部进度的导数，范围 0 到 2。默认 1 让进度照常通过，0 在该格停速。位置插值本身也可能在极值处减速。只为交代形状添加原画时，无须自动加停顿。停留多格仍由曝光安排。原生画具宽度维持原有线性过渡。
- Attachment 从子笔首端或末端（end=-1）接向母笔。u 取母笔首张原画归一化弧长上的位置。滑动时给出覆盖 active 首尾的 {格号: u}，沿该材料路径线性滑动。active=(起格, 末格) 含两端，默认全段。offset 为纸面方向的固定偏移。修正沿子笔弧长平滑减弱，到 radius 纸面单位归零。仅修改中间画，原画不合时需重画。支持有向链，每格一支子笔只接一个目标，循环关系不支持。contacts 逐项给出格号、子笔、修正前后距离。
- 四角有向面积非正时，folds 逐项报告格号、笔名、从零起算的小面号、修正前最小有向面积、是否修复。repair 默认开启，只在中间画局部收窄结构截面，保持中心线和画具宽度。结果可用于 surface().trace 和 bind。原画风险仍保留，检测不覆盖远处自交和遮挡。方向退化会要求重画。
- 显式 device="gpu" 使用 OpenCL 双精度计算逐笔轨迹、连接投影和笔面检查，缺少设备时报错。主机准备关键数据、排序依赖、合并截面限值。CPU 版本只需 NumPy。motion 单独使用，勿同时传入自定义 solver、groups 或 junctions。原有默认求解路径不变。

## 将原画中已有的装饰笔绑定到笔面

一支高光、排线或色纹明显贴着另一笔形变时，由 Astra 根据原画指定母笔。上例中若想把整支 branch 当作 vein 表面的纹理，可以重新取同一对原画试算。

```python
base = SourceTake({0: first, 6: last}, sections={"vein": 8},
                  motion=StrokeMotion(strength=.4, repair=True))
layer = base.decorate({"branch": "vein"}, device="cpu")
sample = layer.draw(3)
chart = layer.charts["branch"]
```

只在原画上把每个装饰笔采样点换算成母笔首帧弧长位置 u、带内横向比例 v、切向与法向的越界余量。余量用纸面单位记录，随局部方向旋转。chart 按原画、笔点、上述四个分量排列。相邻原画间插值这些局部量，在每格实际截面上重新落位。母笔急弯时，repair 会影响带内纹理。越界量大、母笔自交或分支很近时，先查看对应是否可信，必要时分段绑定。勿把只在端点接触的独立物体整笔绑定。

decorate 返回独立候选，保留原生笔序、颜色、压力、宽度和原画，替换所选装饰笔的中间画坐标。只支持一层，母笔和装饰笔必须是不同的活动源笔，不能让装饰笔同时承担其他连接约束。原始 take 的 contacts 和 folds 描述绑定前的结果。可用 device="gpu" 在 OpenCL 上批量取样，局部坐标拟合、时间插值与分段索引在主机处理。只在一张模板中新添笔时继续使用下文的 bind。

## 先认笔和联动关系，再换画法

Astra 按观察选活动源笔，判断哪些笔会联动。默认同一 owner 内计算。画稿可能按绘制部件命名，同一株植物的花、茎、叶就可能有三个 owner。确认它们联动时，用 groups 给每支活动笔指定组名，不必改原稿。不同物体交叉时应分组。分组限定可以相互借力的范围，组内可以相对变形。画面上暂时重合不足以确认永久接点。

每笔用原画上的纵向弧长比例 u 和横向位置 v 定位。v 从 -1 到 1，两侧是结构边界。sections 指定画纸单位下的结构半宽，可用正数、每个路径点的值或 SourceTake 每张原画各一行。默认 1 是中性的局部坐标尺度。结构半宽不会随换笔刷而变化。真实墨迹可越出这个带状面，急弯、透视缩短和自相交要复看。退化或折返导致方向不明时补画。

```python
take = SourceTake({0: a, 6: b}, groups={"vein": "leaf"}, sections={"vein": [1, 2, 1]})
strip = take.surface("vein")
left, right = strip.edges()
uv = [[.1, .5], [.4, .8], [.9, .5]]
oil = Painting("wet-oil", 128, 96)
oil.stroke("折", "#355542", a.actions[0]["xy"], 2, .6, id="vein", owner="leaf")
oil.stroke("挑", "#afca79", strip.trace(uv)[0].ravel().tolist(), .6, .5, id="light", owner="leaf")
styled = take.bind(oil, paths={"light": ("vein", uv)})
middle = styled.draw(3)
```

模板对齐完整原画。可以调换落笔顺序，同名笔沿用原路径，拆笔、重采样和附加纹理用 paths 声明母笔与局部坐标。每支活动笔必须被覆盖。模板其余笔固定在纸上，别遗漏应联动的纹理。bind 使用模板自己的笔宽、压力、颜料与笔序，动态笔宽另由原稿 draw 保留。换风格后逐格从空纸重画，分别复核运动、可读性与遮挡。新画稿改变了形体关系或没有对应依据时，另起原画。

## 从已有资料选一个求解器

基础接口只需 NumPy。下表的数值扩展使用现有的 atelier 可选依赖。给 SourceTake 增加 `solver=函数`，不用改画法。这些函数位于 tinghua.motion 下。

|已知条件|入口和取舍|
|---|---|
|简单的平移或短距离变化|linear。转角大时留意笔长缩短。|
|节奏未知，几张原画可读出旋转或往复|harmonic.predict 分离整体转动、笔内转动和周期。field.predict 还试衰减、冲量与两种频率。只在有观测支持时采用。|
|至少四张对应稿，分段缓入缓出|articulate.predict 尝试共刚分块与角度约束，适合干净稿和取整稿。poses.grouped 从点间距离估支点，试局部重描。poses.flexible 给未识别为刚体的部分补柔性形变，试复杂排线。三者都可能误认连接。|
|明确的抛体和固定法向|contact.observe 可报告冲量时刻和 unresolved。contact.rebound 需给出法向、误差容限和压缩画法，返回位置、宽度和报告。bounce.fit 仅用于已知单次弹跳的一批高度读数，须再检查残差。|

自定义函数接收 keys、xy、width、offsets、query 五个同名参数。K 张稿，P 个点，Q 个查询时刻。xy 形状为 (K,P,2)，width 为 (K,P) 的结构半宽，offsets 给每笔首下标并以 P 收尾。返回 (Q,P,2) 位置与 (Q,P) 正半宽。输入只读，原画位置和结构半宽必须原样返回。take.input["width"] 仅记录画稿笔宽供核对，数值扩展经宿主收到的是组内结构半宽。field.predict、articulate.predict 可用 `functools.partial(fn, device="gpu")` 选择 OpenCL。只有部分计算在 GPU，默认 CPU，无自动切换。

接点优先用 `SourceTake(..., junctions=[(("tip", 0), ("stem", 1))])` 按笔名与从零起的路径点号指定，兼容原展平点号。仅供已确认不能分离的点对。已知接点的投影只需 NumPy。junctions.suggest 需要 atelier 扩展中的 SciPy，只能指出持续重合的候选。若原画不支持连接，重新观察。

## 一张完整画和几张引导稿

部分引导稿的默认空间求解器需要 atelier 扩展中的 SciPy，也可以显式传入自己的 solver。完整覆盖或仅校验输入无需加载默认求解器。`GuideTake(complete, exposure, active_ids, guides, guide_solver=grouped)` 的 complete 是完整画，exposure 是它所在的原画格号，guides 是格号到稀疏画稿的映射。每张引导稿包含相同的引导笔，每个需要推算其余笔的组至少三支引导笔，全部给出的组直接采用对应轨迹。引导笔按 active_ids 中的相对顺序排列，在完整画格与原笔逐项一致。引导笔固定笔宽。先用 guide_solver 得到引导轨迹，再由默认 guided.predict 把其余笔分配到可能的运动区域。可传 solver 替换第二步。检查交叉处的细笔是否跟错对象，特别是支架与弹簧、船舱与帆。必要时把错跟的笔加入引导稿。

## 可以重新起形的面稿

- 继续使用 inbetween.Take 或 `tinghua between` 处理普通面稿。以下扩展读写 inbetween.freeze 生成的可编辑页面。用 thaw 读回，再用原画法重算可见笔、填色和遮挡。
- 一张有一个孔的完整面与另一张由两条直缝连接的两片互换时，试 `weave.weave(left, right, fractions, material="band", part="other")`。作者确认两个名字属于同一材料，整环每圈一条路径，分片按轮廓、缝、轮廓、缝排列。其余面各有一圈。换层的时间只是一项建议。
- 有一张新起形，先用 `g = observe(raw, aliases={"other":"band"}, materials=["band"])` 取材料外圈和可选内孔的等弧长点。再用 `revise(pages, g, at=t, aliases={"other":"band"}, solver="outline")`。pages 是严格递增的 (归一化时间, 页面) 列表，包含 0 到 1 之间的观测时刻 t。返回相同结构的新稿。存在的 0、1 端稿锁定。修订是拟合，观测格也需复看。需要逐笔锁定的原画应切成两段。
- outline 适合可信轮廓。calibrated 按估测误差限制形变，适合平常抖动。rough 额外处理异常点和时序不确定。三者共享相邻轮廓配准和薄板样条传播，可选 device="gpu"。自定义 solver(track, guides, *, at) 收到一个材料的 (时间, 轮廓列表, 全部笔点) 序列与观测轮廓，返回每格一个同形 float64 坐标数组。禁止同一材料同点裂开。
- 已知材料身份直接沿用。只有孤立线稿时，regions.partition 用布尔白纸掩膜做四连通分区，保留外围白纸。先辨认背景并标零，缺口可能让两个区域误连。缺失时 regions.suggest(previous,current) 可从两张等大、以零为背景的整数分区图，提出目标编号与旧编号的候选对。零表示未知。新露出的面尤其容易误认，不自动传色。

试画后看全幅、细节和前后格。关系变化和遮挡揭示始终由 Astra 判断。可交给 sequence.propose 记录候选，确认后再 accept。

## 同一张材料面承载多支笔

有材料坐标、支点或力的依据时，可以先求出共享的面，再按观察角度重画。画风、笔序、视角、主动形变的选择留给创作者。投影相交不能单独决定缝合。用 Band 保存静止与当前三维网格，Skin 只沿 Seam 指定的成对边连接。Skin.distances 是沿网格边的最短路，lift 按这个距离提拉。可用 to_data 和 from_data 保存与恢复。

下面是一张一角固定的小样。给每支笔保存一串材料坐标，分开记录哪个面、笔序和笔法。更换画风可以整组换笔。

```python
from tinghua.motion import solve_material
w = {
    "rows": 2, "cols": 2, "periodic": False,
    "points": [[x,y,z] for z in (0,.03) for y in (0,1) for x in (0,1)],
    "mass": [1.]*8, "fps": 30, "seconds": .2, "cycles": 6, "substeps": 4,
    "gravity": [0,-2,0], "damping": 1.,
    "pins": [{"ids":[2,6],"until":1., "shift":[[[0,0]],[[0,0]],[[0,0]]]}],
    "material": {"stretch":2e-7,"diagonal":1e-5,"through":1e-7,"shear":3e-7},
    "drive": [],
}
track = solve_material(w, device="cpu")
bad = track.inverted().any(axis=(1,2,3,4))
skin = track.skin(3, 1)
xyz = track.sample([[.1,.25],[.4,.5],[.72,.8]], 1, device="cpu")
```

- 数组 positions 顺序为帧、层、行、列、xyz。第 0 帧给出静止度量。两层质量均为正值。材料四项为轴向、对角、厚度与跨层斜撑的柔度。每项非负，越小越硬。统一模型单位，时间用秒。点编号按层、行、列展开。
- UV 为归一化行与列，周期列首尾相接。sample 返回每帧每个笔迹采样点的三维位置。Skin 采用反向列序来对齐三角形，对应 skin.point("sheet", 1-v, u)。每层独立成面，跨层约束保留厚度。周期网格至少三列。
- pins 的 shift 是相对初始位置的 xyz 三条时间曲线。各曲线以递增的 [时刻,数值] 给出，区间内平滑过渡。drive 的每项含 wave 曲线与逐顶点的 u、v 两个自然长度相对变化数组。可选 wind 含 x、y、z 曲线及 normal、skin 阻力系数。可选 ground 含 y、mu，另需 material.pad。求解过程中没有自由刚体、布料自碰撞响应和自动防翻面约束。
- solve_material 与 sample 可显式选 device="gpu"，需要 OpenCL 双精度。求解每张面用一个工作组，独立约束同批并行。小网格上先实测速度。三角形用 track.faces(layer) 取回。正交投影后可调用 tinghua.motion.visible_samples(笔点,遮挡三角形)，两者都按帧排列，最后一维是画面 x、y 和朝向观察者递增的深度。此项仅 GPU。按连续可见点拆分笔，短到无法落笔的部分另作判断。遮挡边界和粗笔覆盖需复看。
- inverted 是两层每个单元四角的有向体积符号检查。标出的格子要重新判断连接和显示哪一面，不能直接延用旧纹理。通过检查仍可能存在穿插。最后从材料坐标生成本格完整源笔，逐格回放。

### 极端折叠与厚度候选

先看原解。默认约定为列切向量叉乘行切向量指向第 1 层。反绕的整张材料传 orientation=-1，检查和重建沿用同一约定。inverted 不再以首帧的局部符号为准，首帧自身折坏也会被标出。固定边交叉时，先决定支点实际约束哪一层。仅在允许改变分层位置并能保留中面时，才考虑独立扩展。

```python
from tinghua.motion import corner_check, piercing_edges, fixed_crossings, contact_check
from tinghua.motion.thickness import reconstruct

path = solve_material(w, device="gpu", record_substeps=True)
fixed = fixed_crossings(path, [i for pin in w["pins"] if pin["until"] >= 0 for i in pin["ids"]])
local = corner_check(path, device="gpu")
crossed = piercing_edges(path)
audit = contact_check(path, method="additive")
# 下面仅演示试算。正常轨迹可直接沿用 path。
trial = reconstruct(path)
review = corner_check(trial.track, device="gpu")
contacts = contact_check(trial.track, method="tight")
```

- record_substeps 保存实际求解子步，fps 同比例提高。若最后只保留成片帧，还要复查抽取后各帧之间的直线路径。fixed_crossings 在指定 frame（默认 0）检查已固定且不共点的边界边对。固定点变化时传入该时刻有效的编号。
- corner_check 的 values 按帧、层、行、列、角排列。非正表示退化或反向。lower 是相邻状态直线运动时所有角三次有向量的 Bernstein 系数下界。非正只提示复查。角检查不覆盖单元内部所有位置。支持 CPU 和双精度 OpenCL。piercing_edges 在 GPU 上为每条横穿三角形内部的边最多给出一个例证，列为帧、两点、三点。共面和擦边要另查。
- 可选依赖 tinghua-engine[contact] 提供 CPU 上的 IPC Toolkit。contact_check 默认检查带侧壁的 shell。也可指定 surface 为 mid、inner、outer、layers。method=None 仅查静态，tight 或 additive 另查连续碰撞。intersections 记录静态相交帧。区间按起点编号，flagged 为初筛可疑，between 为细分中发现相交，unresolved 为仍未排除，skipped 为端点相交未查。clear 只针对实际检查的范围。细分不修改轨迹。默认只查材料自身。要单独查两张材料之间的接触，传入 other 和可选的 other_surface。
- reconstruct 独立调用，需双精度 OpenCL。对每对材料点保留中点，按相邻面法向和非关联三角形间距调整层方向和厚度。fraction 为厚度保留比例，clearance 为估计净空，cone_margin 为法向可行余量，weight 为方向调整权重。没有可行方向时停止。它不保证固定端点、外物接触、动力学或纹理正确。通过检查后再选用候选，重新计算遮挡并按材料坐标逐帧落笔。
- 净空估计只提供局部候选。翻面数减少时，相交数仍可能增加。若允许压薄，可对整段使用不同的 clearance_factor 分别试算。较小的系数会收紧厚度上限。对每个结果独立检查角方向、帧间下界和封边后的连续相交，复查 fraction 的最小值和分布、支点与笔群。即使没有相交，压缩超过材料允许范围也要放弃。保留原解，避免逐帧换系数引发跳动。

### 已知轨迹的外物如何托住材料面

由创作者先确定谁在主动运动、哪些接触应该发生、外形是否可由代理表示。没有足够依据时，先查看前后画和原相。仅当驱动方的运动已经确定，且允许忽略它受到的反作用时，才使用单向接触。碰撞体只参与计算，重绘仍用源笔和材料坐标。启用接触不会自动压薄或改写原始动作。

下面接续上方的小样 w，给出一个运动球面。外部驱动需提供初始状态及每个真实子步，单位与材料相同。这里只演示接口，接触间距应按物料尺度选择。

```python
import numpy as np
from tinghua.motion import SphereContact, sphere_check, contact_check, corner_check, solve_material

count = 1 + round(w["seconds"]*w["fps"])*w["substeps"]
centers = np.zeros((count,1,3))
centers[:,0,:2] = [.5,.5]
centers[:,0,2] = np.linspace(-.16,-.11,count)
support = SphereContact(centers, [.12], clearance=.002, friction=.2)
path = solve_material(w, device="gpu", record_substeps=True, contact=support)
gap = sphere_check(path, support, refine=True)
local = corner_check(path, device="gpu")
shell = contact_check(path, method="additive")
```

- SphereContact 的 centers 是时间、球编号、xyz，radii 是各球固定半径。sphere_check 返回逐状态最小净距 gap、最近的 sphere 和三角形 vertices。正值为分离，负值为穿入，不计求解缓冲量。lower 给出直线区间的保守下界。默认将可疑区间列入 unresolved。传 refine=True 时按需调用 CPU 上的 IPC Additive CCD，按真实半径复查并细分，between 表示发现中途相交。clear 要求各状态严格分离且无未决区间。连续贴合的零间距需要另行判断。
- 已有另一张同步 MaterialTrack 时，可从 tinghua.motion 导入 SurfaceContact，传 contact=SurfaceContact(driver, clearance=gap_size, friction=mu, surface="shell")。驱动面的帧率等于输出帧率乘子步数。正的 gap_size 是启动修正的距离。响应包括双向的点对三角形和边对边最近点。用 contact_check(path, other=driver, other_surface="shell", method="additive") 单独检查两面相交。两张面各自的自交、方向和间距要求仍要另验。
- 每子步在结构约束后按逆质量和重心权重分摊法向修正，摩擦抵消相对滑移，幅度不超过摩擦系数乘法向修正。固定点不移动。下一子步继承修正后的速度。两类响应都使用双精度 OpenCL。直接面配对的成本随两面的三角形数乘积增长，适合局部材料或小网格。
- 求解是离散的，接触带不保证最终净距。高速越过薄面、初态穿插、固定端点冲突或多处互相挤压可能失败。要同时检查实际子步与成片取样间的路径，复核没有牺牲动作和笔群。若有冲突，先检查接触关系或增加时间分辨率再求解。不可用图层遮盖代替修正。双向受力、反弹和自碰撞响应不在这个接口内。
