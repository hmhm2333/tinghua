# 听画 · Tinghua

**0.3.0a9 · [GitHub 预发布版](https://github.com/hmhm2333/tinghua/releases/tag/v0.3.0-alpha.9)** · [临时笔法与试画](src/tinghua/guides/STUDIO.md) · [按问题找画法](src/tinghua/guides/PRACTICE.md) · [试画材](src/tinghua/guides/SAMPLES.md) · [从空纸作画](ATELIER.md) · [操作稿](ACTION_WORK.md)

**让 Agent 使用听画**　先运行 `tinghua skill`。需要独立技能目录时，用 `tinghua skill --export ./skills/tinghua` 导出同一份 [SKILL.md](src/tinghua/SKILL.md)。请按宿主约定选择新目录，不会覆盖已有 Skill 或自动修改宿主设置。安装引擎后可直接用 `from tinghua.frames import redraw` 做逐帧重绘与复验。

**给 Agent 一张画临摹**　让实际落笔的 Agent 打开原图。保存中稿后，运行 `tinghua review draft.th check.png`，打开 PNG 与原图对照。保留中稿，再在副本上修改。[看稿与接画](AGENT_GUIDE.md#临摹和看稿)里有两稿并排查看的方法。升级后，若宿主仍在使用以前导出的 Skill，请同步更新那份副本。

[English](README.md) · [Agent 第一笔](AGENT_GUIDE.md) · [笔刷与画法](examples/README.zh-CN.md) · [文件格式与协议](FORMAT.md)

**创作入口**　`tinghua guide practice` 可以只给画者一页观察。`tinghua guide vuillard --export reading --code` 另附可改的局部笔迹。需要人类原作时，另下载并解压[同版本原作包](https://github.com/hmhm2333/tinghua/releases/tag/v0.3.0-alpha.9)，追加 `--references references`。产品示例与接画演示不随导读交给画者。

想把几次落色沿同一路径调整，读 `tinghua guide passes`。想控制提按与顿挫，读 `tinghua guide pace`。相邻画之间想保留局部笔性，读 `tinghua guide continuity`。加 `--export study --code` 可以只带走这一页和可改源码。三项都不附图版。

**听画让人和 AI Agent 在同一张画上接着画。** 从白纸起笔，边画边看，改动满意后再保存。每一笔的路径、宽度、压感、颜色和顺序都保存在本地的 `.th` 作品里。

命令行、Python 和本地浏览器画台共用同一份作品。普通纸在 Windows 优先 OpenCL，在 macOS 优先 Metal。工作室需要 atelier 依赖和 GPU。Windows NVIDIA OpenCL 已实测，macOS Metal 待真机验收，Linux 暂无工作室后端。听画不绑定模型。

![海边花市接画前后。左图是红白条纹篷，右图换成蓝白篷，自行车旁多了一只打盹的橘猫。](assets/market-handoff.jpg)

*《海边花市的晴午》接画前后。* 接手的 Agent 拿到作品副本，读源笔和字符采样，改了遮阳篷的 878 笔，又添了 332 笔画橘猫和阳光。其余 17,909 笔的内容和顺序都保留了下来。

## 十分钟上手

内置示范画的是**蓝壶里的花**。上面的海边花市是另一次创作。安装后，离线示范不需要 GPU、账号或模型。听画不附带 AI 模型。

### 1. 安装

**动画开发版**　要使用本分支的[运动计算接口](src/tinghua/guides/MOTION.md)和 `tinghua between`，请在新虚拟环境中从当前源码目录运行 `python -m pip install .`，再读 `tinghua skill` 和 `tinghua guide motion`。下方的 Alpha 9 安装包尚未包含这些功能。

**从 Mac 开始**　下载同版 wheel 后，在下载目录使用 Python 3.12 或更高版本。普通纸可以用 CPU。Metal 支持仍在实验阶段，尚未完成 Mac 真机验证。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ./tinghua_engine-0.3.0a9-py3-none-any.whl
tinghua device --capabilities
tinghua demo flowers.th
tinghua desk flowers.th
```

按 Ctrl+C 关闭画台。要试工作室画材，在同一环境运行 `python -m pip install "./tinghua_engine-0.3.0a9-py3-none-any.whl[atelier]"`，再按下方的 [Metal 验收说明](examples/METAL.md) 实测。只用 CPU 画普通纸时，可先运行 `export TINGHUA_DEVICE=cpu`。

**Windows**　在 Windows 上准备 Python 3.12 和 PowerShell 7.4+。选下面一种方式，在同一个窗口继续。命令报错时先停下排查。

**使用 wheel。** 从 [GitHub Releases](https://github.com/hmhm2333/tinghua/releases/tag/v0.3.0-alpha.9) 下载 `tinghua_engine-0.3.0a9-py3-none-any.whl` 到空目录，在该目录执行以下命令。需要 uv 和可用的 NumPy 2.x 缓存或网络连接。只有 wheel 也能画。要离线查阅中文说明、示例和协议，请一起下载并解开同版本源码包。

```powershell
python -m venv --without-pip .venv
uv pip install --python .venv/Scripts/python.exe .\tinghua_engine-0.3.0a9-py3-none-any.whl
```

**从源码安装。** 如果已有源码，直接在 `pyproject.toml` 所在目录执行以下命令。pip 可能需要联网获取构建依赖和 NumPy。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
```

**检查安装。** 两条路径都在当前窗口执行这一步，PATH 的修改仅在该窗口有效。

```powershell
$env:Path = "$PWD\.venv\Scripts;$env:Path"
tinghua --help
tinghua device
```

**普通稿的渲染设备**　`tinghua device` 显示实际选择和原因。默认 `auto` 在 64 位 Windows 优先用支持双精度（`cl_khr_fp64`）和在线编译的 OpenCL GPU。缺少支持时用 NumPy。Windows 路径准备在 CPU，GPU 计算笔触覆盖、纹理和混色。单次小图可能花更多时间在驱动初始化上。用 `$env:TINGHUA_DEVICE = "cpu"` 强制 CPU，设为 `"gpu"` 时缺设备会报错，设为 `"auto"` 恢复。编译和运行错误会直接报告。遇到复演差异请保留原作，按下文比较。

### Mac 上验证 Metal（实验性）

在解开的同版源码目录中，用已有 Python 3.12 以上且安装了 `tinghua-engine[atelier]` 的环境运行 `python3 examples/check_metal.py`。也可以在具备 NumPy、SciPy 和 OpenCV 的环境中直接执行 `PYTHONPATH=src python3 examples/check_metal.py`。脚本强制使用 Metal，核对普通纸与 CPU 的结果，再从空纸逐张检查 15 种画材的笔中状态、终帧和重开。测试文件仅写入临时目录。详细内核检查见[验收说明](examples/METAL.md)。

Mac 上 `auto` 和 `gpu` 首选 Metal，`metal` 锁定该后端，`opencl` 可显式试用系统 OpenCL。普通纸用 CPU 计算双精度覆盖和纹理，Metal 负责按顺序混色。工作室用 Metal 计算笔触接触和相应材质内核，仍有 CPU 步骤。旧版非工作室的特殊纸张需要双精度，在 `auto` 下用 CPU。没有 Metal 设备时只有普通稿的 `auto` 可转 CPU。编译、运行或像素复演失败都会报错。跨设备重开请用副本，尚未核实 Mac 实机效果、性能及与 Windows 的像素一致性。

### 可选画材与画法

普通稿可直接跳到第二步。试高级画材时，在上面的环境中加装 `atelier`，包含 SciPy 和 OpenCV。以下命令在下载 wheel 的目录执行。源码用户改用 `python -m pip install ".[atelier]"`。

```powershell
uv pip install --python .venv/Scripts/python.exe ".\tinghua_engine-0.3.0a9-py3-none-any.whl[atelier]"
tinghua guide practice
tinghua sample wet-oil contact.png
tinghua swatch monet light.png
tinghua guide wash-ink
tinghua sample wash-ink wash.png
tinghua new-work paper.th --atelier ink --design 360 240
tinghua review paper.th blank.png
```

`sample` 试一种材料的接触，`swatch` 试一种观察和落笔方法。`tinghua studies` 列出 15 种画材选项和 7 组画法。每个预设都能单用、改写或舍弃。画材接触用 GPU，部分材料响应和显色仍用 CPU。没有等价设备时可以用 `review` 查看已存稿，不能在 CPU 上重画这些材料。14 种可调设计尺寸，固定二倍采样。双面回印使用两张配准的 480 × 360 纸面。

**接手已有稿。** `new` 或 `demo` 建的画用下文的 `agent`。`new-work` 或 `Painting.save` 的操作稿用 `work`。运行 `tinghua work --schema` 查看协议，试试 `'{"op":"index"}' | tinghua work paper.th`。要拿到普通稿的操作稿副本，在第二步完成后执行 `tinghua new-work study.th --from-sheet still.th`。保留原文件才能保留旧历史。0.2 不能读新格式。旧安装步骤和下载见[0.2 版](https://github.com/hmhm2333/tinghua/releases/tag/v0.2.0-alpha.3)。

### 2. 新建白纸，另画一幅静物

请用未占用的文件名。先把空白的 `sketch.th` 留给后面的画台，再让 `demo` 新建一份独立的静物画 `still.th`。

```powershell
tinghua new sketch.th
tinghua demo still.th
tinghua export still.th --output still.png
```

打开 `still.png`，看看蓝壶左上方的红花。整幅图有 168 笔，导出尺寸为 960 × 720。接下来一直用这个 PowerShell 窗口。

想自己从白纸画起，可以先试[第一笔青叶](AGENT_GUIDE.md)。它会新建独立的 `leaf.th`。

### 3. 让 Agent 提议改三笔

这次由你担任宿主，负责选择作品和决定是否保存。先列出可用工具，读取红花所在的 `poppy` 组，核对两次读取的版本一致，再看前三笔的编号和颜色。

```powershell
(tinghua agent --schema | ConvertFrom-Json).tools.name
$start = '{"op":"index"}' | tinghua agent still.th | ConvertFrom-Json
$flower = '{"op":"strokes","groups":["poppy"]}' | tinghua agent still.th | ConvertFrom-Json
if ($flower.current -ne $start.current) { throw 'Read the work again' }
$flower.strokes | Select-Object -First 3 id, rgb | Format-Table
```

下面用一份示例回复模拟 Agent 的提议，给这三笔换上深浅不同的紫色。版本号和输出位置由宿主提供。

```powershell
$edits = @(
    @{ id = 'still-123'; rgb = @(92, 46, 150) }
    @{ id = 'still-124'; rgb = @(141, 93, 223) }
    @{ id = 'still-125'; rgb = @(180, 138, 247) }
)
$trial = @{ op = 'preview'; current = $start.current; edits = $edits } |
    ConvertTo-Json -Depth 8 -Compress | tinghua agent still.th --output trial.png | ConvertFrom-Json
$trial.changes | Format-List
```

对照 `still.png` 和 `trial.png`，红花左上方应该多了一片紫色。`edited` 会列出三笔，`pixels` 应大于零。**不喜欢就停在这里。** 此时 `still.th` 还没变。

### 4. 满意再保存

沿用刚才的修改、版本号 `current` 和确认值 `confirm`。保存后，下一条导出命令会重新打开作品，再核对保存的像素与试稿是否一致。历史中应有 0 和 1 两个快照。

```powershell
$saved = @{ op = 'accept'; current = $start.current; edits = $edits; confirm = $trial.confirm } |
    ConvertTo-Json -Depth 8 -Compress | tinghua agent still.th --allow-accept | ConvertFrom-Json
$after = tinghua export still.th --output after.png | ConvertFrom-Json
if ($after.rgb_sha256 -ne $trial.view.rgb_sha256) { throw 'Check the saved painting' }
tinghua history still.th
```

想撤销再重做，可以依次使用上一步返回的版本号。

```powershell
$back = tinghua undo still.th --if-current $saved.current | ConvertFrom-Json
tinghua redo still.th --if-current $back.current
```

保存、撤销或重做后都要重读作品。如果遇到 `Conflict`，请丢弃旧提案，按新版本重新决定怎么改、重新试画。不要给旧回复换个版本号直接提交。

### 5. 换个窗口继续

回到创建作品的目录。直接使用虚拟环境中的命令即可。下面的操作不需要上个窗口里的变量。请使用新的输出文件名。

```powershell
.\.venv\Scripts\tinghua.exe history still.th
.\.venv\Scripts\tinghua.exe export still.th --output reopened.png
```

要继续使用下文的短命令，请重新执行第一步中的 PATH 设置。

## 接入自己的 Agent

沿用上面的例子，只把第三步中允许分享的笔号和颜色交给 Agent。可以这样说：“把这三笔改成深浅不同的紫色，最亮的一笔仍然最亮。只返回 JSON 数组，每项只写 `id` 和 `rgb`。”核对笔号及颜色值（0 到 255 的整数），再把数据填进 `$edits`。不要把来宾的回复当作代码执行。

- **宿主选文件。** 只打开可信的本地作品，预先确定允许改哪些笔和 PNG 输出位置。每次用 `tinghua agent still.th` 从标准输入读一个 JSON 对象，或用 `--request request.json` 读 UTF-8 文件。工具名填入顶层 `op`，其余参数与它同级。失败时命令以非零状态退出，并向标准错误输出 JSON。
- **来宾提方案。** `tinghua/1` 默认提供 `index`、`strokes`、`view` 和 `preview`。`view` 默认返回字符采样和色表。加 `--output view.png` 后，宿主可按授权把图片交给视觉模型。查询工具和导出 PNG 都不会自动把图片发给模型。
- **宿主做审批。** 分组筛选只限制读取结果，宿主还要核对回复是否越界。[宿主示例](examples/agent_handoff.py)把改色范围限定为一组，在源码根目录运行 `python examples/agent_handoff.py --help` 可查看用法。只有可信宿主才能开启 `--allow-accept`。确认值用来核对提案，是否批准由人或获授权的宿主决定。

`edit` 可以保留原笔的遮挡顺序。`add` 要指定插在某笔之前 `before`、之后 `after` 或最上层 `top: true`。CLI 单次最多读取 8 MiB 的 JSON 请求或完整笔录。总笔数和单次编辑笔数没有固定上限。大批量操作可分批确认或改用 Python，仍受内存和[存储限制](FORMAT.md)约束。

## 可选的浏览器画台

打开第二步留下的白纸。已有作品可以直接打开，跳过 `new`。

```powershell
tinghua desk sketch.th
```

在默认白纸上输入「画一瓶花」。等红花出现，输入「把红花改成紫色」。也可以再说「把紫花改成红色」。离线示范支持这三句。点击画纸能插入坐标。想停笔时可以暂停，之后继续画，或者点击**保留所见**。直接关闭网页不会保存试稿。

把同一份画交出去之前，先保留试稿。等对方保存后，在原画台点**更多 → 重新载入**。两边同时改动时，旧稿会被拒绝保存。**放弃并重载**会丢掉本地试稿。每份作品只用一个活动页面，轮流写入。

画台只监听本机回环地址。加 `--no-browser` 可只打印地址，用 Ctrl+C 结束进程。普通纸的简单笔迹和 15 种工作室画材都支持在画面最上层逐段落笔。暂停时可以保存已画到的位置，也可继续收锋。已保存的作品可在「更多 → 逐笔回放」只读观看。改色、删笔、压印动作以及已保存的半笔在回放时整体生效。含半笔或新增水量参数的作品可能需要新版才能重开。运行 `tinghua guide ink` 查看清水、载色和续洇的用法。使用 `--whole-strokes` 逐笔看，或 `--batch 3` 每次看三条修改。

从源码目录用一张默认空白纸试试 `tinghua desk sketch.th --stream-painter examples/stream_painter.py`。输入一句话，示例会画一只飞鸟。画者先提交左翼，等画台返回实际画面和源笔后，才从左翼末端接出右翼。这是固定的协议示范。接入自己的程序前先阅读[往返协议](FORMAT.md#live-drawing)。

自由描述需要另接可信画者，例如 `tinghua desk sketch.th --painter my_painter.py`。这段程序以你的权限运行，每次提交时会收到原话、整幅 PNG 和当前所有源笔，包括被遮住的笔。请先核对数据去向，详见[画者协议](FORMAT.md)。

## 定位、导出与复演

```powershell
tinghua pick still.th 151 113
tinghua new tall.th --design 360 640 --pixels 1080 1920
tinghua export still.th --pixels 2880 2160 --output print.png
```

- `pick` 按笔的几何位置查找，可能返回多组，也可能选中被遮住的笔。左上角是原点，向右为 x，向下为 y。默认画幅为 480 × 360 个设计单位，像素宽高默认各为两倍。长宽比不同时等比居中留白。
- `export` 直接导出已存像素。指定 `--pixels` 会按新尺寸重新渲染源笔，原作不变。用 `history` 查快照编号，再用 `--version` 指定要导出的快照。
- 本机复演和已存画面不一致时，运行 `tinghua compare still.th --output comparison`，对照新目录中的 `saved.png` 和 `local.png`。要单独保留本机效果，运行 `tinghua copy still.th --output local.th --confirm PROOF`，把 `PROOF` 换成此次比较返回的 `confirm`。需要改变尺寸时，两条命令都要带上相同的 `--pixels W H`。副本从一个快照起步。

要替换完整笔录，运行 `tinghua score still.th`，保留 `current`，只把改过的 `score` 数组存成 UTF-8 的 `edit.json`。未改动的笔保留编号和顺序。运行 `tinghua preview still.th edit.json --if-current TOKEN --output full.png`，用刚才的 `current` 替换 `TOKEN`。看过试稿后，沿用同一个版本号，把试画返回的 `confirm` 填入 `PROOF`，再运行 `tinghua apply still.th edit.json --if-current TOKEN --confirm PROOF`。

## 用 Python 自己落一笔

保存为 `reed.py`，运行 `python reed.py`。看到提示后先看 `reed.png`。输入 `yes` 保留这一笔，最后会读出 1，其他输入放弃试稿，读出 0。

```python
from tinghua.agent import session
from tinghua.brush import Stroke
from tinghua.model import Canvas
from tinghua.sheet import Sheet

canvas = Canvas(360, 640, pixels=(1080, 1920))
paper = Sheet.create("reed.th", canvas=canvas)
line = canvas.mark("tip", "reed", (60, 610, 81, 534, 135, 470),
                   w=(4, 2, 0.4), p=(0.5, 0.9, 0.2), pen="dry")
trial = paper.preview([Stroke(line, (49, 106, 87))])
trial.export("reed.png")
if input("Keep reed.png? [yes/no] ") == "yes":
    paper.accept(trial)
else:
    paper.reject(trial)

with session("reed.th") as call:
    info = call({"op": "index"})
    view = call({"op": "view", "box": [40, 450, 150, 630]})
    assert info["current"] == view["current"]
    print(info["count"])
```

单次调用可用 `tinghua.agent.handle`。对同一文件连续调用时可用 `session`，并核对每次读取的 `current`。移动文件前先关闭会话。

## 当前边界

用 `tinghua device --capabilities` 分别检查普通纸与工作室的设备资格。此命令只探测设备。Linux 普通纸默认用 CPU，显式设 `TINGHUA_DEVICE=opencl` 可试用支持双精度的 OpenCL。只使用可信的本地文件。复制或同步作品前先关闭它。`.th` 可能保留旧分支和被遮挡的笔。

当前源码支持普通稿、材质稿与可编辑操作稿，详见[格式说明](FORMAT.md)。

## 许可与贡献

[MIT 许可](LICENSE) · [作品与依赖说明](NOTICE.md) · [测试与贡献](CONTRIBUTING.md)
