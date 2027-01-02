# 选装加速实现

只用于 Windows x64、支持 AVX2 和 FMA 的处理器。需要本地 LLVM MinGW 的 clang++，脚本不安装工具。OpenCL 路径另需支持双精度的 GPU 和驱动。基础包不加载 DLL，不探测硬件或降级。扩展源码随开发仓库提供，不随基础 wheel 分发。

在仓库根目录用 PowerShell 7 编译到新目录。编译器和输出位置均由调用者指定。输出包含带哈希记录的本地构建文件。请仅导入自己编译且信任的目录。

```powershell
./extensions/build-motion.ps1 -Compiler $compiler -Destination $newFolder
```

在可信的本地 Python 脚本中导入。new_folder 指以上新目录，drawings 是格号到同笔原稿的字典。pages、g 和 t 见 `tinghua guide motion`。

```python
import sys
sys.path.insert(0, str(new_folder))
import tinghua_fast
from tinghua.motion import SourceTake, revise

take = SourceTake(drawings, solver=tinghua_fast.grouped)
updated = revise(pages, g, at=t, device=tinghua_fast.cpu)
gpu_version = revise(pages, g, at=t, device=tinghua_fast.opencl)
```

- grouped 是 poses.grouped 的原生变体，支持 4 到 32 张原画。点对索引用 32 位整数，计算中有平方级内存开销。仅对已校验的短段调用，先拆分过大笔群。第一个参数是整组对应原稿，无需画关节。
- cpu 用私有工作线程和向量指令批算薄板样条。opencl 直接调用 Windows OpenCL，分块提交双精度点位，查表加多项式求径向对数。两者只替换最后的坐标求值，共用正文里的配准和拟合。
- 可移植调用是 poses.grouped 和 revise 的默认 CPU。已有听画 OpenCL 求值器用 `device="gpu"`。不同实现有浮点尾差，须用实际材料复画。
- Windows 构建与一般 Python 测试分开验证。调用本地程序或加载模块的权限来自宿主，不接受画稿或 JSON 内的动态代码及库路径。
