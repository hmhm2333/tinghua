# Metal on macOS · 真机验收

在同版源码目录运行。使用 Python 3.12 以上及已有 NumPy、SciPy 和 OpenCV。用已安装的同版工作室包时，去掉 `PYTHONPATH=src`。在同一台 Mac 上保留终端完整输出。

```sh
PYTHONPATH=src python3 -m tinghua device --capabilities
PYTHONPATH=src TINGHUA_DEVICE=gpu python3 -m unittest discover -s tests -p 'test_metal*.py' -v
PYTHONPATH=src python3 examples/check_metal.py
```

1. 检查默认选择和实际设备名。应在普通纸和工作室两栏看到 `metal`。这步只做枚举。
2. 原生测试必须通过且无跳过。检查真实设备的内存往返、内核编译、计算管线、重叠笔迹累加与量化，以及普通纸和 CPU 的像素一致性。单独通过模拟测试不够。
3. 最后一条命令强制 Metal。逐项核对临时作品的笔内位置、完成显示和保存重开。宣纸含续洇，湿宣含零水量，双面压印含合压。最终应看到 `PASS  plain and 15 studio materials on Metal`。若出错，请记录最后一种画材与完整异常。
4. 单机自洽不能证明跨设备一致。另取一份已关闭的 Windows 原画副本，在 Mac 用 `TINGHUA_DEVICE=metal python3 -m tinghua desk copy.th` 打开、回放，再从空白另画。若像素校验失败，保留原件与报错。不要覆盖原画或放宽校验。

演示与测试不会安装依赖。上述检查不衡量渲染吞吐或画台帧率。
