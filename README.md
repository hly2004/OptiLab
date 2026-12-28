# OptiLab

用可复现的 Python 实验研究优化算法。每个实验从一个数学问题出发，给出推导、可运行的代码和自动化测试。

## 实验 01 · 步长越大，下降越快吗？

对 $f(x)=x^\top x$，梯度为 $2x$。做一步梯度下降可得

$$x_1=(1-2\alpha)x_0,\qquad f(x_1)=(1-2\alpha)^2 f(x_0).$$

从 $x_0=(5,3)$ 出发，取 $\alpha=0.1$，手算得到 $x_1=(4,2.4)$，函数值从 34 降至 21.76。

## 在 Windows 上运行

在项目根目录打开 PowerShell。第一次从 GitHub 克隆后，用 Python 3.12 建立独立环境并安装依赖。已有配置好的 `.venv` 时跳过这两行。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

运行 [实验](first_step.py) 和 [测试](tests/test_first_step.py)。

```powershell
.\.venv\Scripts\python.exe first_step.py
.\.venv\Scripts\python.exe -m pytest -q
```

## 自己动手

1. 把 `first_step.py` 中的 `alpha = 0.1` 分别改成 0.5、0.9、1.0 和 1.1。每次先预测结果，再运行脚本。
2. 比较步长 0.1 和 0.9。为什么两次的函数值相同，位置却不同？
3. 在测试文件里加一个例子，验证步长 1.1 会让非零起点的函数值增大。

用 `git diff` 查看修改。下一个实验将记录多次迭代的轨迹，并用闭式解验证每一步。
