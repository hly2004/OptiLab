# OptiLab · 数值优化实验室

用可复现的 Python 实验研究优化算法。每个实验从一个数学问题出发，给出推导、可运行的代码和自动化测试。

**v0.1.0**　[第五课](lesson_05.md) · [算法源码](optilab/solver.py) · [24 组基准数据](assets/benchmark.csv) · [版本记录](CHANGELOG.md)

![交互式算法对比报告](assets/dashboard.png)

## 快速开始

在装有 Python 3.12 的 Windows 电脑上，双击 `start.cmd`。首次运行会按需创建虚拟环境并安装 NumPy。本地服务仅监听本机，关闭终端即可停止。选择函数，调整参数，点击「运行实验」。可拖动三维曲面，切换算法、播放进度和纵轴，导出结果 CSV。

也可以在项目根目录安装。Python 包支持 3.11 及以上版本，旧课程的固定依赖按 3.12 验证。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install ".[dev]"
.\.venv\Scripts\python.exe -m optilab --port 0
```

在其他终端使用对应 Python 解释器运行以下命令。

```bash
python -m optilab --export report.html
python benchmark.py
python -m pytest -q
```

离线 HTML 内嵌四组默认起点的结果，无需联网。自定义起点和重新计算请使用本地服务。仅运行优化器与网页可用 `pip install .`。本地服务用于个人实验，无需密钥，请勿直接暴露在公网。

## Python 接口

```python
from optilab import PROBLEMS, minimize

p = PROBLEMS["Rosenbrock"]
r = minimize(p.fun, p.grad, p.start, method="Damped Newton", hess=p.hess)
print(r.x, r.fun, r.status, r.iterations, r.nfev)
```

支持 `GD`、`Armijo`、`Newton`、`Damped Newton`、`BFGS` 和 `L-BFGS`。函数可接收任意维实向量，网页示例采用二维目标。仅 GD 使用固定步长 alpha。结果保留全部轨迹，长轨迹仅在网页传输时抽样。

## 实验 05 · 六种方法怎样走出狭长谷底？

从 (−1.2, 1) 出发，梯度容差为 1e−6，最多更新 50,000 次。GD 的步长取 0.001。

| 方法 | 更新 | 函数调用 | 梯度调用 | Hessian 调用 |
|---|---:|---:|---:|---:|
| GD | 32,076 | 32,077 | 32,077 | 0 |
| Armijo | 13,756 | 136,800 | 13,757 | 0 |
| Newton | 6 | 7 | 7 | 6 |
| Damped Newton | 21 | 29 | 22 | 21 |
| BFGS | 34 | 54 | 35 | 0 |
| L-BFGS | 673 | 701 | 674 | 0 |

回溯梯度法减少了更新次数，却增加了函数求值次数。换成 Himmelblau 函数，从原点出发的普通牛顿法会停在局部极大点。详细推导、计数规则和方法局限见[第五课](lesson_05.md)。

## 实验 04 · Rosenbrock 函数的非凸谷地

![不同步长的目标函数与梯度范数](assets/rosenbrock_rates.png)

步长从 0.00199 增加到 0.002，为什么临近最优点时反而出现振荡？从 Hessian 推导局部稳定条件，再用七组固定步长检验。

[中文推导和实验](lesson_04.md) · [等高线与三维曲面](assets/rosenbrock_valley.png) · [实验代码](experiment_04.py) · [结果 CSV](assets/rosenbrock.csv)

在项目根目录运行 `.\.venv\Scripts\python.exe experiment_04.py` 重新生成两张图和数据表。

## 实验 03 · 为什么轨迹折返，函数值仍然下降？

![梯度下降迭代轨迹及函数值](assets/descent.gif)

对 $f(x,y)=x^2+4y^2$ 取步长 0.2，纵坐标每一步都会变号，函数值却每次都缩小到原来的 36%。

[中文教程](lesson_03.md) · [二维等高线](assets/contours.png) · [三维曲面](assets/surface.png) · [可视化源码](visualize.py)

按下方说明安装或更新依赖后，运行 `.\.venv\Scripts\python.exe visualize.py` 即可生成全部图像。

## 实验 01 · 步长越大，下降越快吗？

对 $f(x)=x^\top x$，梯度为 $2x$。做一步梯度下降可得

$$x_1=(1-2\alpha)x_0,\qquad f(x_1)=(1-2\alpha)^2 f(x_0).$$

从 $x_0=(5,3)$ 出发，取 $\alpha=0.1$，手算得到 $x_1=(4,2.4)$，函数值从 34 降至 21.76。

## 实验 02 · 梯度下降何时停止？

[分步教程](lesson_02.md) · [通用固定步长算法](gradient_descent.py) · [步长对比实验](experiment_02.py) · [测试](tests/test_gradient_descent.py)

从同一个初始点出发，步长 0.1 和 0.9 都需要 73 步才能把梯度范数降到 $10^{-6}$ 以下。试着只看第一步的坐标，解释两条轨迹的区别。

```powershell
.\.venv\Scripts\python.exe experiment_02.py --alpha 0.1 0.9
```

## 在 Windows 上运行

在项目根目录打开 PowerShell。第一次从 GitHub 克隆后，用 Python 3.12 建立独立环境并安装依赖。已有 `.venv` 时只需执行第二行更新依赖。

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

用 `git diff` 查看修改，再用上面的测试命令检查自己的代码。
