# OptiLab

用可复现的 Python 实验研究优化算法。每个实验从一个数学问题出发，给出推导、可运行的代码和自动化测试。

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
