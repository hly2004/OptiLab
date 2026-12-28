# 实验 03 · 轨迹在折返，函数值为何一直下降？

![迭代位置与目标函数值同步变化](assets/descent.gif)

左图的白圈标出当前点，星标是原点。右图与左图同步，纵轴为对数刻度。先观察前 3 步，再按下面的顺序阅读 [visualize.py](visualize.py)。所有代码片段都来自同一个实验，可以在项目根目录的 Python 交互环境中依次试运行。

## 1　预测第一步，再调用上一课的算法

取 $f(x,y)=x^2+4y^2$，梯度为 $(2x,8y)$。从 $(5,3)$ 出发，步长 $\alpha=0.2$，第一步得到 $(5,3)-0.2(10,24)=(3,-1.8)$。此时函数值从 61 降至 21.96。

```python
from visualize import experiment, grid, draw_2d, draw_3d
import matplotlib.pyplot as plt

result = experiment()
print(result.history[:3])
print(result.values[:3])
```

坐标更新规律是 $x_{k+1}=0.6x_k$、$y_{k+1}=-0.6y_k$。因此 $y$ 每次变号，平方后符号消失，两项都乘以 $0.36$。

$$f_k=61(0.36)^k,\qquad \log f_k=\log 61+k\log 0.36.$$

这就解释了右图的直线。上节课的球面函数在各方向曲率相同，本次两个方向的曲率分别为 2 和 8，使用同一步长会产生不同的运动方向。

## 2　把平面变成网格

先运行一个只有 9 个点的例子。

```python
X, Y, Z = grid(3)
print(X, Y, Z, sep="\n")
```

`np.meshgrid` 把一列横坐标和一列纵坐标配成所有可能的点。数组中的行对应 $y$，列对应 $x$。例如第一行第三列对应 $(6,-4)$，高度为 $36+64=100$。把点数改为 241，图形就会平滑得多。

## 3　画等高线并叠加轨迹

固定高度 $c>0$，等高线 $x^2+4y^2=c$ 是椭圆，两个半轴分别为 $\sqrt c$ 和 $\sqrt c/2$。用等比例坐标轴保留真实形状。

```python
X, Y, Z = grid()
fig, ax = plt.subplots()
ax.contourf(X, Y, Z, levels=30)
ax.contour(X, Y, Z, levels=[4, 16, 36], colors="white")
x, y = result.history.T
ax.plot(x, y, "o-", color="tomato")
ax.set_aspect("equal")
fig.savefig("practice_2d.png")
plt.close(fig)
```

![等高线、轨迹与对数曲线](assets/contours.png)

红点代表真正计算过的位置，直线段只表示更新顺序。注意后期各点在左图几乎重叠，右图仍然可以分辨误差变化。

## 4　把轨迹抬到三维曲面上

```python
fig = plt.figure()
ax = fig.add_subplot(projection="3d")
ax.plot_surface(X, Y, Z, cmap="viridis", alpha=0.6)
ax.plot(x, y, result.values, "o-", color="tomato")
fig.savefig("practice_3d.png")
plt.close(fig)
```

第三个坐标取每一步的目标函数值。红点位于曲面上，点之间的直线是弦。正式图将等高线投影到 $z=-25$ 的平面，方便看清底部，实际最小值仍为 0。

![二次曲面上的梯度下降](assets/surface.png)

## 5　把一次绘图变成多帧动画

```python
fig, update = draw_2d(result)
update(3)
fig.savefig("practice_frame_03.png")
plt.close(fig)
```

读 `draw_2d` 中的 `update(k)`。第 3 帧包含起点和 3 次更新，所以切片要写成 `history[:k + 1]`。每帧只改变折线、标记与数字，背景和坐标范围固定。最后由 `FuncAnimation` 调用更新函数，`PillowWriter` 把结果存为循环 GIF。开头几步和最后一帧停留较久，便于观察。

## 6　复现与验证

在项目根目录的 PowerShell 中运行。新克隆项目时先按 [README](README.md) 创建虚拟环境。

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe visualize.py
.\.venv\Scripts\python.exe -m pytest -q
```

脚本会重新生成 `assets/` 里的三份图像。预期输出为 35 个点，其中包含起点和 34 次更新。[测试](tests/test_visualize.py) 会对照闭式解检查轨迹、曲面高度和动画同步情况。

**练习** 在交互环境里用 `gradient_descent(quadratic, gradient, [5, 3], alpha=0.1)` 代替第一步的 `experiment()`，所需函数可用 `from visualize import gradient_descent, quadratic, gradient` 导入。重跑第 3 步的练习代码。先推导两个坐标各自的乘数，再看看轨迹是否跨过横轴。
