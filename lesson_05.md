# 第五课 · 如何比较优化方法

打开 [solver.py](optilab/solver.py) 和 [基准数据](assets/benchmark.csv)。从同一个起点出发，记录每种方法的方向、步长、目标值与计算次数。原有课程的 `gradient_descent.py` 保留作教学参考，统一接口位于 `optilab` 包。

## 1　从二阶近似得到牛顿方向

在当前点记 $g=\nabla f(x)$、$H=\nabla^2 f(x)$。二阶模型为

$$m(p)=f(x)+g^Tp+\tfrac12 p^THp.$$

令模型梯度为零得到 $Hp=-g$。当 $H$ 正定时，这是模型的唯一极小点，且 $g^Tp=-p^THp<0$。代码用 `np.linalg.solve` 求解线性方程组。普通牛顿法总取整步，矩阵奇异时停止。

在网页中选择 Himmelblau 函数和起点 $(0,0)$。此处 Hessian 为对角阵，对角元素是 −42 和 −26。普通牛顿法经过 4 次更新到达函数值约 181.62 的局部极大点。选择阻尼牛顿法，第一次 Cholesky 分解失败后改走负梯度方向，最终在 6 次更新后到达局部极小点。

## 2　用回溯决定步长

给定下降方向 $p$，从 $t=1$ 开始，直至满足

$$f(x+tp)\le f(x)+10^{-4}t g^Tp.$$

每次失败就将步长减半，最多试探 50 次。`Armijo` 始终使用负梯度；`Damped Newton` 优先使用正定 Hessian 对应的牛顿方向。非正定或非下降时回退到负梯度。`fallbacks` 记录回退次数。Rosenbrock 默认实验中，回溯梯度法虽然更新次数更少，但函数调用次数比固定步长 GD 更多。

## 3　用历史信息估计曲率

令 $s=x_{k+1}-x_k$、$y=g_{k+1}-g_k$，希望逆 Hessian 近似 $B$ 满足割线方程 $B_{k+1}y=s$。记 $\rho=1/(s^Ty)$，BFGS 的逆更新为

$$B_{k+1}=(I-\rho sy^T)B_k(I-\rho ys^T)+\rho ss^T.$$

实现将公式展开为矩阵向量乘法与外积，更新成本为 $O(n^2)$。L-BFGS 用双循环递推计算 $B_kg$，默认保留最近 8 对向量，方向计算的存储与时间为 $O(mn)$。求解器另外保留完整轨迹，轨迹占用 $O(kn)$。

两种方法都只使用 Armijo 回溯，未强制 Wolfe 曲率条件，故当 $s^Ty\le10^{-12}\|s\|\|y\|$ 时跳过更新。此实现中 L-BFGS 在二维 Rosenbrock 上用了 673 步，不能据此判断其在高维问题上的相对性能。

## 4　读懂基准表

`python benchmark.py` 对四个函数、六种算法各运行三次。`ms` 为同一台机器上的求解耗时中位数，包含轨迹记录，不含绘图、终点分类和文件写入。网页报告记录单次耗时。不同硬件和数值库的耗时及末位数字可能变化。

- `nfev` 包括初始目标和被回溯拒绝的试探。`njev` 包括初始梯度。`nhev` 只统计求解过程中的 Hessian 计算。
- `converged` 表示梯度二范数不超过容差。报告对达标点另算 Hessian，以特征值和 ±1e−9 比较，进行极小、极大、鞍点或曲率未决的数值判断。它不能证明全局最优。
- `iteration_limit` 表示预算用完。`singular`、`numeric_error`、`stalled`、`line_search_failed` 分别表示奇异矩阵、数值异常、浮点停滞、回溯失败。异常退出时保留最后一个有效点。
- 网页的迭代轴使用 log(1+k)。长轨迹只画部分迭代点，右侧纵轴以 1e−16 为显示下限，极端的曲面外轨迹可能被裁剪。精确数据请读 `Result.history`、`values`、`grad_norms` 和 `steps`。

## 5　自己复现

```python
from optilab import METHODS, PROBLEMS, minimize

p = PROBLEMS["Himmelblau"]
for method in METHODS:
    r = minimize(p.fun, p.grad, p.start, hess=p.hess, method=method, alpha=p.alpha)
    print(method, r.status, r.iterations, r.fun, r.fallbacks)
```

独立练习：分别把 L-BFGS 的 `memory` 设为 1、3、8 和 15，固定起点与容差，比较函数求值和存储成本。先写下预测，再实测。
