# 实验 02 · 从一步更新到完整的梯度下降

先打开 [上次的单步更新](first_step.py)，再打开 [本次的算法](gradient_descent.py)。读代码时先找 `x = x - alpha * g`，再看循环为什么停下来。

## 1　为什么沿负梯度走？

在当前点 $x$ 记 $g=\nabla f(x)$。对可微函数，在单位方向 $d$ 上走一小步 $t>0$，有

$$f(x+td)=f(x)+t g^\top d+o(t).$$

由柯西–施瓦茨不等式，$g^\top d\ge -\|g\|_2$。当 $g\ne 0$ 时，取 $d=-g/\|g\|_2$ 达到下界。于是欧氏距离下，负梯度给出局部一阶下降最快的方向。令 $t=\alpha\|g\|_2$，得到

$$x_{k+1}=x_k-\alpha\nabla f(x_k).$$

固定的是系数 $\alpha$。实际位移长度还取决于梯度大小。这个推导只描述局部变化，步子过大也会使函数值上升。

## 2　先在纸上预测程序输出

令 $f(x)=x^\top x$，则 $\nabla f(x)=2x$。记 $q=1-2\alpha$，从 $x_0=(5,3)$ 出发有

$$x_k=q^k x_0,\qquad f(x_k)=34q^{2k},\qquad \|\nabla f(x_k)\|_2=2\sqrt{34}|q|^k.$$

| 步长 | 每步坐标乘数 | 轨迹 | 达到梯度范数不超过 1e-6 所需步数 |
|---:|---:|---|---:|
| 0.1 | 0.8 | 从同一侧靠近原点 | 73 |
| 0.5 | 0 | 一步到原点 | 1 |
| 0.9 | −0.8 | 交替越过原点 | 73 |
| 1.0 | −1 | 在两点间往返 | 100 步仍未达标 |
| 1.1 | −1.2 | 离原点越来越远 | 100 步仍未达标 |

对这个函数和非零起点，收敛当且仅当 $|q|<1$，即 $0<\alpha<1$。换函数后要重新分析。

**为什么恰好是 73 步？** 取 $\alpha=0.1$，解 $2\sqrt{34}(0.8)^k\le 10^{-6}$。因为 $\log(0.8)<0$，除以它时不等号要反向。满足条件的最小整数为

$$k=\left\lceil\frac{\log(10^{-6}/(2\sqrt{34}))}{\log(0.8)}\right\rceil=73.$$

## 3　把递推式翻译成循环

先在 Python 里试一段只更新两次的代码。

```python
import numpy as np

x = np.array([5.0, 3.0])
for k in range(2):
    g = 2 * x
    x = x - 0.1 * g
    print(k + 1, x, x @ x)
```

第一步得到 $(4,2.4)$，函数值为 21.76。第二步得到 $(3.2,1.92)$，函数值为 13.9264。

接着读 [gradient_descent.py](gradient_descent.py) 中的四段循环。每次进入循环时，变量 `k` 就是已经完成的更新次数。

1. **计算**。把写死的 `2 * x` 换成 `grad(x)`，这样同一个循环也能优化别的函数。用 `hypot(*g)` 计算向量的欧氏范数。
2. **记录**。保存坐标副本、函数值和梯度范数。第 0 行是起点，73 次更新留下 74 行。
3. **判断**。梯度范数不超过 `tol` 就达标。用完 `max_iter` 次更新也必须停，所以要通过 `converged` 区分结果。对于非凸函数，梯度小也可能出现在鞍点附近。
4. **更新**。只有还需继续时才执行递推式。`range(max_iter + 1)` 让最后一次更新的结果也能被检查。

## 4　亲自验证停止条件

在项目根目录的 PowerShell 中运行以下命令。先比较 72 和 73 步，观察最后一行的梯度范数和开头的 `converged`。

```powershell
.\.venv\Scripts\python.exe experiment_02.py --alpha 0.1 --max-iter 72
.\.venv\Scripts\python.exe experiment_02.py --alpha 0.1 --max-iter 73
.\.venv\Scripts\python.exe experiment_02.py
.\.venv\Scripts\python.exe -m pytest -q
```

[测试](tests/test_gradient_descent.py) 用闭式解检查每一行，也用最小点为 $(1,-2)$ 的另一个二次函数检查算法能否复用。

## 5　练习与提交

试着预测步长 0.25 和 0.75 的迭代次数，再加上 `--alpha 0.25 0.75` 运行实验验证。把预期步数作为两组新参数加入 `test_sphere_trajectory` 的测试列表。先运行测试，确认通过后再提交你自己的修改。

```powershell
git diff
git add tests/test_gradient_descent.py
git diff --cached
git commit -m "Test symmetric step sizes on the sphere function"
git push
```

`git add` 选定本次要保存的内容，`git commit` 在本地创建版本，`git push` 把版本同步到 GitHub。
