## Recap

在上一篇文章中，我们针对 **梯度下降法** 进行了讨论，并且我们提出 **Lasso Regression** 可以使用梯度下降法优化。在本文中，将着重介绍坐标下降法解析解的推导过程。

## **概念补充：次导数 (Subgradient)**

***如果您熟悉本部分内容，请跳过。***

### 1. 为什么需要次导数？ 

我们知道，对于一个光滑的、可导的凸函数（比如一条抛物线），在它的最低点，切线是水平的，也就是**导数为0**。这是我们寻找最优解的基本工具。 

但问题来了，Lasso的目标函数包含了绝对值函数 $|x|$，它在 $x=0$ 点有一个尖锐的“拐点”(kink)，在这个点上是**不可导的**。

我们无法在这里画出一条唯一的切线。那么，我们该如何推广“导数为0”这个条件呢？

答案就是**次导数 (Subgradient)**。

### 2.什么是次导数？

直观地讲，对于一个凸函数上的某一点，所有**穿过该点并且永远不会“割裂”函数图像**的直线的斜率，都可以看作是该点的“次导数”。

* **对于可导的点：** 在光滑的点上，只有一条直线满足这个条件，就是那条切线。所以，次导数集合里只有一个元素，就是我们熟悉的导数。
* **对于不可导的拐点：** 在像 $|x|$ 于 $x=0$ 这样的点，我们可以画出很多条满足条件的直线（如下图所示）。这些所有可能的斜率就组成了一个集合，这个集合被称为**次微分 (Subdifferential)**。

**形式化定义：**
对于凸函数 $f(x)$，在点 $x_0$ 的一个次导数 $g$ 是一个斜率（或向量），它定义的直线满足：对于定义域中所有的 $x$，都有 $f(x) \ge f(x_0) + g\cdot(x-x_0)$。
在点 $x_0$ 的所有次导数的集合，称为 $f$ 在 $x_0$ 的次微分，记作 $\partial f(x_0)$。

**以 $f(x)=|x|$ 为例：**

* 当 $x > 0$ 时，导数是 1。$\partial |x| = \{1\}$。
* 当 $x < 0$ 时，导数是 -1。$\partial |x| = \{-1\}$。
* 当 $x = 0$ 时，任何在-1和1之间的斜率 $g$ 都满足 $g \cdot x \le |x|$。所以，$\partial |x| = [-1, 1]$ (一个闭区间)。

### 3. 用次导数进行优化

现在我们有了新工具。对于任意凸函数（无论是否光滑），它在点 $x^*$ 达到最小值的**充要条件**是，它的次微分包含0。

$$0 \in \partial f(x^*)$$

这完美地推广了“导数为0”的条件。


## 推导过程

### 优化目标

假设我们有 m 个样本，n 个特征。根据Lasso回归的目标函数定义，我们的目标是最小化以下函数 $J(\theta)$:

$$J(\theta) = \frac{1}{2m} \sum_{i=1}^{m} \left( (\sum_{j=1}^{n} \theta_j x_j^{(i)}) - y^{(i)} \right)^2 + \lambda \sum_{j=1}^{n} |\theta_j|$$

传统梯度下降法的挑战在于 $L_1$ 正则项 $|\theta_j|$ 在 $\theta_j = 0$ 处是不可导的，所以传统的梯度下降法在这里会遇到麻烦。

### 坐标下降法优化（上）

坐标下降法告诉我们：一次只优化一个参数 $\theta_j$，并固定所有其他参数 $\theta_k$ ($k \neq j$) ，因此我们可以把目标函数 $J(\theta)$ 重写成只关注 $\theta_j$ 的形式。

$$J(\theta_j) = \frac{1}{2m}\sum_{i=1}^{m} \left( (\theta_j x_j^{(i)} + \sum_{k \neq j} \theta_k x_k^{(i)}) - y^{(i)} \right)^2 + \lambda |\theta_j| + \lambda \sum_{k \neq j} |\theta_k|$$

我们定义残差 $r_i$ 为除去第 $j$ 个特征影响之外的预测与真实值的差异：

$$r_i^{(j)} = y^{(i)} - \sum_{k \neq j} \theta_k x_k^{(i)}$$

代入上面的公式，目标函数可以简化为：

$$J(\theta_j) = \frac{1}{2m}\sum_{i=1}^{m} \left( r_i^{(j)} - \theta_j x_j^{(i)} \right)^2 + \lambda |\theta_j| + \text{const}$$

这是一个关于单变量 $\theta_j$ 的函数。它是一个简单的二次函数加上一个绝对值项。我们的目标就是找到让这个 $J(\theta_j)$ 最小的 $\theta_j$。

我们把求和符号里面的平方项展开： 

$(r_i^{(j)} - \theta_j x_j^{(i)})^2 = (r_i^{(j)})^2 - 2 r_i^{(j)} \theta_j x_j^{(i)} + (\theta_j x_j^{(i)})^2$

代回到 $L(\theta_j)$ 中： $$L(\theta_j) = \frac{1}{2m} \sum_{i=1}^{m} \left[ (r_i^{(j)})^2 - 2 r_i^{(j)} \theta_j x_j^{(i)} + \theta_j^2 (x_j^{(i)})^2 \right] + \lambda |\theta_j|$$

把求和符号 $\sum_{i=1}^{m}$ 分配到每一项上。注意，$\theta_j$ 和 $\theta_j^2$ 与样本索引 $i$ 无关，可以提到求和符号外面。 

$$L(\theta_j) = \frac{1}{2m} \left[ \sum_{i=1}^{m}(r_i^{(j)})^2 - 2\theta_j \sum_{i=1}^{m} r_i^{(j)} x_j^{(i)} + \theta_j^2 \sum_{i=1}^{m} (x_j^{(i)})^2 \right] + \lambda |\theta_j|$$

为了简化，我们先假设数据特征是标准化的，即 $\frac 1 m\sum_{i=1}^{m}(x_j^{(i)})^2 = 1$。这会让二次项的系数变为1。

我们定义一个重要的中间量 $\rho_j$:

$$ \rho_j = \frac{1}{m}\sum_{i=1}^{m}x_j^{(i)}\left(y^{(i)} - \sum_{k \neq j}\theta_k x_k^{(i)}\right) = \frac{1}{m}\sum_{i=1}^{m}x_j^{(i)}r_i^{(j)} $$

$\rho_j$ 可以被看作是第 $j$ 个特征与当前残差的相关性。

我们把这两个等式代入到刚才的结果中： 

$$L(\theta_j) = \frac{1}{2m} \left[ \sum_{i=1}^{m}(r_i^{(j)})^2 - 2\theta_j (m \rho_j) + \theta_j^2 (m) \right] + \lambda |\theta_j|$$

把外面的 $\frac{1}{2m}$ 乘进去：

$$L(\theta_j) = \frac{1}{2}\theta_j^2 - \theta_j\rho_j + \frac{1}{2m}\sum_{i=1}^{m}(r_i^{(j)})^2 + \lambda |\theta_j|$$

因为 $r_i^{(j)}\in C$，等价于优化 $L(\theta_j) = \frac{1}{2}\theta_j^2 - \theta_j\rho_j +  \lambda |\theta_j|$

### 坐标下降法优化（下）

现在我们用次导数这个工具来求解之前提到的Lasso单变量优化问题。

我们要找到让 $L(\theta_j)$ 最小的 $\theta_j$，所以我们需要计算它的次微分 $\partial L(\theta_j)$，并找到使 $0 \in \partial L(\theta_j)$ 的 $\theta_j$。

$$\partial L(\theta_j) = (\theta_j - \rho_j) + \lambda \cdot \partial|\theta_j|$$

现在我们来分情况讨论 $\theta_j$ 的取值：

* **情况 1: $\theta_j > 0$**
    * 此时 $\partial|\theta_j| = \{1\}$。
    * 我们令次导数为0： $0 = (\theta_j - \rho_j) + \lambda \cdot 1$。
    * 解得：$\theta_j = \rho_j - \lambda$。
    * **一致性检查**：这个解成立的前提是 $\theta_j > 0$，也就是说 $\rho_j - \lambda > 0 \implies \rho_j > \lambda$。
    * **结论**：如果 $\rho_j > \lambda$，那么最优解是 $\theta_j = \rho_j - \lambda$。

* **情况 2: $\theta_j < 0$**
    * 此时 $\partial|\theta_j| = \{-1\}$。
    * 我们令次导数为0： $0 = (\theta_j - \rho_j) + \lambda \cdot (-1)$。
    * 解得：$\theta_j = \rho_j + \lambda$。
    * **一致性检查**：这个解成立的前提是 $\theta_j < 0$，也就是说 $\rho_j + \lambda < 0 \implies \rho_j < -\lambda$。
    * **结论**：如果 $\rho_j < -\lambda$，那么最优解是 $\theta_j = \rho_j + \lambda$。

* **情况 3: $\theta_j = 0$**
    * 此时 $\partial|\theta_j| = [-1, 1]$。
    * 我们需要让0被包含在次微分中：$0 \in (0 - \rho_j) + \lambda \cdot [-1, 1]$。
    * 这等价于 $0 \in [-\rho_j - \lambda, -\rho_j + \lambda]$。
    * 要让0被这个区间包含，区间的左边界必须小于等于0，右边界必须大于等于0。
        * $-\rho_j - \lambda \le 0 \implies \rho_j \ge -\lambda$
        * $-\rho_j + \lambda \ge 0 \implies \rho_j \le \lambda$
    * **结论**：如果 $-\lambda \le \rho_j \le \lambda$（即 $|\rho_j| \le \lambda$），那么最优解是 $\theta_j = 0$。

至此，我们通过使用次导数的优化法则，严格地推导出了之前给出的三段式解，也就是**软阈值函数**。