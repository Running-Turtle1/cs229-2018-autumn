# 鸡尾酒舞会：ICA处理盲源分离问题 | CS229 PS4 T4

假设我们置身于一个嘈杂的“鸡尾酒舞会”，在这种环境下，许多人同时在说话。如果你在房间里放置了几个麦克风，每个麦克风录制的都是所有人声音的“混合体”。那么，我们能否从这些混合的录音中，分离出每个发言者独立的声音呢？

这就是著名的 **“鸡尾酒舞会问题” (Cocktail Party Problem)**，在信号处理领域，它是一个经典的 **盲源分离 (Blind Source Separation, BSS)** 案例。而解决这个问题的强大工具之一，就是我们今天要讨论的主角——**独立成分分析 (Independent Component Analysis, ICA)**。

本文内容改变自 Stanford CS229 2018 Autumn 课程的 Problem Set 4 T4。

## 问题的数学建模

让我们先把“鸡尾酒舞会”问题用数学语言来描述。

假设我们有 $d$ 个独立的声源（比如 $d$ 个发言者），记为 $s \in \mathbb{R}^d$， $s = [s_1, s_2, ..., s_d]^T$。这里的 $s_j$ 代表第 $j$ 个发言者的声音信号，我们假设它们是相互独立的。

我们在房间里放置了 $d$ 个麦克风，录制到了观测数据 $x \in \mathbb{R}^d$， $x = [x_1, x_2, ..., x_d]^T$。每个 $x_i$ 都是所有声源 $s$ 的线性混合。

这个混合过程可以用一个未知的*混合矩阵* $A \in \mathbb{R}^{d \times d}$ 来表示：$$x = As$$

我们的目标是，仅通过观测数据 $x$，来恢复出原始的独立声源 $s$。如果我们能找到一个*解混矩阵* $W \in \mathbb{R}^{d \times d}$，使得 $W = A^{-1}$，那么我们就可以通过下式重建源信号：$$s = Wx$$

展开来看看 (假设 $d=2$ ) :

$$
\begin{pmatrix} s_1 \text{ (张三的声音)} \\ s_2 \text{ (李四的声音)} \end{pmatrix} = \begin{pmatrix} w_{11} & w_{12} \\ w_{21} & w_{22} \end{pmatrix} \begin{pmatrix} x_1 \text{ (1号麦克风)} \\ x_2 \text{ (2号麦克风)} \end{pmatrix}
$$


- $s_1 = w_{11}x_1 + w_{12}x_2$
- $s_2 = w_{21}x_1 + w_{22}x_2$


所以， $W$ 矩阵的第 $j$ 行，就是一组权重，它告诉我们如何线性组合所有的混合信号 $x$ ，来提取出第 $j$ 个独立的原始信号 $s_j$。

ICA 的核心任务就是估计这个解混矩阵 $W$。

## (a) ICA不能处理高斯源

> **[5 points] Gaussian source**
>
> 在这个子问题中，我们假设源信号 $s_j$ 服从标准正态分布，即 $s_j \sim \mathcal{N}(0, 1)$。
> 似然函数 $\ell(W)$ 为：
> $$\ell(W) = \sum_{i=1}^{n} \left( \log |W| + \sum_{j=1}^{d} \log g'(w_j^T x^{(i)}) \right)$$
> 其中 $g$ 是源分布的累积分布函数（CDF），$g'$ 是其概率密度函数（PDF）（在此子问题中是标准正态分布）。
> 尝试推导 $W$ 的闭式解。并指出计算 $W$ 时的模糊性（旋转不变性）。

**核心思想**：这部分旨在让我们亲身证明为什么 ICA *不能* 处理高斯源。

简而言之，如果源信号 $s$ 是高斯分布的，那么 $s$ 的任何正交旋转 $s' = Rs$（其中 $R$ 是正交矩阵，$R^TR = I$）仍然具有独立的高斯分量。

这意味着观测到的 $x = As = (AR^T)(Rs) = A's'$。我们的模型无法区分混合矩阵 $A$ 和 $A' = AR^T$。因此，解混矩阵 $W$ 只能被确定到相差一个旋转矩阵的程度，这就是所谓的**旋转不变性模糊 (ambiguity of rotational invariance)**。我们无法唯一地恢复出原始信号。

---

## (b) 推导拉普拉斯源的更新规则

> **[10 points] Laplace source**
>
> ... 我们假设源信号服从标准的拉普拉斯分布，即 $s_j \sim \mathcal{L}(0, 1)$。其 PDF 为 $f_{\mathcal L}(s) = p(s) = \frac{1}{2} \exp(-|s|)$。
> ...
> 推导单个样本的更新规则，形式为：
> $$W := W + \alpha(...)$$

**核心思想**：既然高斯分布不行，我们就换一个非高斯分布——拉普拉斯分布。这个分布的 PDF 是“尖顶”的，它不具有高斯分布的旋转不变性。

![500px-Laplace_distribution_pdf](C:\Users\95432\Desktop\500px-Laplace_distribution_pdf.png)

我们的目标是最大化 (a) 部分给出的对数似然函数 $\ell(W)$。这里， $g'(s)$ 就是拉普拉斯的 PDF $p(s)$。
$$\ell(W) \propto \log |W| + \sum_{j=1}^{d} \log p(w_j^T x)$$

我们使用**随机梯度上升 (Stochastic Gradient Ascent)** 来优化 $W$。我们需要计算 $\ell(W)$ 对 $W$ 的梯度。对于单个样本 $x$：
$$\nabla_W \ell(W) = \nabla_W \log|W| + \nabla_W \sum_{j=1}^{d} \log p(w_j^T x)$$

1.  $\nabla_W \log|W| = (W^T)^{-1}$ 
2.  对于第二项，我们令 $s_j = w_j^T x$。我们需要 $\nabla_W \sum_{j} \log p(s_j)$。
    这可以写成 $\Phi(Wx) x^T$，其中 $\Phi(s)$ 是一个向量函数，其第 $j$ 个元素为 $\Phi_j(s) = \frac{p'(s_j)}{p(s_j)}$。

让我们来计算拉普拉斯分布的 $\Phi(s)$：
* $p(s) = \frac{1}{2} e^{-|s|}$
* $p'(s) = \frac{d}{ds} \left( \frac{1}{2} e^{-|s|} \right) = \frac{1}{2} e^{-|s|} \cdot (-\text{sign}(s)) = -p(s) \cdot \text{sign}(s)$

因此：
$$\Phi_j(s) = \frac{p'(s_j)}{p(s_j)} = \frac{-p(s_j) \cdot \text{sign}(s_j)}{p(s_j)} = -\text{sign}(s_j)$$

**等等！** 题目中给的 $\ell(W)$ 的公式是 $\log g'(...)$。我们来推导 $\frac{d}{du} \log g'(u)$：
* 令 $g'(u) = p(u) = \frac{1}{2} e^{-|u|}$
* $\log g'(u) = \log(\frac{1}{2}) - |u|$
* $\frac{d}{du} \log g'(u) = -\text{sign}(u)$

*（注：在 CS229 课堂上，Bell and Sejnowski 算法通常使用 Logistic 分布 $g(s) = (1+e^{-s})^{-1}$，其 $\frac{d}{ds} \log g'(s) = 1-2g(s)$。这道题明确要求我们用拉普拉斯替换它。）*

所以，$\nabla_W \sum_{j} \log g'(w_j^T x)$ 对应的梯度项是 $-\text{sign}(Wx) x^T$。

综合起来，单个样本 $x^{(i)}$ 的梯度为：
$$\nabla_W \ell(W) = (W^T)^{-1} - \text{sign}(W x^{(i)}) (x^{(i)})^T$$

因此，随机梯度上升的更新规则（即 $W := W + \alpha \cdot \nabla_W \ell(W)$）为：
$$W := W + \alpha \left( (W^T)^{-1} - \text{sign}(W x^{(i)}) (x^{(i)})^T \right)$$

这就是 (b) 部分要求我们推导的 $W := W + \alpha(...)$ 中的“...”部分。

---

### (c) 部分：动手实践鸡尾酒舞会

> **[5 points] Cocktail Party Problem**
>
> 在这个子问题中，你将实现 Bell and Sejnowski ICA 算法，但假设源信号是拉普拉斯分布（如 part-b），而不是课堂上讲的 Logistic 分布。
>
> 文件 `mix.dat` 包含输入数据，由 5 个混合信号 $x_i$ 组成。
> ...
> 在 `p04_ica.py` 中实现 `update_W` 和 `unmix` 函数。

**核心思想**：将 (b) 部分的理论付诸实践。

1.  **加载数据**：读取 `mix.dat` 文件，这将得到我们的观测数据矩阵 $X$（一个 $n \times 5$ 的矩阵，n 是样本点数）。

2.  **实现 `update_W` 函数**：
    这个函数将实现 (b) 中推导出的更新规则。在实践中，我们通常使用**批处理（Batch）**或**小批量（Mini-batch）**梯度上升。
    
    使用整个数据集 $X$ ( $n \times d$ 矩阵) 和 $W$ ( $d \times d$ 矩阵)，批处理的梯度为：
    $$\nabla_W \ell(W) = n (W^T)^{-1} - \text{sign}(X W^T)^T X$$
    * $S = X W^T$ 计算了所有样本的解混信号（$n \times d$ 矩阵）。
    * $\text{sign}(S)$ 对每个元素取符号（$n \times d$ 矩阵）。
    * $\text{sign}(S)^T X$ 是梯度的主体部分（$d \times n$ 乘以 $n \times d \to d \times d$ 矩阵）。

    `update_W` 函数将在一个循环中迭代执行这个更新，直到 $W$ 收敛：
    ```python
    # 伪代码
    def update_W(X, W, learning_rate):
        n, d = X.shape
        S = X @ W.T  # (n, d)
        
        # 计算梯度
        grad = n * np.linalg.inv(W.T) - (np.sign(S).T @ X)
        
        # 更新 W
        W = W + learning_rate * grad
        return W
    ```

3.  **实现 `unmix` 函数**：
    这个函数非常简单。一旦我们通过 `update_W` 训练得到了最终的解混矩阵 $W$，我们就可以用它来分离信号：
    ```python
    # 伪代码
    def unmix(X, W):
        S = X @ W.T
        return S
    ```

通过运行这个算法，我们将能从 `mix.dat` 的 5 个混合信号中分离出 5 个独立的、原始的拉普拉斯源信号，成功解决这个“鸡尾酒舞会”问题。

## 总结

ICA 是一种强大的盲源分离技术，其核心在于**最大化非高斯性**。
1.  **高斯源无效**：由于旋转不变性，ICA 无法分离高斯源。
2.  **非高斯源有效**：通过假设源信号服从像拉普拉斯这样的非高斯分布，我们可以构建一个（可优化的）最大似然估计问题。
3.  **算法推导**：对数似然函数的梯度 $\nabla_W \ell(W)$ 给了我们一个迭代更新 $W$ 的规则。
4.  **核心差异**：源信号的 PDF $p(s)$ 决定了梯度中的非线性激活函数。
    * **Logistic 分布** (课堂) $\to$ $\Phi(s) = 1 - 2g(s)$
    * **Laplace 分布** (本题) $\to$ $\Phi(s) = -\text{sign}(s)$

这道题巧妙地通过对比高斯源和拉普拉斯源，让我们深刻理解了 ICA 工作的核心前提，并将理论推导（(b)部分）与动手实践（(c)部分）完美结合起来。