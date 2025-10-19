### 当标签数据稀缺时：用半监督EM算法提升高斯混合模型

在机器学习领域，我们经常遇到数据不平衡的问题：拥有海量的未标记数据，但标记成本高昂，导致只有一小部分数据拥有标签。高斯混合模型（GMM）是一种强大的聚类工具，通常在完全无监督的情况下使用。但如果我们能利用手头少量有价值的标签数据，是否能让模型效果更上一层楼呢？

答案是肯定的。通过将经典的期望最大化（Expectation-Maximization, EM）算法扩展到半监督学习框架，我们可以同时利用未标记和已标记数据来训练GMM，从而获得更精确、更鲁棒的聚类结果。

本文将详细推导半监督GMM的EM算法步骤，带你深入理解其背后的数学原理。

#### 1. 问题设定：半监督学习场景

假设我们有两部分数据：

1.  **未标记数据集**：包含 $m$ 个数据点 $\{x^{(1)}, x^{(2)}, ..., x^{(m)}\}$，其中 $x^{(i)} \in \mathbb{R}^d$。对于每个数据点 $x^{(i)}$，它所属的类别 $z^{(i)} \in \{1, ..., k\}$ 是未知的隐变量。
2.  **已标记数据集**：包含 $\tilde{m}$ 个数据点 $\{(\tilde{x}^{(1)}, \tilde{z}^{(1)}), ..., (\tilde{x}^{(\tilde{m})}, \tilde{z}^{(\tilde{m})})\}$，其中 $\tilde{x}^{(i)} \in \mathbb{R}^d$，其类别标签 $\tilde{z}^{(i)} \in \{1, ..., k\}$ 是已知的。

我们的GMM模型由以下参数 $\theta$ 定义：
* **混合系数 $\phi$**：$p(z=j) = \phi_j$，代表第 $j$ 个高斯分布的权重，满足 $\sum_{j=1}^k \phi_j = 1$。
* **均值 $\mu$**：$\{\mu_1, ..., \mu_k\}$，每个高斯分量的均值向量。
* **协方差 $\Sigma$**：$\{\Sigma_1, ..., \Sigma_k\}$，每个高斯分量的协方差矩阵。

模型假设：
* 给定类别 $j$，数据点服从高斯分布：$x | (z=j) \sim \mathcal{N}(\mu_j, \Sigma_j)$。

#### 2. 半监督的目标函数

我们的目标是最大化所有数据的总对数似然。这包括未标记数据的对数似然和已标记数据的对数似然。

总目标函数 $\ell_{semi-sup}(\theta)$ 可以写成两部分之和：

$$\ell_{semi-sup}(\theta) = \ell_{unsup}(\theta) + \ell_{sup}(\theta)$$

其中：
* **无监督部分**（对未标记数据）：我们需要对所有可能的类别 $z^{(i)}$ 进行积分（或求和），因为我们不知道它们的真实标签。
    $$
    \ell_{unsup}(\theta) = \sum_{i=1}^m \log p(x^{(i)}; \theta) = \sum_{i=1}^m \log \left( \sum_{j=1}^k p(x^{(i)}, z^{(i)}=j; \theta) \right)
    $$
* **监督部分**（对已标记数据）：我们可以直接计算其联合概率的对数似然，因为标签是已知的。
    $$
    \ell_{sup}(\theta) = \sum_{i=1}^{\tilde{m}} \log p(\tilde{x}^{(i)}, \tilde{z}^{(i)}; \theta)
    $$

综合起来，我们的完整目标函数是：
$$\ell_{semi-sup}(\theta) = \sum_{i=1}^m \log \left( \sum_{j=1}^k \phi_j \mathcal{N}(x^{(i)} | \mu_j, \Sigma_j) \right) + \sum_{i=1}^{\tilde{m}} \log \left( \phi_{\tilde{z}^{(i)}} \mathcal{N}(\tilde{x}^{(i)} | \mu_{\tilde{z}^{(i)}}, \Sigma_{\tilde{z}^{(i)}}) \right)$$

这个函数直接优化很困难，因此我们引入EM算法。

#### 3. 半监督 E-Step：计算后验概率

E-Step（Expectation-Step）的目标是利用当前的参数 $\theta^{(t)}$ 来“猜测”隐变量的分布。

**关键点**：在这个半监督设定中，**唯一的隐变量是未标记数据 $x^{(i)}$ 的标签 $z^{(i)}$**。而已标记数据的标签 $\tilde{z}^{(i)}$ 是观测到的，不是隐变量。

因此，E-Step的核心是为**每一个未标记的数据点** $x^{(i)}$ 计算它属于第 $j$ 个高斯分量的后验概率（也称为“责任” (responsibility)）。我们用 $w_{ij}$ 表示这个概率：

$$w_{ij} := p(z^{(i)}=j | x^{(i)}; \theta^{(t)})$$

根据贝叶斯定理，我们可以得到：
$$w_{ij} = \frac{p(x^{(i)}|z^{(i)}=j; \theta^{(t)}) p(z^{(i)}=j; \theta^{(t)})}{\sum_{l=1}^k p(x^{(i)}|z^{(i)}=l; \theta^{(t)}) p(z^{(i)}=l; \theta^{(t)})}$$

将GMM的公式代入，我们得到E-Step的最终计算式：

$$w_{ij} = \frac{\phi_j^{(t)} \mathcal{N}(x^{(i)} | \mu_j^{(t)}, \Sigma_j^{(t)})}{\sum_{l=1}^k \phi_l^{(t)} \mathcal{N}(x^{(i)} | \mu_l^{(t)}, \Sigma_l^{(t)})}$$

对于所有已标记数据，我们不需要做任何计算，因为它们的“责任”是确定的：如果 $\tilde{z}^{(i)} = j$，那么它属于分量 $j$ 的概率就是1，否则为0。

#### 4. 半监督 M-Step：最大化期望

M-Step（Maximization-Step）的目标是利用E-Step中计算出的责任 $w_{ij}$ 来更新模型参数 $\theta$，以最大化期望的完全数据对数似然。

需要最大化的Q函数（期望的完全数据对数似然）是：

$$\mathcal{J}(\theta) = \underbrace{\sum_{i=1}^m \sum_{j=1}^k w_{ij} \log p(x^{(i)}, z^{(i)}=j; \theta)}_{\text{未标记数据的期望对数似然}} + \underbrace{\sum_{i=1}^{\tilde{m}} \log p(\tilde{x}^{(i)}, \tilde{z}^{(i)}; \theta)}_{\text{已标记数据的对数似然}}$$

展开后得到：
$$\mathcal{J}(\theta) = \sum_{i=1}^m \sum_{j=1}^k w_{ij} \left( \log \phi_j + \log \mathcal{N}(x^{(i)}|\mu_j, \Sigma_j) \right) + \sum_{i=1}^{\tilde{m}} \left( \log \phi_{\tilde{z}^{(i)}} + \log \mathcal{N}(\tilde{x}^{(i)}|\mu_{\tilde{z}^{(i)}}, \Sigma_{\tilde{z}^{(i)}}) \right)$$

现在，我们分别对参数 $\phi_j$, $\mu_j$, $\Sigma_j$ 求偏导并令其为0，来推导更新规则。

##### 参数更新规则

1.  **更新混合系数 $\phi_j$**

    新 $\phi_j$ 是被分配到类别 $j$ 的总数据点的比例。这包括来自未标记数据的“软”分配（由 $w_{ij}$ 加权）和来自已标记数据的“硬”分配。

    $$
    \phi_j^{(t+1)} = \frac{\sum_{i=1}^m w_{ij} + \sum_{i=1}^{\tilde{m}} \mathbb{I}\{\tilde{z}^{(i)}=j\}}{m + \tilde{m}}
    $$
    其中 $\mathbb{I}\{\cdot\}$ 是指示函数。

2.  **更新均值 $\mu_j$**

    新均值 $\mu_j$ 是所有被分配到类别 $j$ 的数据点的加权平均值。

    $$
    \mu_j^{(t+1)} = \frac{\sum_{i=1}^m w_{ij} x^{(i)} + \sum_{i=1}^{\tilde{m}} \mathbb{I}\{\tilde{z}^{(i)}=j\} \tilde{x}^{(i)}}{\sum_{i=1}^m w_{ij} + \sum_{i=1}^{\tilde{m}} \mathbb{I}\{\tilde{z}^{(i)}=j\}}
    $$

3.  **更新协方差 $\Sigma_j$**

    新协方差 $\Sigma_j$ 是所有被分配到类别 $j$ 的数据点与其新均值之差的加权协方差。

    $$
    \Sigma_j^{(t+1)} = \frac{\sum_{i=1}^m w_{ij} (x^{(i)} - \mu_j^{(t+1)})(x^{(i)} - \mu_j^{(t+1)})^T + \sum_{i=1}^{\tilde{m}} \mathbb{I}\{\tilde{z}^{(i)}=j\} (\tilde{x}^{(i)} - \mu_j^{(t+1)})(\tilde{x}^{(i)} - \mu_j^{(t+1)})^T}{\sum_{i=1}^m w_{ij} + \sum_{i=1}^{\tilde{m}} \mathbb{I}\{\tilde{z}^{(i)}=j\}}
    $$

#### 5. 算法总结

半监督GMM的EM算法流程如下：

1.  **初始化**: 随机初始化参数 $\theta^{(0)} = \{\phi^{(0)}, \mu^{(0)}, \Sigma^{(0)}\}$。
2.  **迭代** 直到收敛:
    a. **E-Step**: 对所有**未标记**数据 $i=1, ..., m$，根据当前参数 $\theta^{(t)}$ 计算责任 $w_{ij}$。
    b. **M-Step**: 利用责任 $w_{ij}$ 和**所有数据**（包括未标记和已标记的），更新参数 $\phi_j^{(t+1)}$, $\mu_j^{(t+1)}$, $\Sigma_j^{(t+1)}$。
3.  **完成**: 得到最终的模型参数。

#### 结论

通过对EM算法进行简单的修改，我们就能有效地将监督信息（已标记数据）融入到GMM的训练过程中。这种半监督的方法在实践中非常有用，因为它充分利用了大量的、易于获取的未标记数据，同时通过少量精确的标记数据来引导模型走向正确的方向，最终实现比纯无监督学习更优的性能。