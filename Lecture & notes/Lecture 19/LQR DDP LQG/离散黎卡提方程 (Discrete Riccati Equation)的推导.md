## 离散黎卡提方程 (Discrete Riccati Equation)的详细推导

![image-20251007150407918](C:\Users\95432\AppData\Roaming\Typora\typora-user-images\image-20251007150407918.png)

在 CS229 的 **LQR, DDP and LQG** 这篇 notes 中，并未给出 **Discrete Riccati Equation** 的推导过程，而是直接给出了结果，在本篇中将基于一些前置知识对推导过程进行补充。

### Prerequisite

1.  **线性动态系统 (Linear Dynamics)**：系统的下一个状态 $s_{t+1}$ 是当前状态 $s_t$ 和我们采取的动作 $a_t$ 的线性组合，并伴随一个高斯噪声。

    $$s_{t+1} = A_t s_t + B_t a_t + \epsilon_t, \quad \epsilon_t \sim \mathcal{N}(0, \Sigma_t)$$
    
2.  **二次回报函数 (Quadratic Reward)**：我们希望系统状态尽可能地接近零点（稳定状态），同时不花费太大的力气（动作成本）。这种权衡可以用一个二次回报函数来表示。注意，在很多文献中，这被定义为“代价函数”（Cost Function），即回报的负数。我们的目标是**最大化**累积回报。

    $$R^{(t)}(s_t, a_t) = -s_t^\top U_t s_t - a_t^\top V_t a_t$$
    
    其中 $U_t$ 和 $V_t$ 都是正定矩阵，分别惩罚状态的偏离和动作的幅度。

我们的终极目标是找到一个最优策略 $\pi^*(s_t) = a_t^*$，使得从任意状态出发的累积回报期望最大化。这个最大化的累积回报就是**最优价值函数** $V_t^*(s_t)$。

### 推导过程

#### 整理表达式

**假设1：** $V_{t+1}^*(s_{t+1}) = s_{t+1}^\top \Phi_{t+1} s_{t+1} + \Psi_{t+1}$，其中 $\Phi_{t+1}$ 是一个矩阵，$\Psi_{t+1}$ 是一个标量。

已知贝尔曼方程：

$$
V_t^*(s_t) = \max_{a_t} \left[ R^{(t)}(s_t, a_t) + \mathbb{E}_{s_{t+1} \sim \mathcal{N}(A_t s_t + B_t a_t, \Sigma_t)} \left[ V_{t+1}^*(s_{t+1}) \right] \right]
$$

将假设和回报函数 $R^{(t)}(s_t, a_t) = -s_t^\top U_t s_t - a_t^\top V_t a_t$ 代入贝尔曼方程：

$$
V_t^*(s_t) = \max_{a_t} \left[ -s_t^\top U_t s_t - a_t^\top V_t a_t + \mathbb{E} \left[ s_{t+1}^\top \Phi_{t+1} s_{t+1} + \Psi_{t+1} \right] \right]
$$

#### 计算期望项

由于 $\Psi_{t+1}$ 是一个标量（不依赖于 $s_{t+1}$），它的期望就是它本身。所以我们主要计算 $\mathbb{E}[s_{t+1}^\top \Phi_{t+1} s_{t+1}]$。

我们知道 $s_{t+1} = A_t s_t + B_t a_t + \epsilon_t$，其中 $\epsilon_t \sim \mathcal{N}(0, \Sigma_t)$。为了方便，我们记 $\bar{s}_{t+1} = \mathbb{E}[s_{t+1}] = A_t s_t + B_t a_t$。

现在来计算期望。这里需要用到 Trace 的一些性质：对于一个标量 $x^\top M x$，有 $x^\top M x = \text{Tr}(x^\top M x) = \text{Tr}(M x x^\top)$。

$$
\begin{aligned}
\mathbb{E}[s_{t+1}^\top \Phi_{t+1} s_{t+1}] &= \mathbb{E}[\text{Tr}(s_{t+1}^\top \Phi_{t+1} s_{t+1})] \\
&= \mathbb{E}[\text{Tr}(\Phi_{t+1} s_{t+1} s_{t+1}^\top)] \\
&= \text{Tr}(\Phi_{t+1} \mathbb{E}[s_{t+1} s_{t+1}^\top])
\end{aligned}
$$

我们知道，一个随机向量 $x$ 的协方差矩阵定义为 $\text{Cov}(x) = \mathbb{E}[xx^\top] - \mathbb{E}[x]\mathbb{E}[x]^\top$。

对于 $s_{t+1}$，它的均值是 $\bar{s}_{t+1}$，协方差矩阵是 $\Sigma_t$，因此：

$$
\mathbb{E}[s_{t+1} s_{t+1}^\top] = \text{Cov}(s_{t+1}) + \mathbb{E}[s_{t+1}]\mathbb{E}[s_{t+1}]^\top = \Sigma_t + \bar{s}_{t+1} \bar{s}_{t+1}^\top
$$

代入上式：

$$
\begin{aligned}
\mathbb{E}[s_{t+1}^\top \Phi_{t+1} s_{t+1}] &= \text{Tr}(\Phi_{t+1} (\Sigma_t + \bar{s}_{t+1} \bar{s}_{t+1}^\top)) \\
&= \text{Tr}(\Phi_{t+1} \Sigma_t) + \text{Tr}(\Phi_{t+1} \bar{s}_{t+1} \bar{s}_{t+1}^\top) \\
&= \text{Tr}(\Phi_{t+1} \Sigma_t) + \bar{s}_{t+1}^\top \Phi_{t+1} \bar{s}_{t+1} \\
&= \text{Tr}(\Phi_{t+1} \Sigma_t) + (A_t s_t + B_t a_t)^\top \Phi_{t+1} (A_t s_t + B_t a_t)
\end{aligned}
$$

再加上标量 $\Psi_{t+1}$，得到整个期望项：

$$
\mathbb{E} \left[ V_{t+1}^*(s_{t+1}) \right] = (A_t s_t + B_t a_t)^\top \Phi_{t+1} (A_t s_t + B_t a_t) + \text{Tr}(\Phi_{t+1} \Sigma_t) + \Psi_{t+1}
$$

#### 最大化关于 $a_t$ 的表达式

现在我们将计算出的期望代回到 $V_t^*(s_t)$ 的表达式中。为了方便，我们称括号内的部分为 $Q_t(s_t, a_t)$。

$$
\begin{aligned}
Q_t(s_t, a_t) = & -s_t^\top U_t s_t - a_t^\top V_t a_t \\
& + (A_t s_t + B_t a_t)^\top \Phi_{t+1} (A_t s_t + B_t a_t) + \text{Tr}(\Phi_{t+1} \Sigma_t) + \Psi_{t+1}
\end{aligned}
$$

我们的目标是找到 $a_t$ 使得 $Q_t$ 最大化。我们展开包含 $a_t$ 的项：

$$
\begin{aligned}
(A_t s_t + B_t a_t)^\top \Phi_{t+1} (A_t s_t + B_t a_t) &= (s_t^\top A_t^\top + a_t^\top B_t^\top) \Phi_{t+1} (A_t s_t + B_t a_t) \\
&= s_t^\top A_t^\top \Phi_{t+1} A_t s_t + s_t^\top A_t^\top \Phi_{t+1} B_t a_t + a_t^\top B_t^\top \Phi_{t+1} A_t s_t + a_t^\top B_t^\top \Phi_{t+1} B_t a_t
\end{aligned}
$$

代回到 $Q_t$ 中，并整理关于 $a_t$ 的项：

$$
\begin{aligned}
Q_t(s_t, a_t) = & - a_t^\top V_t a_t + a_t^\top B_t^\top \Phi_{t+1} B_t a_t + a_t^\top B_t^\top \Phi_{t+1} A_t s_t + s_t^\top A_t^\top \Phi_{t+1} B_t a_t \\
& + (\text{只与 } s_t \text{ 相关的项}) \\
= & - a_t^\top (V_t - B_t^\top \Phi_{t+1} B_t) a_t + 2 a_t^\top B_t^\top \Phi_{t+1} A_t s_t + \dots
\end{aligned}
$$

这是一个关于 $a_t$ 的二次函数。为了求其最大值，我们对 $a_t$ 求导并令其为0：

$$
\frac{\partial Q_t}{\partial a_t} = -2(V_t - B_t^\top \Phi_{t+1} B_t) a_t + 2 B_t^\top \Phi_{t+1} A_t s_t = 0
$$

解出最优动作 $a_t^*$：

$$(V_t - B_t^\top \Phi_{t+1} B_t) a_t = B_t^\top \Phi_{t+1} A_t s_t$$

$$a_t^* = (V_t - B_t^\top \Phi_{t+1} B_t)^{-1} B_t^\top \Phi_{t+1} A_t s_t$$

这也证明了一个事实：**最优策略 $a_t^*$ 是状态 $s_t$ 的线性函数**。

我们可以写作 $a_t^* = K_t s_t$，其中反馈增益矩阵（feedback gain matrix）为：

$$
K_t = (V_t - B_t^\top \Phi_{t+1} B_t)^{-1} B_t^\top \Phi_{t+1} A_t
$$

#### 推导 $\Phi_t$ 和 $\Psi_t$ 的递推关系

现在我们将最优动作 $a_t^* = K_t s_t$ 代回到 $Q_t(s_t, a_t)$ 的表达式中，得到 $V_t^*(s_t) = Q_t(s_t, a_t^*)$。

$$
\begin{aligned}
V_t^*(s_t) = & -s_t^\top U_t s_t - (K_t s_t)^\top V_t (K_t s_t) \\
& + (A_t s_t + B_t K_t s_t)^\top \Phi_{t+1} (A_t s_t + B_t K_t s_t) \\
& + \text{Tr}(\Phi_{t+1} \Sigma_t) + \Psi_{t+1}
\end{aligned}
$$

整理关于 $s_t$ 的二次项：

$$
\begin{aligned}
V_t^*(s_t) = & -s_t^\top U_t s_t - s_t^\top K_t^\top V_t K_t s_t \\
& + s_t^\top (A_t + B_t K_t)^\top \Phi_{t+1} (A_t + B_t K_t) s_t \\
& + \text{Tr}(\Phi_{t+1} \Sigma_t) + \Psi_{t+1} \\
= & s_t^\top \left[ -U_t - K_t^\top V_t K_t + (A_t + B_t K_t)^\top \Phi_{t+1} (A_t + B_t K_t) \right] s_t \\
& + \left[ \text{Tr}(\Phi_{t+1} \Sigma_t) + \Psi_{t+1} \right]
\end{aligned}
$$

这就证明了 **假设 1**：$V_t^*(s_t)$ 确实是 $s_t$ 的一个二次函数，形式为 $V_t^*(s_t) = s_t^\top \Phi_t s_t + \Psi_t$。

通过比较系数，我们得到了 $\Phi_t$ 和 $\Psi_t$ 的递推关系：
$$
\Phi_t = -U_t - K_t^\top V_t K_t + (A_t + B_t K_t)^\top \Phi_{t+1} (A_t + B_t K_t)
$$

$$
\Psi_t = \Psi_{t+1} + \text{Tr}(\Phi_{t+1} \Sigma_t)
$$

