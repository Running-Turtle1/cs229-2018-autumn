## off-Policy Evaluation 或 Casual Inference

### Background

核心思想是：我们希望在**不实际部署**一个新策略（policy）的情况下，就能评估它的表现。这在很多高风险或高成本的领域（如医疗、金融）至关重要。

在给定状态 $s$ 和策略 $\pi_i$ 的情况下，采取动作 $a$ 的条件概率：

$$
\pi_i(s,a)=p(a|s,\pi_i)
$$
我们的目标是计算在与观测数据相同的状态总体中，如果使用策略 π1 而不是 π0，所能获得的 R(s,a) 的期望值。换句话说，我们试图计算：
$$
E_{s\sim p(s) \\ a\sim\pi_1(s,a)}R(s,a)
$$
做一个简化的假设，即我们的状态和动作是离散分布。这个期望值仅仅表示我们是针对联合对 (s,a) 取期望，其中 s 来自 p(s)，a 来自 π1(s,a)。
$$
\begin{align*}
E_{s\sim p(s) \\ a\sim\pi_1(s,a)}R(s,a)&=\sum_{(s,a)}R(s,a)p(s,a)\\
&=\sum_{(s,a)}R(s,a)p(s)p(a|s)\\
&=\sum_{(s,a)}R(s,a)p(s)\pi_1(s,a)
\end{align*}
$$
我们将做一个额外的假设，即在观测策略 π0 中，每个动作都有非零的概率。换句话说，对于所有的动作 a 和状态 s，我们有 π0(s,a)>0。

### Doubly Robust 

$$
\mathbb{E}_{\substack{s \sim p(s) \\ a \sim \pi_0(s,a)}} \left( \underbrace{\mathbb{E}_{a \sim \pi_1(s,a)} \hat{R}(s, a)}_{\text{部分1: 直接法}} + \underbrace{\frac{\pi_1(s,a)}{\pi_0(s,a)}}_{\text{部分2: 重要性采样}} \underbrace{\left( R(s,a) - \hat{R}(s,a) \right)}_{\text{部分3: 修正项}} \right)
$$

这个估计量聪明地将一个依赖模型准确性的方法（直接法）和一个依赖权重准确性的方法（重要性采样）结合在一起。它用后者的能力去修正前者的潜在错误，从而实现了只要两者中有一个是可靠的，整体结果就可靠的强大特性。这在现实世界中，模型或权重总有一个可能不那么准的情况下，提供了非常好的稳定性和鲁棒性。

