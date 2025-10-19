## 2 Marginals and conditionals of Gaussians

### 2.1 Marginal Distribution 

Suppose that we have $X=(X_1,X_2,X_3)$

- For Discrete Case：
  $$
  P(X_1=x_1)=\sum_{x_2}\sum_{x_3}P(X_1=x_1,X_2=x_2,X_3=x_3)
  $$
  
- For Continuous Case：
$$
  p(x_1)=\int_{-\infty}^{+\infty}\int_{-\infty}^{+\infty}p(x_1,x_2,x_3)dx_2dx_3
$$
  这里的 $p$ 代表概率密度函数（PDF）。

- E.G. 想象一下我们有一张二维表格，记录了天气（X1，可能取值：晴天、雨天）和当天你的心情（X2，可能取值：开心、难过）的联合概率。

  |                        | 心情: 开心 (X2=h) | 心情: 难过 (X2=s) | **天气边缘概率 P(X1)** |
  | ---------------------- | ----------------- | ----------------- | ---------------------- |
  | **天气: 晴天 (X1=c)**  | 0.6               | 0.1               | 0.6+0.1=0.7            |
  | **天气: 雨天 (X1=r)**  | 0.2               | 0.1               | 0.2+0.1=0.3            |
  | **心情边缘概率 P(X2)** | 0.6+0.2=0.8       | 0.1+0.1=0.2       | 1.0                    |

  ### 2.2 explanation

> 高斯分布的边缘分布还是高斯分布。
>
> 即如果 $p(x_1,x_2)$ 是高斯分布，那么他的边缘分布 $p(x_1)$ 和 $p(x_2)$ 也一定是高斯分布。

Has：
$$
\begin{bmatrix}
x_1 \\
x_2 \\
\end{bmatrix} \sim \mathcal{N}(\begin{bmatrix}
\mu_1 \\
\mu_2 \\
\end{bmatrix},\begin{bmatrix}
\Sigma_{11} & \Sigma_{12} \\
\Sigma_{21} & \Sigma_{22} \\
\end{bmatrix})
$$
And：
$$
x_1\sim \mathcal{N}(\mu_1,\Sigma_{1})
$$
想象一个二维高斯分布，就像一个三维空间中的“小山丘”。它的边缘分布 p(x1) 就像是你在 x2 轴的无穷远处，看这个山丘在 x1 轴上的**投影**。这个投影的形状（即阴影）本身也是一个标准的一维正态分布曲线。这个性质可以推广到任意高维。

- 条件分布

$$
\mu_{1|2}=\mu_1+\Sigma_{12}\Sigma_{22}^{-1}(x_2-\mu_2) \\
\Sigma_{1|2}=\Sigma_{11}-\Sigma_{12}\Sigma_{22}^{-1}\Sigma_{21}
$$

均值更新：`新均值=原始均值+修正项`，修正项是 $\Sigma_{12}\Sigma_{22}^{-1}$,这个修正项与 $x_2-\mu_2$ 成正比

协方差更新：`新不确定性=原始不确定性-因获得信息而减少的不确定性`，$\Sigma_{12}\Sigma_{22}^{-1}\Sigma_{21}$ 被称为 schur Complement 的一种形式。

## 3 The Factor Analysis Model

### 3.1 prerequisite

- $E[AX+b]=AE[X]+b$
- $Cov(X)=E[(X-E[X])(X-E[X])^T]=E[XX^T]-E[X]E[X]^T$

- 如果 $X$ 和 $Y$ 相互独立，则 $E[XY^T]=E[X]E[Y]^T$。如果他们的均值为 $0$，则 $E[XY^T]=0$

****

See more in Next Page

