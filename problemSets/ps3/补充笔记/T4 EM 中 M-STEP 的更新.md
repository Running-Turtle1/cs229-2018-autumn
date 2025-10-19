令 $w^{(i)}_j=Q_i(z^{(i)}=j)=P(z^{(i)}=j|x^{(i)};\phi,\mu,\Sigma)$，则：
$$
\begin{align*}
&\sum_{i=1}^{m} \sum_{z^{(i)}} Q_i(z^{(i)}) \log \frac{p(x^{(i)}, z^{(i)}; \phi, \mu, \Sigma)}{Q_i(z^{(i)})} \\
&= \sum_{i=1}^{m} \sum_{j=1}^{k} Q_i(z^{(i)} = j) \log \frac{p(x^{(i)}|z^{(i)}=j; \mu, \Sigma) p(z^{(i)}=j; \phi)}{Q_i(z^{(i)}=j)} \\
&= \sum_{i=1}^{m} \sum_{j=1}^{k} w_j^{(i)} \log \frac{\frac{1}{(2\pi)^{n/2}|\Sigma_j|^{1/2}} \exp\left(-\frac{1}{2}(x^{(i)} - \mu_j)^T \Sigma_j^{-1} (x^{(i)} - \mu_j)\right) \cdot \phi_j}{w_j^{(i)}}
\end{align*}
$$

- Maximize w.r.t $\mu_l$：

令 $\nabla_{\mu_l}(\cdots)=0$，得 $\mu_l:=\frac{\sum_{i=1}^mw^{(i)}_lx^{(i)}}{\sum_{i=1}^mw^{(i)}_l}$。

- Maximize w.r.t $\phi_j$：

特殊之处在于 $\sum_{j=1}^k\phi_j=1$，构造 `Lagrange`：
$$
\mathcal L(\phi)=\sum_{i=1}^m\sum_{j=1}^kw^{(i)}_j\log\phi_j+\beta(\sum_{j=1}^k\phi_j-1)
$$
解该拉格朗日，得 $\phi_j:=\frac1  m\sum_{i=1}^mw^{(i)}_j$

- Maximize w.r.t $\Sigma_l$：

只关注与 $\Sigma_l$ 相关的项：
$$
L(\Sigma_l) = \sum_{i=1}^{m} w_l^{(i)} \left( -\frac{1}{2}\log|\Sigma_l| - \frac{1}{2}(x^{(i)} - \mu_l)^T \Sigma_l^{-1} (x^{(i)} - \mu_l) \right)
$$

对 $L(\Sigma_l)$ 求导：

$$
\nabla_{\Sigma_l} L(\Sigma_l) = \sum_{i=1}^{m} w_l^{(i)} \left( -\frac{1}{2}\Sigma_l^{-1} - \frac{1}{2} \left(-\Sigma_l^{-1} (x^{(i)} - \mu_l)(x^{(i)} - \mu_l)^T \Sigma_l^{-1}\right) \right)
$$
令 $\nabla_{\Sigma_l} L(\Sigma_l)=0$，求解：

$$
\Sigma_l := \frac{\sum_{i=1}^{m} w_l^{(i)} (x^{(i)} - \mu_l)(x^{(i)} - \mu_l)^T}{\sum_{i=1}^{m} w_l^{(i)}}
$$