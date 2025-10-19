## Numpy 补充笔记

### np.cov()

`np.cov(x, rowvar = False, ddof = 0)`

两个特征向量的协方差计算方式：

$$
Cov(X,Y)=\frac 1 {N-ddof}\sum_{i=1}^N(x_i-\mu_x)(y_i-\mu_y)
$$

- `rowvar` 决定数据是按行排列，还是按列排列。

