Newton's method:
$$
\theta_{new} :=\theta_{old}-H^{-1}\nabla J(\theta)
$$
Logistic Regression:
$$
H_\theta(x)=\frac 1 {1+e^{-\theta^Tx}}
$$
Loss Function:
$$
J(\theta)=-\frac 1 m [y^{(i)}\log(h_{\theta}(x^{(i)}))+(1-y^{(i)})\log (1 - h_{\theta}(x^{(i)}))]
$$
Gradient:
$$
\nabla J(\theta) = \frac 1 m X^T (h_{\theta}(X)-y)
$$
Hessian:
$$
H = \frac 1 m X^T W X
$$
其中，$W$ 是一个对角矩阵，对角线上元素为 $h_\theta(x^{(i)})(1-h_\theta(x^{(i)}))$。