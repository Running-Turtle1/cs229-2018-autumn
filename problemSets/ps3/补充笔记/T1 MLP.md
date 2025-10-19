![image-20251008094909441](C:\Users\95432\AppData\Roaming\Typora\typora-user-images\image-20251008094909441.png)

设计 MLP 对这个数据集进行分类。

我们先对将要使用的符号进行说明。

- 输入为 $x_1$，$x_2$。
- 隐藏层为 $h_1$，$h_2$，$h_3$。
- 输出层为 $o$。
- 未激活的权重：隐藏层为 $Z^{[2]}_k$，其中 $k\in[1,2,3]$；输出层为 $Z^{[3]}$。
- 从输入层到隐藏层的权重为 $W^{[1]}_{jk}$，偏置为 $W^{[1]}_{0k}$，其中 $j\in[0,1]$，$k\in [1,2,3]$。
- 从隐藏层到输出层的权重为 $W^{[2]}_j$，偏置为 $W^{[2]}_0$，其中 $j\in[1,2,3]$。


![image-20251008095013018](C:\Users\95432\AppData\Roaming\Typora\typora-user-images\image-20251008095013018.png)

## 问题一

![image-20251008094941729](C:\Users\95432\AppData\Roaming\Typora\typora-user-images\image-20251008094941729.png)

使用含有三个隐藏神经元的 MLP，来分割三角形区域，显然是可以的。

因为一个隐藏神经元，以 $h_1$ 为例，$h_1=f(Z^{[2]}_1)$，且 $Z^{[2]}_1=W^{[1]}_{11}x_1+W^{[1]}_{21}x_1+W^{[1]}_{01}$，即一个隐藏神经元代表一条直线。

那么三条直线，正好可以完美划分出一个三角形区域，达到 100% 的准确率。

为了进一步加深对 `step function` 以及对早起神经网络设计的理解，我们需要手工设计参数，对三角形区域进行分类。

请在该链接下载对应数据集，另附数据生成脚本：https://drive.google.com/drive/folders/14LKy7tv3Osm95AyEGAR9ab6EqE3hP8v3

![image-20251008095918537](C:\Users\95432\AppData\Roaming\Typora\typora-user-images\image-20251008095918537.png)

这是对应的数据集，为了图像的演示，我添加了一些辅助线。

接下来我们对必要的神经元公式进行说明，并设置对应的网络参数，用 $f$ 表示激活函数。
$$
\begin{align*}
& Z^{[2]}_{k}=(\sum_{j=1}^2W^{[1]}_{jk}x_j)+W^{[1]}_{0k} \\
& h_k = f(Z^{[2]}_k) \\ 
& Z^{[3]}=\sum_{j=1}^3W^{[2]}_jh_j+W^{[2]}_0 \\
& o=f(Z^{[3]}) \\
\end{align*}
$$


对于神经元 $h_1$，检测 $x_1\geq 0.75$，即 $x_1-0.75\geq 0$。

对应 $Z^{[2]}_1=W^{[1]}_{11}x_1+W^{[1]}_{21}x_2+W^{[1]}_{01}$。

- $W^{[1]}_{11}=1$
- $W^{[1]}_{21}=0$
- $W^{[1]}_{01}=-0.75$

对于神经元 $h_2$：检测直线 $x_2 \geq 0.75$，即 $x_2-0.75\geq 0$，该神经元用于确定一个点是否在直线 $x_2 = 0.75$ 的上方。

对应公式: $Z^{[2]}_2 = 0 \cdot x_1 + 1 \cdot x_2 - 0.75$

- $W^{[1]}_{12} = 0$
- $W^{[1]}_{22} = 1$
- $W^{[1]}_{02} = -0.75$

对于神经元 $h_3$：检测直线 $x_1 + x_2 \leq 4.25$，即 $-x_1 - x_2 + 4.25 \geq 0$，该神经元用于确定一个点是否在对角线 $x_1 + x_2 = 4.25$ 的左下方。

对应公式: $Z^{[2]}_3 = -1 \cdot x_1 + (-1) \cdot x_2 + 4.25$

* $W^{[1]}_{13} = -1$
* $W^{[1]}_{23} = -1$
* $W^{[1]}_{03} = 4.25$

至此，隐藏层的三个神经元已经设计完毕。对于任何输入点 $(x_1, x_2)$，如果它在三角形区域内部，那么 $h_1, h_2, h_3$ 的输出都将是 1。否则，至少有一个会是 0。

输出神经元 $o$ 的任务是整合来自隐藏层的信息。只有当一个点**同时满足所有三个条件**（即 $h_1=1$, $h_2=1$, 并且 $h_3=1$）时，它才属于 Class 1。这本质上是一个逻辑“与”门。

我们需要设计输出层的权重 $W^{[2]}$ 和偏置 $W^{[2]}_0$，使得：
* 当 $h_1+h_2+h_3 = 3$ 时，输出 $o=1$。
* 当 $h_1+h_2+h_3 < 3$ 时，输出 $o=0$。

我们来设计 $Z^{[3]} = W^{[2]}_1 h_1 + W^{[2]}_2 h_2 + W^{[2]}_3 h_3 + W^{[2]}_0$。

一个简单的实现方法是直接将三个隐藏单元的输出相加，然后设置一个阈值。

* **权重设置**:
    * $W^{[2]}_1 = 1$
    * $W^{[2]}_2 = 1$
    * $W^{[2]}_3 = 1$
* **偏置设计**:
    * 当点在三角形内时，输入和为 $1+1+1=3$。我们需要 $Z^{[3]} = 3 + W^{[2]}_0 \geq 0$。
    * 当点在三角形外时，输入和最大为 $1+1+0=2$。我们需要 $Z^{[3]} = 2 + W^{[2]}_0 < 0$。
    * 从第二个条件得出 $W^{[2]}_0 < -2$。从第一个条件得出 $W^{[2]}_0 \geq -3$。
    * 我们可以选择任何满足 $-3 \leq W^{[2]}_0 < -2$ 的值，一个安全的选择是取中间值 **-2.5**。
* **最终偏置设置**:
    * $W^{[2]}_0 = -2.5$

**最终参数汇总如下**：

**从输入层到隐藏层:**
* $h_1$: $W^{[1]}_{11}=1$, $W^{[1]}_{21}=0$, $W^{[1]}_{01}=-0.75$
* $h_2$: $W^{[1]}_{12}=0$, $W^{[1]}_{22}=1$, $W^{[1]}_{02}=-0.75$
* $h_3$: $W^{[1]}_{13}=-1$, $W^{[1]}_{23}=-1$, $W^{[1]}_{03}=4.25$

**从隐藏层到输出层:**

* $o$: $W^{[2]}_1=1$, $W^{[2]}_2=1$, $W^{[2]}_3=1$, $W^{[2]}_0=-2.5$

设置好对应的参数，进行前向传播，得到预测结果：

![image-20251008103931092](C:\Users\95432\AppData\Roaming\Typora\typora-user-images\image-20251008103931092.png)

```python
def step_function(z):
    return (z >= 0).astype(int)

def forward_pass(X, weights):
    # 隐藏层计算
    z1 = X[:, 0] * weights['hidden_layer_1_1'] + X[:, 1] * weights['hidden_layer_2_1'] + weights['hidden_layer_0_1']
    h1 = step_function(z1)

    z2 = X[:, 0] * weights['hidden_layer_1_2'] + X[:, 1] * weights['hidden_layer_2_2'] + weights['hidden_layer_0_2']
    h2 = step_function(z2)

    z3 = X[:, 0] * weights['hidden_layer_1_3'] + X[:, 1] * weights['hidden_layer_2_3'] + weights['hidden_layer_0_3']
    h3 = step_function(z3)
    
    # 输出层计算
    hidden_outputs = np.stack([h1, h2, h3], axis=1)
    z_out = hidden_outputs[:, 0] * weights['output_layer_1'] + \
            hidden_outputs[:, 1] * weights['output_layer_2'] + \
            hidden_outputs[:, 2] * weights['output_layer_3'] + \
            weights['output_layer_0']
            
    predictions = step_function(z_out)
    return predictions
```

## 问题二

![image-20251008105406669](C:\Users\95432\AppData\Roaming\Typora\typora-user-images\image-20251008105406669.png)
$$
\begin{align*}
o & = \sigma (z^{[3]}) \\
  & = \sigma (W^{[2]} h + W_0^{[2]}) \\
  & = \sigma (W^{[2]} (W^{[1]} x + W_0^{[1]}) + W_0^{[2]}) \\
  & = \sigma (W^{[2]} W^{[1]} x + W^{[2]} W_0^{[1]} + W_0^{[2]}) \\
  & = \sigma (\tilde{W} x + \tilde{W_0})
\end{align*}
$$

where $\tilde{W} = W^{[2]} W^{[1]}$ and $\tilde{W_0} = W^{[2]} W_0^{[1]} + W_0^{[2]}$.

所以如果激活函数是线性的，那么最终只能表示一个线性的分割，是无法对线性不可分的数据集完美分类的。

### 问题三

> 在问题一中，我们手动设置了权重和偏置，使得 MLP 能够完美地对三角形数据集进行分类。然而，在绝大多数现实问题中，决策边界远比这复杂，我们无法通过手动设计来找到合适的参数。
>
> 这本问题中，随机初始化所有权重和偏置，然后利用**Backpropagation**和**Gradient Descent**算法，通过学习数据集来自动优化这些参数。
>
> 此外，您还需要使用之前的数据生成脚本生成一个验证集。

### 第一步：前向传播

**隐藏层与输出层激活函数** $f$ 更改为 Sigmoid 函数 $\sigma(z)$：
$$
\sigma(z) = \frac{1}{1 + e^{-z}}
$$

对于单个样本 $(x, y)$，其中 $y$ 是真实标签（0或1），$o$ 是网络经过 Sigmoid 激活后的输出（一个0到1之间的概率值），损失函数 $L$ 定义为：

$$
L(y, o) = -[y \log(o) + (1-y) \log(1-o)]
$$

其次，我们需要再次明确前向传播的所有计算步骤，这将是推导的基础。

1.  **输入层到隐藏层：**
    $$z^{[2]}_k = W^{[1]}_{1k}x_1 + W^{[1]}_{2k}x_2 + W^{[1]}_{0k} = \left(\sum_{j=1}^2 W^{[1]}_{jk}x_j\right) + W^{[1]}_{0k}$$
    $$h_k = \sigma(z^{[2]}_k) \quad \text{for } k \in \{1, 2, 3\}$$

2.  **隐藏层到输出层：**
    $$z^{[3]} = W^{[2]}_1h_1 + W^{[2]}_2h_2 + W^{[2]}_3h_3 + W^{[2]}_0 = \left(\sum_{j=1}^3 W^{[2]}_jh_j\right) + W^{[2]}_0$$
    $$o = \sigma(z^{[3]})$$

3.  **损失函数 (单个样本)：**
    $$L(y, o) = -[y \log(o) + (1-y) \log(1-o)]$$

4.  **需要用到的基础导数：**
    * Sigmoid 函数的导数: $\sigma'(z) = \frac{d\sigma(z)}{dz} = \sigma(z)(1-\sigma(z))$
    * BCE 损失函数对输出 $o$ 的导数:
        $$\frac{\partial L}{\partial o} = -\left[ \frac{y}{o} - \frac{1-y}{1-o} \right] = \frac{-(y(1-o) - (1-y)o)}{o(1-o)} = \frac{-(y-yo-o+yo)}{o(1-o)} = \frac{o-y}{o(1-o)}$$

**我们的总目标是：** 利用链式法则，计算损失函数 $L$ 对网络中每一个参数 ($W^{[2]}_j, W^{[2]}_0, W^{[1]}_{jk}, W^{[1]}_{0k}$) 的梯度。

---

### 第二步：输出层参数的梯度推导

我们从最靠近损失函数的参数开始，即从隐藏层到输出层的权重 $W^{[2]}$ 和偏置 $W^{[2]}_0$。

#### **1. 目标：计算 $\frac{\partial L}{\partial W^{[2]}_j}$ (以任意一个 $j \in \{1, 2, 3\}$ 为例)**

根据链式法则，损失 $L$ 通过 $o$ 和 $z^{[3]}$ 对 $W^{[2]}_j$ 产生影响。其传播路径为：
$L \rightarrow o \rightarrow z^{[3]} \rightarrow W^{[2]}_j$

因此，我们可以将偏导数写成三个部分相乘：
$$\frac{\partial L}{\partial W^{[2]}_j} = \frac{\partial L}{\partial o} \cdot \frac{\partial o}{\partial z^{[3]}} \cdot \frac{\partial z^{[3]}}{\partial W^{[2]}_j}$$

现在，我们一步一步计算这三个部分：

* **第一部分 $\frac{\partial L}{\partial o}$**:
    根据准备工作中推导的结果：
    $$\frac{\partial L}{\partial o} = \frac{o-y}{o(1-o)}$$

* **第二部分 $\frac{\partial o}{\partial z^{[3]}}$**:
    这是 Sigmoid 函数的导数，因为 $o = \sigma(z^{[3]})$：
    $$\frac{\partial o}{\partial z^{[3]}} = \sigma'(z^{[3]}) = \sigma(z^{[3]})(1-\sigma(z^{[3]})) = o(1-o)$$

* **第三部分 $\frac{\partial z^{[3]}}{\partial W^{[2]}_j}$**:
    我们看 $z^{[3]}$ 的定义式: $z^{[3]} = W^{[2]}_1h_1 + W^{[2]}_2h_2 + W^{[2]}_3h_3 + W^{[2]}_0$。
    对这个和式求关于 $W^{[2]}_j$ 的偏导数，只有第 $j$ 项不是常数，其系数为 $h_j$。
    $$\frac{\partial z^{[3]}}{\partial W^{[2]}_j} = h_j$$

**最后，将三部分相乘：**
$$\frac{\partial L}{\partial W^{[2]}_j} = \left( \frac{o-y}{o(1-o)} \right) \cdot \left( o(1-o) \right) \cdot \left( h_j \right)$$
可以看到，$o(1-o)$ 项被完美抵消了。
$$\boxed{\frac{\partial L}{\partial W^{[2]}_j} = (o-y)h_j}$$

#### **2. 目标：计算 $\frac{\partial L}{\partial W^{[2]}_0}$**

过程非常相似，传播路径为 $L \rightarrow o \rightarrow z^{[3]} \rightarrow W^{[2]}_0$。
$$\frac{\partial L}{\partial W^{[2]}_0} = \frac{\partial L}{\partial o} \cdot \frac{\partial o}{\partial z^{[3]}} \cdot \frac{\partial z^{[3]}}{\partial W^{[2]}_0}$$
前两项的计算和上面完全一样。我们只需要计算第三项：

* **第三部分 $\frac{\partial z^{[3]}}{\partial W^{[2]}_0}$**:
    对 $z^{[3]} = (\sum W^{[2]}_jh_j) + W^{[2]}_0$ 求关于 $W^{[2]}_0$ 的偏导数，结果为 1。
    $$\frac{\partial z^{[3]}}{\partial W^{[2]}_0} = 1$$

**将三部分相乘：**
$$\frac{\partial L}{\partial W^{[2]}_0} = \left( \frac{o-y}{o(1-o)} \right) \cdot \left( o(1-o) \right) \cdot 1$$
$$\boxed{\frac{\partial L}{\partial W^{[2]}_0} = o-y}$$

为了方便后续计算，我们定义**输出层误差项 $\delta^{[3]}$** 为 $\frac{\partial L}{\partial z^{[3]}}$。
$$\delta^{[3]} \equiv \frac{\partial L}{\partial z^{[3]}} = \frac{\partial L}{\partial o} \cdot \frac{\partial o}{\partial z^{[3]}} = o-y$$
这样，输出层的梯度可以简洁地表示为：
* $\frac{\partial L}{\partial W^{[2]}_j} = \delta^{[3]} h_j$
* $\frac{\partial L}{\partial W^{[2]}_0} = \delta^{[3]}$

---

### 第三步：隐藏层参数的梯度推导

现在我们继续向后传播，计算输入层到隐藏层参数的梯度。

#### **1. 目标：计算 $\frac{\partial L}{\partial W^{[1]}_{jk}}$ (以任意一个 $j \in \{1, 2\}, k \in \{1, 2, 3\}$ 为例)**

这个链条更长。$W^{[1]}_{jk}$ 通过影响 $z^{[2]}_k$，然后影响 $h_k$，再影响 $z^{[3]}$，接着影响 $o$，最终影响损失 $L$。
传播路径为: $L \rightarrow z^{[3]} \rightarrow h_k \rightarrow z^{[2]}_k \rightarrow W^{[1]}_{jk}$

我们将偏导数写成四部分相乘：
$$\frac{\partial L}{\partial W^{[1]}_{jk}} = \frac{\partial L}{\partial z^{[3]}} \cdot \frac{\partial z^{[3]}}{\partial h_k} \cdot \frac{\partial h_k}{\partial z^{[2]}_k} \cdot \frac{\partial z^{[2]}_k}{\partial W^{[1]}_{jk}}$$

我们再次分步计算：

* **第一部分 $\frac{\partial L}{\partial z^{[3]}}$**:
    这正是我们刚刚定义的输出层误差项 $\delta^{[3]}$。
    $$\frac{\partial L}{\partial z^{[3]}} = \delta^{[3]} = o-y$$

* **第二部分 $\frac{\partial z^{[3]}}{\partial h_k}$**:
    我们看 $z^{[3]}$ 的定义式: $z^{[3]} = W^{[2]}_1h_1 + ... + W^{[2]}_kh_k + ... + W^{[2]}_3h_3 + W^{[2]}_0$。
    对这个和式求关于 $h_k$ 的偏导数，其系数为 $W^{[2]}_k$。
    $$\frac{\partial z^{[3]}}{\partial h_k} = W^{[2]}_k$$

* **第三部分 $\frac{\partial h_k}{\partial z^{[2]}_k}$**:
    这是隐藏层第 k 个神经元的 Sigmoid 激活函数导数，因为 $h_k = \sigma(z^{[2]}_k)$：
    $$\frac{\partial h_k}{\partial z^{[2]}_k} = \sigma'(z^{[2]}_k) = h_k(1-h_k)$$

* **第四部分 $\frac{\partial z^{[2]}_k}{\partial W^{[1]}_{jk}}$**:
    我们看 $z^{[2]}_k$ 的定义式: $z^{[2]}_k = W^{[1]}_{1k}x_1 + W^{[1]}_{2k}x_2 + W^{[1]}_{0k}$。
    对这个和式求关于 $W^{[1]}_{jk}$ 的偏导数，其系数为 $x_j$。
    $$\frac{\partial z^{[2]}_k}{\partial W^{[1]}_{jk}} = x_j$$

**最后，将四部分相乘：**
$$\frac{\partial L}{\partial W^{[1]}_{jk}} = (o-y) \cdot W^{[2]}_k \cdot h_k(1-h_k) \cdot x_j$$
$$\boxed{\frac{\partial L}{\partial W^{[1]}_{jk}} = \delta^{[3]} W^{[2]}_k \sigma'(z^{[2]}_k) x_j}$$

#### **2. 目标：计算 $\frac{\partial L}{\partial W^{[1]}_{0k}}$**

过程与上一步几乎完全相同，只有最后一个分量不同。
$$\frac{\partial L}{\partial W^{[1]}_{0k}} = \frac{\partial L}{\partial z^{[3]}} \cdot \frac{\partial z^{[3]}}{\partial h_k} \cdot \frac{\partial h_k}{\partial z^{[2]}_k} \cdot \frac{\partial z^{[2]}_k}{\partial W^{[1]}_{0k}}$$
前三项不变，我们只计算第四项：

* **第四部分 $\frac{\partial z^{[2]}_k}{\partial W^{[1]}_{0k}}$**:
    对 $z^{[2]}_k = (\sum W^{[1]}_{jk}x_j) + W^{[1]}_{0k}$ 求关于 $W^{[1]}_{0k}$ 的偏导数，结果为 1。
    $$\frac{\partial z^{[2]}_k}{\partial W^{[1]}_{0k}} = 1$$

**将四部分相乘：**
$$\frac{\partial L}{\partial W^{[1]}_{0k}} = (o-y) \cdot W^{[2]}_k \cdot h_k(1-h_k) \cdot 1$$
$$\boxed{\frac{\partial L}{\partial W^{[1]}_{0k}} = \delta^{[3]} W^{[2]}_k \sigma'(z^{[2]}_k)}$$

同样地，我们定义**隐藏层误差项 $\delta^{[2]}_k$** 为 $\frac{\partial L}{\partial z^{[2]}_k}$。
$$\delta^{[2]}_k \equiv \frac{\partial L}{\partial z^{[2]}_k} = \frac{\partial L}{\partial z^{[3]}} \cdot \frac{\partial z^{[3]}}{\partial h_k} \cdot \frac{\partial h_k}{\partial z^{[2]}_k} = \delta^{[3]} W^{[2]}_k \sigma'(z^{[2]}_k)$$
这个定义清晰地展示了误差是如何从输出层（$\delta^{[3]}$）通过权重（$W^{[2]}_k$）传播回隐藏层的。

利用这个误差项，隐藏层的梯度可以简洁地表示为：
* $\frac{\partial L}{\partial W^{[1]}_{jk}} = \delta^{[2]}_k x_j$
* $\frac{\partial L}{\partial W^{[1]}_{0k}} = \delta^{[2]}_k$

### 第四步：总结

我们已经严格推导出了所有参数的梯度表达式：

**1. 输出层误差:**
$$\delta^{[3]} = o - y$$
**2. 输出层梯度:**
$$\frac{\partial L}{\partial W^{[2]}_j} = \delta^{[3]} h_j$$
$$\frac{\partial L}{\partial W^{[2]}_0} = \delta^{[3]}$$

**3. 隐藏层误差:**
$$\delta^{[2]}_k = \delta^{[3]} W^{[2]}_k \sigma'(z^{[2]}_k) = (o - y) W^{[2]}_k h_k(1-h_k)$$
**4. 隐藏层梯度:**
$$\frac{\partial L}{\partial W^{[1]}_{jk}} = \delta^{[2]}_k x_j$$
$$\frac{\partial L}{\partial W^{[1]}_{0k}} = \delta^{[2]}_k$$

至此，每一步的推导都已完成。在编程实现时，我们会先进行一次完整的前向传播，计算出所有的 $z^{[2]}_k, h_k, z^{[3]}, o$，然后根据上述公式，从后向前依次计算出 $\delta^{[3]}, \delta^{[2]}_k$，并最终算出所有梯度，用于更新参数。

我们编写代码进行测试（测试集的 seed 是 42, 验证集的 seed 是 666)：

![image-20251008114256163](C:\Users\95432\AppData\Roaming\Typora\typora-user-images\image-20251008114256163.png)

![image-20251008114304378](C:\Users\95432\AppData\Roaming\Typora\typora-user-images\image-20251008114304378.png)

参考代码

```python
def sigmoid(z):
    """Sigmoid 激活函数"""
    return 1 / (1 + np.exp(-z))

def sigmoid_derivative(s):
    """Sigmoid 激活函数的导数，输入s是sigmoid的输出"""
    return s * (1 - s)

def binary_cross_entropy_loss(y_true, y_pred):
    """二元交叉熵损失函数"""
    # 增加一个小的 epsilon 防止 log(0)
    epsilon = 1e-12
    y_pred = np.clip(y_pred, epsilon, 1. - epsilon)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

# --- 3. MLP 类 ---
class MLP:
    """一个简单的多层感知机实现"""
    def __init__(self, input_size=2, hidden_size=3, output_size=1):
        # 初始化网络结构
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        
        # 随机初始化权重和偏置 (对应 W[1], W0[1], W[2], W0[2])
        # 使用 Xavier/Glorot 初始化思想，乘以一个小数防止梯度饱和
        self.W1 = np.random.randn(self.input_size, self.hidden_size) * np.sqrt(1. / self.input_size)
        self.b1 = np.zeros((1, self.hidden_size))
        self.W2 = np.random.randn(self.hidden_size, self.output_size) * np.sqrt(1. / self.hidden_size)
        self.b2 = np.zeros((1, self.output_size))
        
    def forward(self, X):
        """前向传播"""
        # 隐藏层计算 (z[2] 和 h)
        self.z2 = X @ self.W1 + self.b1
        self.h = sigmoid(self.z2)
        
        # 输出层计算 (z[3] 和 o)
        self.z3 = self.h @ self.W2 + self.b2
        self.output = sigmoid(self.z3)
        
        return self.output

    def backward(self, X, y):
        """反向传播"""
        num_samples = X.shape[0]
        
        # ---- 输出层梯度 ----
        # 输出层误差 δ[3] = o - y
        delta3 = self.output - y
        
        # dL/dW[2] = h.T * δ[3]
        dW2 = self.h.T @ delta3
        # dL/dW0[2] = sum(δ[3])
        db2 = np.sum(delta3, axis=0, keepdims=True)
        
        # ---- 隐藏层梯度 ----
        # 隐藏层误差 δ[2] = δ[3] * W[2].T * σ'(z[2])
        delta2 = (delta3 @ self.W2.T) * sigmoid_derivative(self.h)
        
        # dL/dW[1] = X.T * δ[2]
        dW1 = X.T @ delta2
        # dL/dW0[1] = sum(δ[2])
        db1 = np.sum(delta2, axis=0, keepdims=True)
        
        # 平均梯度
        self.grads = {
            'dW1': dW1 / num_samples, 'db1': db1 / num_samples,
            'dW2': dW2 / num_samples, 'db2': db2 / num_samples
        }

    def update_weights(self, learning_rate):
        """梯度下降更新权重"""
        self.W1 -= learning_rate * self.grads['dW1']
        self.b1 -= learning_rate * self.grads['db1']
        self.W2 -= learning_rate * self.grads['dW2']
        self.b2 -= learning_rate * self.grads['db2']

    def train(self, X, y, epochs=10000, learning_rate=0.1, print_loss_every=1000):
        """训练模型"""
        print("开始训练...")
        for epoch in range(epochs):
            # 1. 前向传播
            predictions = self.forward(X)
            
            # 2. 计算损失 (用于监控)
            loss = binary_cross_entropy_loss(y, predictions)
            
            # 3. 反向传播
            self.backward(X, y)
            
            # 4. 更新权重
            self.update_weights(learning_rate)
            
            if (epoch + 1) % print_loss_every == 0:
                print(f"Epoch {epoch + 1}/{epochs}, Loss: {loss:.6f}")
        print("训练完成!")
        
    def predict(self, X):
        """使用训练好的模型进行预测"""
        predictions = self.forward(X)
        return (predictions > 0.5).astype(int)

# --- 4. 可视化函数 ---
def plot_decision_boundary(model, X, y):
    """绘制决策边界和数据点"""
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    h = 0.02  # 网格步长

    xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
    
    # 对网格中的每个点进行预测
    grid_points = np.c_[xx.ravel(), yy.ravel()]
    Z = model.predict(grid_points)
    Z = Z.reshape(xx.shape)

    # 绘制背景和等高线
    plt.figure(figsize=(7, 5))
    plt.contourf(xx, yy, Z, cmap=plt.cm.RdYlBu, alpha=0.6)
    
    # 绘制数据点
    scatter = plt.scatter(X[:, 0], X[:, 1], c=y.ravel(), cmap=plt.cm.RdYlBu, edgecolors='k')
    
    
    plt.title("MLP Decision Boundary (Learned via Backpropagation)")
    plt.xlabel("$x_1$")
    plt.ylabel("$x_2$")
    plt.legend(handles=scatter.legend_elements()[0], labels=['Class 0', 'Class 1'])
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.savefig('./res.png')
    plt.show()
```

