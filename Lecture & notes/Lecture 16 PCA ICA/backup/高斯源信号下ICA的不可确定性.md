## Bounus：高斯源信号下 ICA 的不可确定性

已知 $X=As$，且 $s\sim \mathcal{N}(0,I)$。

则 $E[X]=E[AS]=AE[S]=0$

$E[XX^T]=E[ASS^TA^T]=AE[SS^T]A^T=AA^T$

令 $A'=AR$，其中 $RR^T=I$ ，则 $X'=A'S=ARS$
$$
E[X']=E[ARS]=ARE[S]=0
$$

$$
E[X'X'^T]=E[ARSS^TR^TA^T]=ARE[SS^T]R^TA^T=ARR^TA^T=AA^T
$$

因此我们发现对于 $A$ 来说，其中信号源服从高斯分布，我们无法区分信号源是由 $A$ 还是 $A'$ 混合出来的。因此很难还原 $S$，因为 $S=A^{-1}X=WX$，即无法确定 $W$ 对观测数据 $X$ 进行 unmixing。

