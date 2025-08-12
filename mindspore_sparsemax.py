# mindspore_sparsemax.py
import mindspore as ms
import mindspore.nn as nn
import mindspore.ops as ops


def _make_ix_like(input_tensor, axis):
    """
    创建一个与输入张量在指定轴上具有相同维度的索引张量。
    在 MindSpore 中，可以直接使用 ops.arange。
    """
    d = input_tensor.shape[axis]
    # MindSpore 的 arange 在 2.0 版本后推荐使用 Tensor 作为输入
    rho = ops.arange(1, d + 1).astype(input_tensor.dtype)

    # 为了广播，调整 rho 的形状
    view = [1] * input_tensor.ndim
    view[axis] = d
    rho = rho.reshape(view)
    return rho


class Sparsemax(nn.Cell):
    """
    Sparsemax 激活函数的 MindSpore 实现。
    它会产生稀疏的概率分布。此实现仅包含前向传播逻辑，
    并依赖 MindSpore 的自动微分来计算反向传播。

    参数
    ----------
    axis : int, optional (default=-1)
        应用 Sparsemax 的维度。
    """

    def __init__(self, axis=-1):
        super(Sparsemax, self).__init__()
        self.axis = axis
        self.sort = ops.Sort(axis=self.axis, descending=True)
        self.cumsum = ops.CumSum()
        self.gather_d = ops.GatherD()

    def construct(self, x):
        """
        Sparsemax 的前向传播。
        """
        # 为了数值稳定性，减去最大值
        max_val = x.max(axis=self.axis, keepdims=True)
        x = x - max_val

        # 核心算法：计算阈值 tau
        input_srt, _ = self.sort(x)

        # 创建索引 rho
        rhos = _make_ix_like(x, self.axis)

        input_cumsum = self.cumsum(input_srt, self.axis)

        # 这里的-1是为了匹配PyTorch版本中cumsum-1的逻辑
        # 在寻找阈值的公式中，通常是 k*z_k > cumsum(z)_k - 1
        # 但我们也可以直接在比较时加上1，即 1 + k*z_k > cumsum(z)_k
        # 这里为了与PyTorch版本代码保持一致，我们使用cumsum-1
        input_cumsum = input_cumsum - 1

        # 找到满足 rho * z_k > cumsum(z)_k-1 的支持集
        support = rhos * input_srt > input_cumsum
        support_size = support.sum(self.axis, keepdims=True)

        # 找到阈值 tau
        # gather_d 需要索引是 int32
        tau_idx = ops.cast(support_size - 1, ms.int32)
        tau = self.gather_d(input_cumsum, self.axis, tau_idx)
        tau /= support_size.astype(x.dtype)

        # 计算最终输出
        output = ops.maximum(x - tau, ops.zeros_like(x))
        return output