# mindspore_metrics.py

from dataclasses import dataclass
from typing import List
import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    mean_squared_error,
    mean_absolute_error,
    accuracy_score,
    log_loss,
    balanced_accuracy_score,
    mean_squared_log_error,
)
import mindspore as ms
import mindspore.ops as ops


def UnsupervisedLoss(y_pred, embedded_x, obf_vars, eps=1e-9):
    """
    实现无监督损失函数 (MindSpore版本)。
    此版本与原始论文不同，因为它通过取均值进行了缩放，
    使其独立于批量大小和重构特征的数量。

    参数
    ----------
    y_pred : mindspore.Tensor
        重构的预测（带嵌入）。
    embedded_x : mindspore.Tensor
        网络嵌入的原始输入。
    obf_vars : mindspore.Tensor
        用于混淆变量的二进制掩码。
        1表示变量被混淆，因此重构基于此。
    eps : float
        一个小的浮点数，以避免除零错误。
        在特征只有一个值的退化情况下可能会发生。

    返回
    -------
    loss : mindspore.Tensor (float)
        无监督损失，批量样本的平均值。
    """
    errors = y_pred - embedded_x
    reconstruction_errors = ops.mul(errors, obf_vars) ** 2

    batch_means = ops.mean(embedded_x, axis=0)
    # 使用 ops.where 替代 in-place 修改
    batch_means = ops.where(batch_means == 0, ops.ones_like(batch_means), batch_means)

    # ddof=1 意味着计算样本标准差
    batch_stds = ops.std(embedded_x, axis=0, ddof=1) ** 2
    batch_stds = ops.where(batch_stds == 0, batch_means, batch_stds)

    features_loss = ops.matmul(reconstruction_errors, 1 / batch_stds)

    # 计算要重构的混淆变量的数量
    nb_reconstructed_variables = ops.sum(obf_vars, axis=1)

    # 取重构变量误差的均值
    features_loss = features_loss / (nb_reconstructed_variables + eps)

    # 这里我们对每个批次取均值，与论文相反
    loss = ops.mean(features_loss)
    return loss


def UnsupervisedLossNumpy(y_pred, embedded_x, obf_vars, eps=1e-9):
    """
    Numpy版本的无监督损失函数，与原版保持一致，无需修改。
    """
    errors = y_pred - embedded_x
    reconstruction_errors = np.multiply(errors, obf_vars) ** 2
    batch_means = np.mean(embedded_x, axis=0)
    batch_means = np.where(batch_means == 0, 1, batch_means)

    batch_stds = np.std(embedded_x, axis=0, ddof=1) ** 2
    batch_stds = np.where(batch_stds == 0, batch_means, batch_stds)
    features_loss = np.matmul(reconstruction_errors, 1 / batch_stds)
    # 计算要重构的混淆变量的数量
    nb_reconstructed_variables = np.sum(obf_vars, axis=1)
    # 取重构变量误差的均值
    features_loss = features_loss / (nb_reconstructed_variables + eps)
    # 这里我们对每个批次取均值，与论文相反
    loss = np.mean(features_loss)
    return loss


@dataclass
class UnsupMetricContainer:
    """容纳无监督指标列表的容器。"""
    metric_names: List[str]
    prefix: str = ""

    def __post_init__(self):
        self.metrics = Metric.get_metrics_by_names(self.metric_names)
        self.names = [self.prefix + name for name in self.metric_names]

    def __call__(self, y_pred, embedded_x, obf_vars):
        """计算所有指标并存入字典。"""
        logs = {}
        for metric in self.metrics:
            res = metric(y_pred, embedded_x, obf_vars)
            logs[self.prefix + metric._name] = res
        return logs


@dataclass
class MetricContainer:
    """容纳有监督指标列表的容器。"""
    metric_names: List[str]
    prefix: str = ""

    def __post_init__(self):
        self.metrics = Metric.get_metrics_by_names(self.metric_names)
        self.names = [self.prefix + name for name in self.metric_names]

    def __call__(self, y_true, y_pred):
        """计算所有指标并存入字典。"""
        logs = {}
        for metric in self.metrics:
            if isinstance(y_pred, list):
                # 针对多输出回归的情况
                res = np.mean(
                    [metric(y_true[:, i], y_pred[i]) for i in range(len(y_pred))]
                )
            else:
                res = metric(y_true, y_pred)
            logs[self.prefix + metric._name] = res
        return logs


class Metric:
    def __call__(self, y_true, y_pred):
        raise NotImplementedError("自定义指标必须实现此函数")

    @classmethod
    def get_metrics_by_names(cls, names):
        """通过名称获取指标类列表。"""
        available_metrics = cls.__subclasses__()
        available_names = [metric()._name for metric in available_metrics]
        metrics = []
        for name in names:
            assert (
                    name in available_names
            ), f"{name} 不可用, 请从 {available_names} 中选择"
            idx = available_names.index(name)
            metric = available_metrics[idx]()
            metrics.append(metric)
        return metrics


# 以下所有基于sklearn的指标类都无需修改

class AUC(Metric):
    """AUC."""

    def __init__(self):
        self._name = "auc"
        self._maximize = True

    def __call__(self, y_true, y_score):
        return roc_auc_score(y_true, y_score[:, 1])


class Accuracy(Metric):
    """准确率。"""

    def __init__(self):
        self._name = "accuracy"
        self._maximize = True

    def __call__(self, y_true, y_score):
        y_pred = np.argmax(y_score, axis=1)
        return accuracy_score(y_true, y_pred)


class BalancedAccuracy(Metric):
    """平衡准确率。"""

    def __init__(self):
        self._name = "balanced_accuracy"
        self._maximize = True

    def __call__(self, y_true, y_score):
        y_pred = np.argmax(y_score, axis=1)
        return balanced_accuracy_score(y_true, y_pred)


class LogLoss(Metric):
    """对数损失。"""

    def __init__(self):
        self._name = "logloss"
        self._maximize = False

    def __call__(self, y_true, y_score):
        return log_loss(y_true, y_score)


class MAE(Metric):
    """平均绝对误差。"""

    def __init__(self):
        self._name = "mae"
        self._maximize = False

    def __call__(self, y_true, y_score):
        return mean_absolute_error(y_true, y_score)


class MSE(Metric):
    """均方误差。"""

    def __init__(self):
        self._name = "mse"
        self._maximize = False

    def __call__(self, y_true, y_score):
        return mean_squared_error(y_true, y_score)


class RMSLE(Metric):
    """均方根对数误差。"""

    def __init__(self):
        self._name = "rmsle"
        self._maximize = False

    def __call__(self, y_true, y_score):
        y_score = np.clip(y_score, a_min=0, a_max=None)
        return np.sqrt(mean_squared_log_error(y_true, y_score))


class UnsupervisedMetric(Metric):
    """
    无监督指标。
    """

    def __init__(self):
        self._name = "unsup_loss"
        self._maximize = False

    def __call__(self, y_pred, embedded_x, obf_vars):
        # 确保调用的是MindSpore版本的损失函数
        loss = UnsupervisedLoss(y_pred, embedded_x, obf_vars)
        return loss.asnumpy().item()  # 从MindSpore Tensor中提取数值


class UnsupervisedNumpyMetric(Metric):
    """
    基于Numpy的无监督指标。
    """

    def __init__(self):
        self._name = "unsup_loss_numpy"
        self._maximize = False

    def __call__(self, y_pred, embedded_x, obf_vars):
        # 这个类无需修改
        return UnsupervisedLossNumpy(
            y_pred,
            embedded_x,
            obf_vars
        )


class RMSE(Metric):
    """
    均方根误差。
    """

    def __init__(self):
        self._name = "rmse"
        self._maximize = False

    def __call__(self, y_true, y_score):
        return np.sqrt(mean_squared_error(y_true, y_score))


def check_metrics(metrics):
    """检查是否提供了自定义指标。"""
    val_metrics = []
    for metric in metrics:
        if isinstance(metric, str):
            val_metrics.append(metric)
        elif issubclass(metric, Metric):
            val_metrics.append(metric()._name)
        else:
            raise TypeError("你需要提供一个有效的指标格式")
    return val_metrics