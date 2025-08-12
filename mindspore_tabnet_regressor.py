import mindspore.nn as nn
import numpy as np
from .mindspore_utils import filter_weights
from .mindspore_tab_model import MindSporeTabModel


class MindSporeTabNetRegressor(MindSporeTabModel):
    """用于回归任务的MindSpore TabNet模型。"""

    def __post_init__(self):
        super(MindSporeTabNetRegressor, self).__post_init__()
        self._task = 'regression'
        self._default_loss = nn.MSELoss()
        self._default_metric = 'mse'

    def prepare_target(self, y):
        """
        回归任务的目标无需特殊准备。
        """
        return y

    def compute_loss(self, y_pred, y_true):
        """
        计算损失。
        """
        return self.loss_fn(y_pred, y_true)

    def update_fit_params(
        self,
        X_train,
        y_train,
        eval_set,
        weights
    ):
        """
        更新与回归任务相关的fit参数。
        """
        if len(y_train.shape) != 2:
            msg = "目标y应为2D数组: (n_samples, n_regression_tasks) " + \
                  f"但给定的y_train.shape={y_train.shape}。\n" + \
                  "对于单任务回归，请使用 y.reshape(-1, 1)。"
            raise ValueError(msg)
        self.output_dim = y_train.shape[1]
        self.preds_mapper = None

        self.updated_weights = weights
        if self.updated_weights is not None:
             filter_weights(self.updated_weights)

    def predict_func(self, outputs):
        """
        回归任务的预测函数直接返回输出。
        """
        return outputs

    def stack_batches(self, list_y_true, list_y_score):
        """
        堆叠批次结果。
        """
        y_true = np.vstack(list_y_true)
        y_score = np.vstack(list_y_score)
        return y_true, y_score