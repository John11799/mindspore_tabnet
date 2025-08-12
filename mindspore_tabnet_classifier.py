# mindspore_tabnet/mindspore_tabnet_classifier.py

import mindspore as ms
import mindspore.nn as nn
import numpy as np
from scipy.special import softmax
from .mindspore_utils import create_dataloaders
from .mindspore_tab_model import MindSporeTabModel
from .mindspore_multiclass_utils import infer_output_dim, check_output_dim
from dataclasses import dataclass, field # <--- 确保导入了 dataclass
from typing import Any # <--- 确保导入了 Any

#@dataclass
class MindSporeTabNetClassifier(MindSporeTabModel):

    # 【关键修改】只实现 __post_init__
    def __post_init__(self):
        super(MindSporeTabNetClassifier, self).__post_init__()
        self._task = 'classification'
        self._default_loss = nn.CrossEntropyLoss()
        self._default_metric = 'accuracy'

    def weight_updater(self, weights):
        """
        根据target_mapper更新权重字典。此方法使用纯Python，无需修改。
        """
        if isinstance(weights, int):
            return weights
        elif isinstance(weights, dict):
            return {self.target_mapper.get(key): value for key, value in weights.items()}
        else:
            return weights

    def prepare_target(self, y):
        """
        使用 target_mapper 转换目标标签。此方法使用numpy，无需修改。
        """
        return np.vectorize(self.target_mapper.get)(y)

    def compute_loss(self, y_pred, y_true):
        """
        计算损失。MindSpore的CrossEntropyLoss期望标签是int32类型。
        """
        return self.loss_fn(y_pred, y_true.astype(ms.int32))

    def update_fit_params(
            self,
            X_train,
            y_train,
            eval_set,
            weights,
    ):
        """
        更新与fit相关的参数。此方法依赖于multiclass_utils，无需修改。
        """
        output_dim, train_labels = infer_output_dim(y_train)
        for X, y in eval_set:
            check_output_dim(train_labels, y)
        self.output_dim = output_dim
        self._default_metric = ('auc' if self.output_dim == 2 else 'accuracy')
        self.classes_ = train_labels
        self.target_mapper = {
            class_label: index for index, class_label in enumerate(self.classes_)
        }
        self.preds_mapper = {
            str(index): class_label for index, class_label in enumerate(self.classes_)
        }
        self.updated_weights = self.weight_updater(weights)

    def stack_batches(self, list_y_true, list_y_score):
        """
        堆叠批次结果。此方法使用numpy和scipy，无需修改。
        """
        y_true = np.hstack(list_y_true)
        y_score = np.vstack(list_y_score)
        y_score = softmax(y_score, axis=1)
        return y_true, y_score

    def predict_func(self, outputs):
        """
        将模型原始输出转换为最终的类别预测。
        """
        outputs = np.argmax(outputs, axis=1)
        return np.vectorize(self.preds_mapper.get)(outputs.astype(str))

    def predict_proba(self, X):
        """
        对一个批次进行分类预测，返回概率。
        """
        self.model.set_train(False)

        dataloader, _ = create_dataloaders(
            X, None, [], None, self.batch_size, self.num_workers, False, self.pin_memory
        )

        results = []
        for data in dataloader:
            features = data[0]
            output, _ = self.model(features)
            # 使用MindSpore API进行Softmax和转换
            predictions = nn.Softmax(axis=1)(output).asnumpy()
            results.append(predictions)

        res = np.vstack(results)
        return res

    @property
    def _task(self):
        return 'classification'

    @property
    def _default_loss(self):
        return nn.CrossEntropyLoss()

    @property
    def _default_metric(self):
        # 这个逻辑在 fit 方法中被进一步细化，但这里提供一个默认值
        return 'accuracy'