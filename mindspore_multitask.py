# mindspore_multitask.py

import mindspore as ms
import mindspore.nn as nn
import mindspore.ops as ops
import numpy as np
from scipy.special import softmax
from .mindspore_utils import create_dataloaders, filter_weights
from .mindspore_tab_model import MindSporeTabModel
from .mindspore_multiclass_utils import infer_multitask_output, check_output_dim
import scipy


class MindSporeTabNetMultiTaskClassifier(MindSporeTabModel):
    """用于多任务分类的MindSpore TabNet模型。"""

    def __post_init__(self):
        super(MindSporeTabNetMultiTaskClassifier, self).__post_init__()
        self._task = 'classification'
        # MindSpore的CrossEntropyLoss是一个类，需要实例化
        self._default_loss = nn.CrossEntropyLoss()
        self._default_metric = 'logloss'

    def prepare_target(self, y):
        """
        对多任务目标进行编码。此方法使用numpy，无需修改。
        """
        y_mapped = y.copy()
        for task_idx in range(y.shape[1]):
            task_mapper = self.target_mapper[task_idx]
            y_mapped[:, task_idx] = np.vectorize(task_mapper.get)(y[:, task_idx])
        return y_mapped

    def compute_loss(self, y_pred, y_true):
        """
        根据网络输出和目标计算损失。

        参数
        ----------
        y_pred : list of mindspore.Tensor
            网络的输出，每个任务一个张量。
        y_true : mindspore.Tensor
            标签编码后的目标。

        返回
        -------
        loss : mindspore.Tensor
            损失函数(们)的输出。
        """
        loss = 0
        # MindSpore分类损失期望标签为int32
        y_true = y_true.astype(ms.int32)
        if isinstance(self.loss_fn, list):
            # 如果为每个任务指定了不同的损失
            for task_loss, task_output, task_id in zip(
                    self.loss_fn, y_pred, range(len(self.loss_fn))
            ):
                loss += task_loss(task_output, y_true[:, task_id])
        else:
            # 所有任务应用相同的损失函数
            for task_id, task_output in enumerate(y_pred):
                loss += self.loss_fn(task_output, y_true[:, task_id])

        loss /= len(y_pred)
        return loss

    def stack_batches(self, list_y_true, list_y_score):
        """
        堆叠批次结果。此方法使用numpy和scipy，无需修改。
        """
        y_true = np.vstack(list_y_true)
        y_score = []
        for i in range(len(self.output_dim)):
            score = np.vstack([x[i] for x in list_y_score])
            score = softmax(score, axis=1)
            y_score.append(score)
        return y_true, y_score

    def update_fit_params(self, X_train, y_train, eval_set, weights):
        """
        更新与fit相关的参数。此方法主要依赖于multiclass_utils，无需修改。
        """
        output_dim, train_labels = infer_multitask_output(y_train)
        for _, y in eval_set:
            for task_idx in range(y.shape[1]):
                check_output_dim(train_labels[task_idx], y[:, task_idx])
        self.output_dim = output_dim
        self.classes_ = train_labels
        self.target_mapper = [
            {class_label: index for index, class_label in enumerate(classes)}
            for classes in self.classes_
        ]
        self.preds_mapper = [
            {str(index): str(class_label) for index, class_label in enumerate(classes)}
            for classes in self.classes_
        ]
        self.updated_weights = weights
        # filter_weights 将是我们 mindspore_utils.py 中的一个函数
        filter_weights(self.updated_weights)

    def predict(self, X):
        """
        在一个批次上进行预测。

        参数
        ----------
        X : np.ndarray or scipy.sparse.csr_matrix
            输入数据。

        返回
        -------
        results : list of np.array
            最可能类别的预测列表，每个任务一个数组。
        """
        self.model.set_train(False)

        # 假设 create_dataloaders 在 mindspore_utils 中处理稀疏矩阵
        dataloader, _ = create_dataloaders(X, None, [], None, self.batch_size, 0, False, self.pin_memory)

        results = {}
        for data in dataloader:
            features = data[0]  # Dataloader 返回元组
            output, _ = self.model(features)

            # 使用MindSpore API处理输出
            predictions = [
                ops.argmax(nn.Softmax(axis=1)(task_output), axis=1)
                .asnumpy()
                .reshape(-1)
                for task_output in output
            ]

            for task_idx in range(len(self.output_dim)):
                results.setdefault(task_idx, []).append(predictions[task_idx])

        # 结果的重组和映射是纯Python/Numpy操作
        results = [np.hstack(task_res) for task_res in results.values()]
        results = [
            np.vectorize(self.preds_mapper[task_idx].get)(task_res.astype(str))
            for task_idx, task_res in enumerate(results)
        ]
        return results

    def predict_proba(self, X):
        """
        在一个批次上进行分类预测，返回概率。

        参数
        ----------
        X : np.ndarray or scipy.sparse.csr_matrix
            输入数据。

        返回
        -------
        res : list of np.ndarray
            每个任务的类别概率列表。
        """
        self.model.set_train(False)

        dataloader, _ = create_dataloaders(X, None, [], None, self.batch_size, 0, False, self.pin_memory)

        results = {}
        for data in dataloader:
            features = data[0]
            output, _ = self.model(features)

            # 使用MindSpore API处理输出
            predictions = [
                nn.Softmax(axis=1)(task_output).asnumpy()
                for task_output in output
            ]
            for task_idx in range(len(self.output_dim)):
                results.setdefault(task_idx, []).append(predictions[task_idx])

        res = [np.vstack(task_res) for task_res in results.values()]
        return res