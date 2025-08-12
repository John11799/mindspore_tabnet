# mindspore_pretrainer.py

import mindspore as ms
import mindspore.ops as ops
import numpy as np
# 确保导入我们计划在utils中创建的新函数和已有的工具函数
from .mindspore_utils import create_pretraining_dataloaders, filter_weights, check_input
from .mindspore_tab_model import MindSporeTabModel
from .mindspore_metrics import (
    UnsupMetricContainer,
    check_metrics,
    UnsupervisedLoss,
)
# 这是一个对未来文件的依赖，我们需要在 mindspore_tab_network.py 中创建它
from . import mindspore_tab_network as tab_network


class MindSporeTabNetPretrainer(MindSporeTabModel):
    """用于TabNet无监督预训练的MindSpore实现。"""

    def __post_init__(self):
        super(MindSporeTabNetPretrainer, self).__post_init__()
        self._task = 'unsupervised'
        # 默认损失函数是我们之前在metrics.py中翻译的函数
        self._default_loss = UnsupervisedLoss
        self._default_metric = 'unsup_loss_numpy'

    def prepare_target(self, y):
        # 无监督学习没有目标y
        return y

    def compute_loss(self, output, embedded_x, obf_vars):
        """计算无监督损失。"""
        return self.loss_fn(output, embedded_x, obf_vars)

    def update_fit_params(self, weights):
        """更新与fit相关的参数。"""
        self.updated_weights = weights
        if self.updated_weights is not None and isinstance(self.updated_weights, int):
            if self.updated_weights == 1:
                # 在无监督场景下，权重为1意味着没有权重
                self.updated_weights = None

        if self.updated_weights is not None:
            filter_weights(self.updated_weights)
        self.preds_mapper = None

    def fit(
            self,
            X_train,
            eval_set=None,
            eval_name=None,
            loss_fn=None,
            pretraining_ratio=0.5,
            weights=0,
            max_epochs=100,
            patience=10,
            batch_size=1024,
            virtual_batch_size=128,
            num_workers=0,
            drop_last=True,
            callbacks=None,
            pin_memory=True,
            warm_start=False
    ):
        """训练一个存储在 self.model 中的神经网络。"""
        self.max_epochs = max_epochs
        self.patience = patience
        self.batch_size = batch_size
        self.virtual_batch_size = virtual_batch_size
        self.num_workers = num_workers
        self.drop_last = drop_last
        self.input_dim = X_train.shape[1]
        self._stop_training = False
        self.pin_memory = pin_memory and (self.device_target != "CPU")
        self.pretraining_ratio = pretraining_ratio

        eval_set = eval_set if eval_set else []

        self.loss_fn = loss_fn if loss_fn is not None else self._default_loss

        check_input(X_train)
        self.update_fit_params(weights)

        # 【已修改】调用内部方法来验证评估集
        eval_names = self._validate_eval_set(eval_set, eval_name)

        # 【已修改】调用新的专用数据加载器函数
        train_dataloader, valid_dataloaders = create_pretraining_dataloaders(
            X_train, eval_set, self.updated_weights, self.batch_size,
            self.num_workers, self.drop_last, self.pin_memory
        )

        if not hasattr(self, "model") or self.model is None or not warm_start:
            self._set_network()

        self._update_network_params()
        self._set_metrics(eval_names)
        self._set_optimizer()
        self._set_callbacks(callbacks)

        self._callback_container.on_train_begin()

        for epoch_idx in range(self.max_epochs):
            self._callback_container.on_epoch_begin(epoch_idx)
            self._train_epoch(train_dataloader)

            for eval_name, valid_dataloader in zip(eval_names, valid_dataloaders):
                self._predict_epoch(eval_name, valid_dataloader)

            self._callback_container.on_epoch_end(epoch_idx, logs=self.history.epoch_metrics)

            if self._stop_training:
                break

        self._callback_container.on_train_end()
        self.model.set_train(False)

    def _set_network(self):
        """设置网络和解释矩阵。"""
        ms.set_seed(self.seed)

        self.group_matrix = self._create_group_matrix()

        # 实例化MindSporeTabNetPretraining网络
        self.model = tab_network.MindSporeTabNetPretraining(
            input_dim=self.input_dim,
            pretraining_ratio=self.pretraining_ratio,
            n_d=self.n_d, n_a=self.n_a, n_steps=self.n_steps,
            gamma=self.gamma, cat_idxs=self.cat_idxs, cat_dims=self.cat_dims,
            cat_emb_dim=self.cat_emb_dim, n_independent=self.n_independent,
            n_shared=self.n_shared, n_shared_decoder=self.n_shared_decoder,
            n_indep_decoder=self.n_indep_decoder, epsilon=self.epsilon,
            virtual_batch_size=self.virtual_batch_size, momentum=self.momentum,
            mask_type=self.mask_type,
            group_attention_matrix=ms.Tensor(self.group_matrix, dtype=ms.float32)
        )

        self.reducing_matrix = self._create_explain_matrix()

    def _update_network_params(self):
        """更新网络参数。"""
        super()._update_network_params()
        self.model.pretraining_ratio = self.pretraining_ratio

    def _set_metrics(self, eval_names):
        """设置与指标相关的属性。"""
        metrics = [self._default_metric]
        metrics = check_metrics(metrics)
        self._metric_container_dict = {
            name: UnsupMetricContainer(metrics, prefix=f"{name}_") for name in eval_names
        }
        self._metrics = [mc.metrics for mc in self._metric_container_dict.values()]
        self._metrics_names = [mc.names for mc in self._metric_container_dict.values()]
        self.early_stopping_metric = self._metrics_names[-1][0] if self._metrics_names and self._metrics_names[
            -1] else None

    def _train_epoch(self, train_loader):
        """
        MindSpore: 重写的训练周期函数，以适应无监督学习的特定需求。
        """
        self.model.set_train(True)

        def forward_fn(X):
            output, embedded_x, obf_vars = self.model(X)
            loss = self.compute_loss(output, embedded_x, obf_vars)
            return loss

        grad_fn = ms.value_and_grad(forward_fn, None, self._optimizer.parameters)

        for batch_idx, data in enumerate(train_loader):
            # Dataloader 返回的是一个元组，即使只有一个元素
            X = data[0]
            self._callback_container.on_batch_begin(batch_idx)

            loss, grads = grad_fn(X)
            if self.clip_value > 0:
                grads = ops.clip_by_global_norm(grads, self.clip_value)
            self._optimizer(grads)

            batch_logs = {"batch_size": X.shape[0], "loss": loss.asnumpy().item()}
            self._callback_container.on_batch_end(batch_idx, batch_logs)

        self.history.epoch_metrics.update({})

    def _predict_epoch(self, name, loader):
        """在一个epoch上进行预测并更新指标。"""
        self.model.set_train(False)

        list_output, list_embedded_x, list_obfuscation = [], [], []
        for data in loader:
            X = data[0]
            output, embedded_x, obf_vars = self._predict_batch(X)
            list_output.append(output.asnumpy())
            list_embedded_x.append(embedded_x.asnumpy())
            list_obfuscation.append(obf_vars.asnumpy())

        output, embedded_x, obf_vars = self.stack_batches(
            list_output, list_embedded_x, list_obfuscation
        )

        metrics_logs = self._metric_container_dict[name](output, embedded_x, obf_vars)
        self.model.set_train(True)
        self.history.epoch_metrics.update(metrics_logs)

    def _predict_batch(self, X):
        """预测一个批次的数据。"""
        return self.model(X)

    def stack_batches(self, list_output, list_embedded_x, list_obfuscation):
        """堆叠批次结果，此方法使用numpy，无需修改。"""
        output = np.vstack(list_output)
        embedded_x = np.vstack(list_embedded_x)
        obf_vars = np.vstack(list_obfuscation)
        return output, embedded_x, obf_vars

    def predict(self, X):
        """
        进行预测，返回重构的输出和嵌入后的输入。
        """
        self.model.set_train(False)
        dataloader = create_pretraining_dataloaders(
            X, [], None, self.batch_size, 0, False, self.pin_memory
        )[0]

        results = []
        embedded_res = []
        for data in dataloader:
            features = data[0]
            output, embeded_x, _ = self.model(features)
            results.append(output.asnumpy())
            embedded_res.append(embeded_x.asnumpy())

        res_output = np.vstack(results)
        embedded_inputs = np.vstack(embedded_res)
        return res_output, embedded_inputs

    # 【已添加】将验证函数作为内部方法
    def _validate_eval_set(self, eval_set, eval_name):
        """
        (MindSpore 版本)
        检查评估集的形状是否与X_train兼容。
        """
        if eval_name is None and eval_set:
            eval_name = [f"val_{i}" for i in range(len(eval_set))]

        assert len(eval_set) == len(eval_name), \
            "eval_set 和 eval_name 必须有相同的长度"

        for set_nb, X in enumerate(eval_set):
            check_input(X)  # 假设 check_input 在 mindspore_utils 中
            msg = (
                f"评估集 {set_nb} ({X.shape[1]}) 与 X_train ({self.input_dim}) 的列数不同"
            )
            assert X.shape[1] == self.input_dim, msg
        return eval_name