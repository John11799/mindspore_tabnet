# mindspore_tabnet/mindspore_tab_model.py

from dataclasses import dataclass, field
from typing import List, Any, Dict
import mindspore as ms
import mindspore.nn as nn
import mindspore.ops as ops
import numpy as np
from scipy.special import softmax
from scipy.sparse import csc_matrix
from abc import abstractmethod
from sklearn.base import BaseEstimator
import io
import json
from pathlib import Path
import shutil
import zipfile
import warnings
import copy
import scipy

# 导入我们翻译的其他模块
from . import mindspore_tab_network as tab_network
from .mindspore_utils import (
    create_dataloaders,
    define_device,
    ComplexEncoder,
    check_input,
    check_warm_start,
    create_group_matrix,
    create_explain_matrix,
    check_embedding_parameters,
    validate_eval_set,
    filter_weights,
)
from .mindspore_callbacks import (
    CallbackContainer,
    History,
    EarlyStopping,
    LRSchedulerCallback,
)
from .mindspore_metrics import MetricContainer, check_metrics
from .mindspore_multiclass_utils import infer_output_dim, check_output_dim

# 导入PyTorch仅用于在__init__中进行类型检查和API转换
import torch


@dataclass
class MindSporeTabModel(BaseEstimator):
    """
    MindSpore版本的TabNet模型【抽象基类】。
    严格遵循原始 pytorch-tabnet 的 dataclass + __post_init__ 设计模式。
    """
    n_d: int = 8
    n_a: int = 8
    n_steps: int = 3
    gamma: float = 1.3
    cat_idxs: List[int] = field(default_factory=list)
    cat_dims: List[int] = field(default_factory=list)
    cat_emb_dim: Any = 1
    n_independent: int = 2
    n_shared: int = 2
    epsilon: float = 1e-15
    momentum: float = 0.02
    lambda_sparse: float = 1e-3
    seed: int = 0
    clip_value: float = 1.0
    verbose: int = 1
    optimizer_fn: Any = torch.optim.Adam
    optimizer_params: Dict = field(default_factory=lambda: dict(lr=2e-2))
    scheduler_fn: Any = None
    scheduler_params: Dict = field(default_factory=dict)
    mask_type: str = "sparsemax"
    input_dim: int = None
    output_dim: Any = None
    device_name: str = "auto"
    n_shared_decoder: int = 1
    n_indep_decoder: int = 1
    grouped_features: List[List[int]] = field(default_factory=list)
    for_export: bool = False

    def __post_init__(self):
        self.batch_size = 1024
        self.virtual_batch_size = 128
        ms.set_seed(self.seed)

        self.device_target = define_device(self.device_name)
        if self.verbose > 0:
            warnings.warn(f"Device used : {self.device_target}")

        self.optimizer_fn_torch = copy.deepcopy(self.optimizer_fn)
        self.scheduler_fn_torch = copy.deepcopy(self.scheduler_fn)
        self.optimizer_fn, self.optimizer_params = self._translate_optimizer(self.optimizer_fn_torch,
                                                                             self.optimizer_params)

        updated_params = check_embedding_parameters(self.cat_dims, self.cat_idxs, self.cat_emb_dim)
        self.cat_dims, self.cat_idxs, self.cat_emb_dim = updated_params

        self.model = None

        self.for_export = self.for_export

    def _translate_optimizer(self, opt_fn, opt_params):
        """将PyTorch优化器API映射到MindSpore优化器API"""
        params = opt_params.copy()
        if 'lr' in params:
            params['learning_rate'] = params.pop('lr')

        if opt_fn in [torch.optim.Adam, torch.optim.AdamW]:
            if self.verbose > 0 and opt_fn == torch.optim.AdamW:
                warnings.warn("`AdamW` not found in `mindspore.nn`. Falling back to `mindspore.nn.Adam`.")
            return nn.Adam, params
        elif opt_fn == torch.optim.SGD:
            return nn.SGD, params
        else:
            raise ValueError(f"Optimizer {opt_fn} is not supported for MindSpore translation.")

    def __update__(self, **kwargs):
        """更新模型参数，主要用于预训练加载。"""
        update_list = [
            "cat_dims", "cat_emb_dim", "cat_idxs", "input_dim", "mask_type",
            "n_a", "n_d", "n_independent", "n_shared", "n_steps", "grouped_features",
        ]
        for var_name, value in kwargs.items():
            if var_name in update_list:
                previous_val = getattr(self, var_name, None)
                if previous_val is not None and previous_val != value:
                    wrn_msg = f"Pretraining: {var_name} changed from {previous_val} to {value}"
                    warnings.warn(wrn_msg)
                setattr(self, var_name, value)

    def fit(
            self,
            X_train,
            y_train,
            eval_set=None,
            eval_name=None,
            eval_metric=None,
            loss_fn=None,
            weights=0,
            max_epochs=100,
            patience=10,
            batch_size=1024,
            virtual_batch_size=128,
            num_workers=0,
            drop_last=True,
            callbacks=None,
            pin_memory=True,
            from_unsupervised=None,
            warm_start=False,
            augmentations=None,
            compute_importance=True
    ):
        """使用MindSpore后端训练神经网络。"""
        self.max_epochs = max_epochs
        self.patience = patience
        self.batch_size = batch_size
        self.virtual_batch_size = virtual_batch_size
        self.num_workers = num_workers
        self.drop_last = drop_last
        self.input_dim = X_train.shape[1]
        self._stop_training = False
        self.pin_memory = pin_memory and (self.device_target != "CPU")
        self.augmentations = augmentations
        self.compute_importance = compute_importance

        if self.augmentations is not None:
            self.augmentations._set_seed()

        eval_set = eval_set if eval_set else []

        # 使用子类中定义的@property _default_loss
        self.loss_fn = loss_fn if loss_fn is not None else self._default_loss

        check_input(X_train)
        check_warm_start(warm_start, from_unsupervised)
        self.update_fit_params(X_train, y_train, eval_set, weights)

        eval_names, eval_set = validate_eval_set(eval_set, eval_name, X_train, y_train)
        train_dataloader, valid_dataloaders = self._construct_loaders(X_train, y_train, eval_set)

        if from_unsupervised is not None:
            self.__update__(**from_unsupervised.get_params())

        if not hasattr(self, "model") or self.model is None or not warm_start:
            self._set_network()

        self._update_network_params()
        self._set_metrics(eval_metric, eval_names)
        self._set_optimizer()
        self._set_callbacks(callbacks)

        if from_unsupervised is not None:
            self.load_weights_from_unsupervised(from_unsupervised)
            warnings.warn("Loading weights from unsupervised pretraining")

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

        if self.compute_importance:
            self.feature_importances_ = self._compute_feature_importances(X_train)

    def predict(self, X):
        """使用MindSpore模型进行预测。"""
        self.model.set_train(False)
        dataloader, _ = create_dataloaders(X, None, [], 0, self.batch_size, self.num_workers, False, self.pin_memory)
        results = []
        for data in dataloader:
            features = data[0]
            # <<< 核心修复 >>>
            if self.for_export:
                output = self.model(features)
            else:
                output, _ = self.model(features)
            predictions = output.asnumpy()
            results.append(predictions)
        res = np.vstack(results)
        return self.predict_func(res)

    def explain(self, X, normalize=False):
        """返回局部解释性。"""
        self.model.set_train(False)
        dataloader, _ = create_dataloaders(X, None, [], 0, self.batch_size, self.num_workers, False, self.pin_memory)
        res_explain = []
        res_masks = {}

        for batch_nb, data in enumerate(dataloader):
            features = data[0]
            M_explain, masks = self.model.forward_masks(features)

            for key, value in masks.items():
                masks[key] = csc_matrix.dot(value.asnumpy(), self.reducing_matrix)

            original_feat_explain = csc_matrix.dot(M_explain.asnumpy(), self.reducing_matrix)
            res_explain.append(original_feat_explain)

            if batch_nb == 0:
                res_masks = masks
            else:
                for key, value in masks.items():
                    res_masks[key] = np.vstack([res_masks[key], value])

        res_explain = np.vstack(res_explain)
        if normalize:
            res_explain /= np.sum(res_explain, axis=1)[:, None]
        return res_explain, res_masks

    def save_model(self, path):
        """使用MindSpore API保存模型。"""
        saved_params = {"init_params": {}, "class_attrs": {}}
        # get_params from BaseEstimator
        init_params = self.get_params()
        #
        init_params["optimizer_fn"] = self.optimizer_fn_torch
        init_params["scheduler_fn"] = self.scheduler_fn_torch
        saved_params["init_params"] = init_params

        # save preds_mapper in class_attrs
        if hasattr(self, "preds_mapper"):
            saved_params["class_attrs"]["preds_mapper"] = self.preds_mapper

        Path(path).mkdir(parents=True, exist_ok=True)

        with open(Path(path).joinpath("model_params.json"), "w", encoding="utf8") as f:
            json.dump(saved_params, f, cls=ComplexEncoder)

        ms.save_checkpoint(self.model, str(Path(path).joinpath("network.ckpt")))

        shutil.make_archive(path, "zip", path)
        shutil.rmtree(path)
        print(f"Successfully saved model at {path}.zip")
        return f"{path}.zip"

    def load_model(self, filepath):
        """使用MindSpore API加载模型。"""
        try:
            with zipfile.ZipFile(filepath) as z:
                with z.open("model_params.json") as f:
                    loaded_params = json.load(f)
                    loaded_params["init_params"]["device_name"] = self.device_name
                ckpt_name = "network.ckpt"
                with z.open("network.ckpt") as f_ckpt:
                    # MindSpore load_checkpoint needs a file path
                    with open(ckpt_name, "wb") as f_tmp:
                        f_tmp.write(f_ckpt.read())
                saved_param_dict = ms.load_checkpoint(ckpt_name)
                Path(ckpt_name).unlink()
        except KeyError:
            raise KeyError("Your zip file is missing at least one component")

        # Set parameters before _set_network
        self.set_params(**loaded_params["init_params"])
        self.__post_init__()

        self._set_network()
        ms.load_param_into_net(self.model, saved_param_dict)
        self.model.set_train(False)
        self.load_class_attrs(loaded_params["class_attrs"])
        return

    def load_class_attrs(self, class_attrs):
        for attr_name, attr_value in class_attrs.items():
            setattr(self, attr_name, attr_value)

    def _train_epoch(self, train_loader):
        """训练一个epoch。"""
        self.model.set_train(True)

        def forward_fn(X, y):
            if self.augmentations is not None:
                X, y = self.augmentations(X, y)

            output, M_loss = self.model(X)
            loss = self.compute_loss(output, y)
            loss = loss - self.lambda_sparse * M_loss
            return loss, output

        grad_fn = ms.value_and_grad(forward_fn, None, self.model.trainable_params(), has_aux=True)

        for batch_idx, (X, y) in enumerate(train_loader):
            self._callback_container.on_batch_begin(batch_idx)
            (loss, _), grads = grad_fn(X, y)
            if self.clip_value > 0:
                grads = ops.clip_by_global_norm(grads, self.clip_value)
            self._optimizer(grads)

            batch_logs = {"batch_size": X.shape[0], "loss": loss.asnumpy().item()}
            self._callback_container.on_batch_end(batch_idx, batch_logs)

        epoch_logs = {"lr": self._optimizer.get_lr().asnumpy().item()}
        self.history.epoch_metrics.update(epoch_logs)

    def _predict_epoch(self, name, loader):
        """在一个epoch上进行预测并更新指标。"""
        self.model.set_train(False)
        list_y_true = []
        list_y_score = []

        for X, y in loader:
            scores = self._predict_batch(X)
            list_y_true.append(y.asnumpy())
            list_y_score.append(scores)

        y_true, scores = self.stack_batches(list_y_true, list_y_score)
        metrics_logs = self._metric_container_dict[name](y_true, scores)
        self.model.set_train(True)
        self.history.epoch_metrics.update(metrics_logs)

    def _predict_batch(self, X):
        """预测一个batch。"""
        # <<< 核心修复 >>>
        if self.for_export:
            scores = self.model(X)
        else:
            scores, _ = self.model(X)
        return scores.asnumpy()

    def _set_network(self):
        """设置网络和解释矩阵。"""
        ms.set_seed(self.seed)

        # group_matrix needs to be a Tensor for the model
        group_matrix = create_group_matrix(self.grouped_features, self.input_dim)

        self.model = tab_network.MindSporeTabNet(
            input_dim=self.input_dim, output_dim=self.output_dim,
            n_d=self.n_d, n_a=self.n_a, n_steps=self.n_steps,
            gamma=self.gamma, cat_idxs=self.cat_idxs, cat_dims=self.cat_dims,
            cat_emb_dim=self.cat_emb_dim, n_independent=self.n_independent,
            n_shared=self.n_shared, epsilon=self.epsilon,
            virtual_batch_size=self.virtual_batch_size, momentum=self.momentum,
            mask_type=self.mask_type,
            group_attention_matrix=group_matrix,
            for_export=self.for_export
        )

        self.reducing_matrix = create_explain_matrix(
            self.model.input_dim,
            self.model.cat_emb_dim,
            self.model.cat_idxs,
            self.model.post_embed_dim,
        )

    def _set_metrics(self, metrics, eval_names):
        """设置与指标相关的属性。"""
        metrics = metrics or [self._default_metric]
        metrics = check_metrics(metrics)
        self._metric_container_dict = {}
        for name in eval_names:
            self._metric_container_dict[name] = MetricContainer(metrics, prefix=f"{name}_")

        self._metrics, self._metrics_names = [], []
        for mc in self._metric_container_dict.values():
            self._metrics.extend(mc.metrics)
            self._metrics_names.extend(mc.names)

        self.early_stopping_metric = self._metrics_names[-1] if self._metrics_names else None

    def _set_callbacks(self, custom_callbacks):
        """设置回调函数。"""
        callbacks = []
        self.history = History(self, verbose=self.verbose)
        callbacks.append(self.history)
        if self.early_stopping_metric is not None and self.patience > 0:
            early_stopping = EarlyStopping(
                early_stopping_metric=self.early_stopping_metric,
                is_maximize=(self._metrics[-1]._maximize if self._metrics else None),
                patience=self.patience,
            )
            callbacks.append(early_stopping)
        else:
            warnings.warn("No early stopping will be performed, last training weights will be used.")

        if self.scheduler_fn is not None:
            scheduler = LRSchedulerCallback(
                scheduler_fn=self.scheduler_fn_torch,
                scheduler_params=self.scheduler_params,
                optimizer=self._optimizer,
                early_stopping_metric=self.early_stopping_metric,
            )
            callbacks.append(scheduler)

        if custom_callbacks: callbacks.extend(custom_callbacks)
        self._callback_container = CallbackContainer(callbacks)
        self._callback_container.set_trainer(self)

    def _set_optimizer(self):
        """设置优化器。"""
        self._optimizer = self.optimizer_fn(self.model.trainable_params(), **self.optimizer_params)

    def _construct_loaders(self, X_train, y_train, eval_set):
        """为训练和评估集生成Dataloader。"""
        y_train_mapped = self.prepare_target(y_train)
        for i, (X, y) in enumerate(eval_set):
            y_mapped = self.prepare_target(y)
            eval_set[i] = (X, y_mapped)

        # updated_weights is a property of the model
        weights = getattr(self, "updated_weights", 0)

        train_dataloader, valid_dataloaders = create_dataloaders(
            X_train, y_train_mapped, eval_set, weights,
            self.batch_size, self.num_workers, self.drop_last, self.pin_memory
        )
        return train_dataloader, valid_dataloaders

    def _compute_feature_importances(self, X):
        """计算全局特征重要性。"""
        M_explain, _ = self.explain(X, normalize=False)
        sum_explain = M_explain.sum(axis=0)
        feature_importances_ = sum_explain / np.sum(sum_explain)
        return feature_importances_

    def _update_network_params(self):
        """更新网络参数。"""
        if self.model is not None:
            self.model.virtual_batch_size = self.virtual_batch_size

    @abstractmethod
    def update_fit_params(self, X_train, y_train, eval_set, weights):
        raise NotImplementedError

    @abstractmethod
    def compute_loss(self, y_score, y_true):
        raise NotImplementedError

    @abstractmethod
    def prepare_target(self, y):
        raise NotImplementedError

    def stack_batches(self, list_y_true, list_y_score):
        y_true = np.vstack(list_y_true)
        y_score = np.vstack(list_y_score)
        return y_true, y_score

    @property
    def _default_loss(self):
        # This is now defined in the child class
        return self.__dict__.get('_default_loss')

    @property
    def _default_metric(self):
        # This is now defined in the child class
        return self.__dict__.get('_default_metric_name', self.__dict__.get('_default_metric'))

    @abstractmethod
    def predict_func(self, y_score):
        raise NotImplementedError


class MindSporeTabNetClassifier(MindSporeTabModel):
    def __post_init__(self):
        super().__post_init__()
        self.__dict__['_task'] = 'classification'
        self.__dict__['_default_loss'] = nn.CrossEntropyLoss()
        self.__dict__['_default_metric'] = 'accuracy'

    def weight_updater(self, weights):
        if isinstance(weights, int):
            return weights
        elif isinstance(weights, dict):
            return {self.target_mapper.get(key): value for key, value in weights.items()}
        else:
            return weights

    def prepare_target(self, y):
        return np.vectorize(self.target_mapper.get)(y)

    def compute_loss(self, y_pred, y_true):
        return self.loss_fn(y_pred, y_true.astype(ms.int32))

    def update_fit_params(self, X_train, y_train, eval_set, weights):
        output_dim, train_labels = infer_output_dim(y_train)
        for X, y in eval_set:
            check_output_dim(train_labels, y)
        self.output_dim = output_dim
        # Use __dict__ to set internal attribute
        self.__dict__['_default_metric_name'] = ('auc' if self.output_dim == 2 else 'accuracy')
        self.classes_ = train_labels
        self.target_mapper = {label: i for i, label in enumerate(self.classes_)}
        self.preds_mapper = {str(i): label for i, label in enumerate(self.classes_)}
        self.updated_weights = self.weight_updater(weights)

    def stack_batches(self, list_y_true, list_y_score):
        y_true = np.hstack(list_y_true)
        y_score = np.vstack(list_y_score)
        y_score = softmax(y_score, axis=1)
        return y_true, y_score

    def predict_func(self, outputs):
        outputs = np.argmax(outputs, axis=1)
        return np.vectorize(self.preds_mapper.get)(outputs.astype(str))

    def predict_proba(self, X):
        self.model.set_train(False)
        dataloader, _ = create_dataloaders(X, None, [], 0, self.batch_size, self.num_workers, False, self.pin_memory)
        results = []
        for data in dataloader:
            features = data[0]
            # <<< 核心修复 >>>
            if self.for_export:
                output = self.model(features)
            else:
                output, _ = self.model(features)
            predictions = nn.Softmax(axis=1)(output).asnumpy()
            results.append(predictions)
        res = np.vstack(results)
        return res


class MindSporeTabNetRegressor(MindSporeTabModel):
    def __post_init__(self):
        super().__post_init__()
        self.__dict__['_task'] = 'regression'
        self.__dict__['_default_loss'] = nn.MSELoss()
        self.__dict__['_default_metric'] = 'mse'

    def prepare_target(self, y):
        return y

    def compute_loss(self, y_pred, y_true):
        return self.loss_fn(y_pred, y_true)

    def update_fit_params(self, X_train, y_train, eval_set, weights):
        if len(y_train.shape) != 2:
            raise ValueError("Targets should be 2D: (n_samples, n_regression)")
        self.output_dim = y_train.shape[1]
        self.preds_mapper = None
        self.updated_weights = weights
        if self.updated_weights is not None:
            filter_weights(self.updated_weights)

    def predict_func(self, outputs):
        return outputs

    def stack_batches(self, list_y_true, list_y_score):
        y_true = np.vstack(list_y_true)
        y_score = np.vstack(list_y_score)
        return y_true, y_score