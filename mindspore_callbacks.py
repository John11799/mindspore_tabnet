# mindspore_callbacks.py

import time
import datetime
import copy
import numpy as np
from dataclasses import dataclass, field
from typing import List, Any
import warnings
import mindspore as ms
from mindspore.train.callback import Callback as MsCallback
import torch  # 仅用于在LRSchedulerCallback中识别PyTorch调度器类型


class Callback:
    """
    用于构建新回调的抽象基类。
    """

    def __init__(self):
        pass

    def set_params(self, params):
        self.params = params

    def set_trainer(self, model):
        self.trainer = model

    def on_epoch_begin(self, epoch, logs=None):
        pass

    def on_epoch_end(self, epoch, logs=None):
        pass

    def on_batch_begin(self, batch, logs=None):
        pass

    def on_batch_end(self, batch, logs=None):
        pass

    def on_train_begin(self, logs=None):
        pass

    def on_train_end(self, logs=None):
        pass


@dataclass
class CallbackContainer:
    """
    容纳回调列表的容器。
    """
    callbacks: List[Callback] = field(default_factory=list)

    def append(self, callback):
        self.callbacks.append(callback)

    def set_params(self, params):
        for callback in self.callbacks:
            callback.set_params(params)

    def set_trainer(self, trainer):
        self.trainer = trainer
        for callback in self.callbacks:
            callback.set_trainer(trainer)

    def on_epoch_begin(self, epoch, logs=None):
        logs = logs or {}
        for callback in self.callbacks:
            callback.on_epoch_begin(epoch, logs)

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        for callback in self.callbacks:
            callback.on_epoch_end(epoch, logs)

    def on_batch_begin(self, batch, logs=None):
        logs = logs or {}
        for callback in self.callbacks:
            callback.on_batch_begin(batch, logs)

    def on_batch_end(self, batch, logs=None):
        logs = logs or {}
        for callback in self.callbacks:
            callback.on_batch_end(batch, logs)

    def on_train_begin(self, logs=None):
        logs = logs or {}
        logs["start_time"] = time.time()
        for callback in self.callbacks:
            callback.on_train_begin(logs)

    def on_train_end(self, logs=None):
        logs = logs or {}
        for callback in self.callbacks:
            callback.on_train_end(logs)


@dataclass
class EarlyStopping(Callback):
    """
    EarlyStopping回调，如果early_stopping_metric在一定数量的epoch内没有改善，
    则退出训练循环。
    """
    early_stopping_metric: str
    is_maximize: bool
    tol: float = 0.0
    patience: int = 5

    def __post_init__(self):
        self.best_epoch = 0
        self.stopped_epoch = 0
        self.wait = 0
        self.best_weights = None
        self.best_loss = np.inf
        if self.is_maximize:
            self.best_loss = -self.best_loss
        super().__init__()

    def on_epoch_end(self, epoch, logs=None):
        current_loss = logs.get(self.early_stopping_metric)
        if current_loss is None:
            return

        loss_change = current_loss - self.best_loss
        max_improved = self.is_maximize and loss_change > self.tol
        min_improved = (not self.is_maximize) and (-loss_change > self.tol)

        if max_improved or min_improved:
            self.best_loss = current_loss
            self.best_epoch = epoch
            self.wait = 1

            # === 最终核心修复：使用 parameters_dict() 来捕获所有参数 ===
            # model.parameters_dict() 会返回一个包含所有参数（包括BN层的moving_mean/variance）的字典。
            # 我们直接克隆这个字典来创建快照，确保万无一失。
            self.best_weights = self.trainer.model.parameters_dict()

            # 为了安全起见，我们对字典中的每个Tensor进行克隆，创建一个深拷贝
            for key in self.best_weights:
                self.best_weights[key] = self.best_weights[key].data.clone()
            # === 修复结束 ===

            # === 探针 1: 检查保存的权重 ===
            sample_best_weight = self.best_weights.get('tabnet.final_mapping.weight')
            if sample_best_weight is not None:
                print(f"\n[探针 1] Epoch {epoch}: 已保存最佳权重。抽样值: {sample_best_weight.asnumpy()[0][0]}\n")
            # ==============================

        else:
            if self.wait >= self.patience:
                self.stopped_epoch = epoch
                self.trainer._stop_training = True
            self.wait += 1

    def on_train_end(self, logs=None):
        self.trainer.best_epoch = self.best_epoch
        self.trainer.best_cost = self.best_loss

        if self.best_weights is not None:

            # === 诊断代码：检查 Checkpoint 内容 (现在它会包含所有参数) ===
            print("\n" + "=" * 40)
            print(">>> 开始检查即将加载的Checkpoint内容 <<<")
            saved_param_dict = self.best_weights

            print(f"共加载了 {len(saved_param_dict)} 个参数。")
            has_moving_mean = any("moving_mean" in key for key in saved_param_dict.keys())

            if has_moving_mean:
                print(">>> 检查结果: 成功！ Checkpoint中包含了 'moving_mean'。")
            else:
                # 理论上，修复后这里永远不会被执行
                print(">>> 检查结果: 失败！ Checkpoint中【没有】包含 'moving_mean'！")

            print("\n--- Checkpoint中的所有参数名称 (前15个) ---")
            for i, key in enumerate(sorted(saved_param_dict.keys())):
                if i < 15: print(key)
            if len(saved_param_dict) > 15: print("...")
            print("=" * 40 + "\n")
            # === 诊断结束 ===

            ms.load_param_into_net(self.trainer.model, self.best_weights)

        if self.stopped_epoch > 0:
            msg = f"\n训练提前停止于第 {self.stopped_epoch} 个epoch"
            msg += (
                    f"，最佳epoch为 {self.best_epoch}，"
                    + f"最佳 {self.early_stopping_metric} = {round(self.best_loss, 5)}"
            )
            print(msg)
        else:
            msg = (
                    f"因达到最大epoch数 {self.trainer.max_epochs} 而停止训练"
                    + f"，最佳epoch为 {self.best_epoch}，"
                    + f"最佳 {self.early_stopping_metric} = {round(self.best_loss, 5)}"
            )
            print(msg)
        wrn_msg = "已自动使用最佳epoch的权重！"
        warnings.warn(wrn_msg)


@dataclass
class History(Callback):
    """
    将事件记录到History对象中的回调。
    此回调会自动应用于每个模型。

    参数
    ---------
    trainer : Any
        要训练的模型类。
    verbose : int
        每隔verbose次迭代打印一次结果。
    """
    trainer: Any
    verbose: int = 1

    def __post_init__(self):
        super().__init__()
        self.samples_seen = 0.0
        self.total_time = 0.0

    def on_train_begin(self, logs=None):
        self.history = {"loss": []}
        self.history.update({"lr": []})
        # 确保 trainer._metrics_names 属性存在
        metrics_names = getattr(self.trainer, '_metrics_names', [])
        # 展平可能存在的列表嵌套
        flat_metrics_names = [item for sublist in metrics_names for item in sublist]
        self.history.update({name: [] for name in flat_metrics_names})
        self.start_time = logs["start_time"]
        self.epoch_loss = 0.0

    def on_epoch_begin(self, epoch, logs=None):
        self.epoch_metrics = {}
        self.samples_seen = 0.0

    def on_epoch_end(self, epoch, logs=None):
        # 从 trainer 的 history 中获取本轮的指标
        current_epoch_metrics = self.trainer.history.epoch_metrics
        for metric_name, metric_value in current_epoch_metrics.items():
            self.history.setdefault(metric_name, []).append(metric_value)
            self.epoch_metrics[metric_name] = metric_value

        # 将学习率也记录下来
        current_lr = self.trainer._optimizer.get_lr().asnumpy().item()
        self.history.setdefault("lr", []).append(current_lr)
        self.epoch_metrics["lr"] = current_lr

        if self.verbose == 0 or epoch % self.verbose != 0:
            return

        msg = f"epoch {epoch:<3}"
        for metric_name, metric_value in self.epoch_metrics.items():
            msg += f" | {metric_name:<15}: {np.round(metric_value, 5):<8}"

        self.total_time = int(time.time() - self.start_time)
        msg += f" |  耗时: {str(datetime.timedelta(seconds=self.total_time)) + 's':<6}"
        print(msg)

    def on_batch_end(self, batch, logs=None):
        # 损失的累加在MindSpore的训练循环中已经处理，这里无需再次计算
        pass

    def __getitem__(self, name):
        return self.history[name]

    def __repr__(self):
        return str(self.history)

    def __str__(self):
        return str(self.history)


@dataclass
class LRSchedulerCallback(Callback):
    """
    对MindSpore学习率调度器的包装。
    当前版本主要实现了 ReduceLROnPlateau 的逻辑。

    参数
    ---------
    scheduler_fn : torch.optim.lr_scheduler
        原始的Torch调度器类，用于识别类型。
    scheduler_params : dict
        包含调度器所有参数的字典。
    optimizer : mindspore.nn.Optimizer
        MindSpore优化器实例。
    early_stopping_metric : str
        用于驱动调度器（如ReduceLROnPlateau）的指标名称。
    """
    scheduler_fn: Any
    optimizer: Any
    scheduler_params: dict
    early_stopping_metric: str

    def __post_init__(self):
        super().__init__()
        # 检查是否是类似 ReduceLROnPlateau 的调度器
        if "ReduceLROnPlateau" in str(self.scheduler_fn):
            self.is_plateau_scheduler = True
            self.mode = self.scheduler_params.get("mode", "min")
            self.patience = self.scheduler_params.get("patience", 10)
            self.factor = self.scheduler_params.get("factor", 0.1)
            self.min_lr = self.scheduler_params.get("min_lr", 0)
            self.tol = self.scheduler_params.get("threshold", 1e-4)  # pytorch中叫threshold

            self.wait = 0
            self.best_metric = np.inf if self.mode == "min" else -np.inf
            print("已启用MindSpore实现的ReduceLROnPlateau逻辑。")
        else:
            self.is_plateau_scheduler = False
            warnings.warn(f"警告：MindSpore版LRSchedulerCallback目前主要支持ReduceLROnPlateau。"
                          f"{str(self.scheduler_fn)} 可能不会按预期工作。")

    def on_epoch_end(self, epoch, logs=None):
        if not self.is_plateau_scheduler:
            return

        current_metric = logs.get(self.early_stopping_metric)
        if current_metric is None:
            return

        current_lr = self.optimizer.get_lr().asnumpy().item()

        # 检查指标是否改善
        metric_changed = current_metric - self.best_metric
        improved = (self.mode == "max" and metric_changed > self.tol) or \
                   (self.mode == "min" and -metric_changed > self.tol)

        if improved:
            self.best_metric = current_metric
            self.wait = 0
        else:
            self.wait += 1

        if self.wait >= self.patience:
            self.wait = 0
            new_lr = max(current_lr * self.factor, self.min_lr)
            if new_lr != current_lr:
                # MindSpore: 手动更新优化器的学习率
                ms.ops.assign(self.optimizer.learning_rate, ms.Tensor(new_lr, ms.float32))
                print(f"\nEpoch {epoch}: 指标未改善，学习率降低至 {new_lr:.6f}")