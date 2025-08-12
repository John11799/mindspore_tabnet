# mindspore_utils.py

import mindspore as ms
import mindspore.dataset as ds
import mindspore.ops as ops
import numpy as np
import scipy
import warnings
import json
from sklearn.utils import check_array
import pandas as pd
import warnings
import pandas as pd
from sklearn.utils import check_array


# --- 1. 添加 ComplexEncoder 类 ---
class ComplexEncoder(json.JSONEncoder):
    """
    用于JSON序列化Numpy对象的编码器。与框架无关，直接复用。
    """

    def default(self, obj):
        if isinstance(obj, (np.generic, np.ndarray)):
            return obj.tolist()
        # 让基类的默认方法来引发TypeError
        return json.JSONEncoder.default(self, obj)


# --- 2. 添加 check_warm_start 函数 ---
def check_warm_start(warm_start, from_unsupervised):
    """
    当两个参数可能产生歧义时给出警告。与框架无关，直接复用。
    """
    if warm_start and from_unsupervised is not None:
        warn_msg = ("warm_start=True 且 from_unsupervised != None: "
                    "warm_start 将被忽略，训练将从无监督权重开始")
        warnings.warn(warn_msg)
    return


# --- 3. 添加 check_embedding_parameters 函数 ---
def check_embedding_parameters(cat_dims, cat_idxs, cat_emb_dim):
    """
    检查与嵌入相关的参数，并以统一的方式重新排列它们。
    与框架无关，直接复用。
    """
    if (not cat_dims) != (not cat_idxs):
        if not cat_dims:
            msg = "如果 cat_idxs 不为空，则必须定义 cat_dims，且长度相同。"
        else:
            msg = "如果 cat_dims 不为空，则必须定义 cat_idxs，且长度相同。"
        raise ValueError(msg)
    elif len(cat_dims) != len(cat_idxs):
        msg = "列表 cat_dims 和 cat_idxs 必须具有相同的长度。"
        raise ValueError(msg)

    if isinstance(cat_emb_dim, int):
        cat_emb_dims = [cat_emb_dim] * len(cat_idxs)
    else:
        cat_emb_dims = cat_emb_dim

    # 检查是否为所有类别特征都提供了嵌入维度
    if len(cat_emb_dims) != len(cat_dims):
        msg = (f"cat_emb_dim 和 cat_dims 必须是长度相同的列表, "
               f"但得到了 {len(cat_emb_dims)} 和 {len(cat_dims)}")
        raise ValueError(msg)

    # 重新排列以获得可复现的种子，即使cat_idxs顺序不同
    if len(cat_idxs) > 0:
        sorted_idxs = np.argsort(cat_idxs)
        cat_dims = [cat_dims[i] for i in sorted_idxs]
        cat_emb_dims = [cat_emb_dims[i] for i in sorted_idxs]
        # cat_idxs也需要排序
        cat_idxs = sorted(cat_idxs)

    return cat_dims, cat_idxs, cat_emb_dims


def check_input(X):
    """
    如果X是Pandas DataFrame，则引发明确的错误，
    并根据scikit-learn的规则检查数组。

    参数
    ----------
    X : array-like
        输入数据。
    """
    if isinstance(X, (pd.DataFrame, pd.Series)):
        err_message = "不支持Pandas DataFrame：调用fit时请使用 X.values"
        raise TypeError(err_message)

    # force_all_finite=False 允许NaN值，TabNet内部会处理
    # accept_sparse=True 允许稀疏矩阵
    check_array(X, accept_sparse=True, force_all_finite=False)

def define_device(device_name):
    """
    (MindSpore 版本)
    根据名称定义和设置要使用的设备。
    'auto' 会优先选择昇腾(Ascend) > GPU > CPU。

    参数
    ----------
    device_name : str
        设备名称，可以是 "auto", "Ascend", "GPU", 或 "CPU"。

    返回
    -------
    str
        最终确定的设备目标名称 ("Ascend", "GPU", 或 "CPU")。
    """
    device_name = device_name.capitalize()
    if device_name == "Auto":
        try:
            ms.set_context(device_target="Ascend")
            ms.device_context.ascend.op_precision.precision_mode("must_keep_origin_dtype")  # 修复推理精度异常BUG
            print("设备自动选择: Ascend (NPU)")
            return "Ascend"
        except (ValueError, RuntimeError):
            try:
                ms.set_context(device_target="GPU")
                print("设备自动选择: GPU")
                return "GPU"
            except (ValueError, RuntimeError):
                print("设备自动选择: CPU")
                return "CPU"
    elif device_name in ["Ascend", "GPU", "CPU"]:
        try:
            ms.set_context(device_target=device_name)
            ms.device_context.ascend.op_precision.precision_mode("must_keep_origin_dtype")  # 修复推理精度异常BUG
            return device_name
        except (ValueError, RuntimeError) as e:
            warnings.warn(f"警告: 无法将设备设置为 {device_name}，将回退到CPU。错误: {e}")
            ms.set_context(device_target="CPU")
            return "CPU"
    else:
        warnings.warn(f"警告: 不支持的设备名称 '{device_name}'，将使用CPU。")
        return "CPU"

def create_sampler(weights, y):
    """
    (MindSpore 版本)
    根据给定的权重创建采样器。

    参数
    ----------
    weights : 0, 1, dict, or iterable
    y : np.array
        训练目标 (在无监督学习中可以为None)。
    """
    if isinstance(weights, int):
        if weights == 0:
            return True, None  # need_shuffle=True, sampler=None
        elif weights == 1:
            if y is None:
                raise ValueError("权重为1（平衡采样）时，必须提供y_train。")

            unique_classes, class_counts = np.unique(y, return_counts=True)
            # 计算每个类别的权重：1 / (类别数 * 类别频率)
            num_classes = len(unique_classes)
            class_weights = 1.0 / (num_classes * class_counts)

            # 创建一个从类别到权重的映射
            weight_map = {cls: w for cls, w in zip(unique_classes, class_weights)}

            # 为训练集中的每个样本分配权重
            samples_weight = np.array([weight_map[t] for t in y])

            sampler = ds.WeightedRandomSampler(weights=samples_weight.tolist(), num_samples=len(samples_weight))
            return False, sampler  # need_shuffle=False
        else:
            raise ValueError("权重应为0、1、字典或可迭代对象。")
    elif isinstance(weights, dict):
        samples_weight = np.array([weights[t] for t in y])
        sampler = ds.WeightedRandomSampler(weights=samples_weight.tolist(), num_samples=len(samples_weight))
        return False, sampler
    else:  # iterable
        if len(weights) != len(y):
            raise ValueError("自定义权重列表的长度必须与训练样本数相匹配。")
        samples_weight = np.array(weights)
        sampler = ds.WeightedRandomSampler(weights=samples_weight.tolist(), num_samples=len(samples_weight))
        return False, sampler


def create_dataloaders(
        X_train, y_train, eval_set, weights, batch_size, num_workers, drop_last, pin_memory
):
    """
    (MindSpore 版本)
    为监督学习创建数据加载器。
    """
    if num_workers < 1:
        num_workers = 1


    need_shuffle, sampler = create_sampler(weights, y_train)

    if y_train is not None:
        train_data = (X_train.astype(np.float32), y_train)
        column_names = ["features", "labels"]
    else:  # 推理时 y_train 为 None
        train_data = X_train.astype(np.float32)
        column_names = ["features"]

    train_dataset = ds.NumpySlicesDataset(
        data=train_data,
        column_names=column_names,
        sampler=sampler,
        shuffle=need_shuffle if sampler is None else None
    )

    train_dataloader = train_dataset.batch(
        batch_size,
        drop_remainder=drop_last,
        num_parallel_workers=num_workers,
    )

    valid_dataloaders = []
    for X, y in eval_set:
        eval_dataset = ds.NumpySlicesDataset(
            data=(X.astype(np.float32), y),
            column_names=["features", "labels"],
            shuffle=False
        )
        valid_dataloader = eval_dataset.batch(
            batch_size,
            drop_remainder=False,
            num_parallel_workers=num_workers,
        )
        valid_dataloaders.append(valid_dataloader)

    return train_dataloader, valid_dataloaders


def create_pretraining_dataloaders(
        X_train, eval_set, weights, batch_size, num_workers, drop_last, pin_memory
):
    """
    (MindSpore 版本)
    为无监督预训练创建数据加载器。
    """

    if num_workers < 1:
        num_workers = 1

    need_shuffle, sampler = create_sampler(weights, y=None)

    train_dataset = ds.NumpySlicesDataset(
        data=X_train.astype(np.float32),
        column_names=["features"],
        sampler=sampler,
        shuffle=need_shuffle if sampler is None else None
    )

    train_dataloader = train_dataset.batch(
        batch_size,
        drop_remainder=drop_last,
        num_parallel_workers=num_workers,
    )

    valid_dataloaders = []
    for X_eval in eval_set:
        eval_dataset = ds.NumpySlicesDataset(
            data=X_eval.astype(np.float32),
            column_names=["features"],
            shuffle=False
        )
        valid_dataloader = eval_dataset.batch(
            batch_size,
            drop_remainder=False,
            num_parallel_workers=num_workers,
        )
        valid_dataloaders.append(valid_dataloader)

    return train_dataloader, valid_dataloaders


# 以下是与框架无关或已翻译的工具函数
def create_explain_matrix(input_dim, cat_emb_dims, cat_idxs, post_embed_dim):
    """
    这是一个计算技巧，用于快速将重要性从相同的嵌入加总到初始索引。
    此函数与框架无关，直接复用。
    """
    all_emb_impact = [emb_dim - 1 for emb_dim in cat_emb_dims]
    acc_emb = 0
    nb_emb = 0
    indices_trick = []
    for i in range(input_dim):
        if i not in cat_idxs:
            indices_trick.append([i + acc_emb])
        else:
            indices_trick.append(
                range(i + acc_emb, i + acc_emb + all_emb_impact[nb_emb] + 1)
            )
            acc_emb += all_emb_impact[nb_emb]
            nb_emb += 1

    reducing_matrix = np.zeros((post_embed_dim, input_dim))
    for i, cols in enumerate(indices_trick):
        reducing_matrix[cols, i] = 1

    return scipy.sparse.csc_matrix(reducing_matrix)


def create_group_matrix(list_groups, input_dim):
    """
    (MindSpore 版本)
    根据给定的 list_groups 创建组矩阵。
    """
    check_list_groups(list_groups, input_dim)

    if not list_groups:
        return ops.eye(input_dim, input_dim, ms.float32)
    else:
        n_groups = input_dim - int(np.sum([len(gp) - 1 for gp in list_groups]))
        group_matrix = ops.zeros((n_groups, input_dim), ms.float32)

        remaining_features = list(range(input_dim))
        current_group_idx = 0
        for group in list_groups:
            group_size = len(group)
            for elem_idx in group:
                group_matrix[current_group_idx, elem_idx] = 1 / group_size
                remaining_features.remove(elem_idx)
            current_group_idx += 1

        for remaining_feat_idx in remaining_features:
            group_matrix[current_group_idx, remaining_feat_idx] = 1
            current_group_idx += 1
        return group_matrix


def check_list_groups(list_groups, input_dim):
    """检查组列表是否符合规范。与框架无关，直接复用。"""
    assert isinstance(list_groups, list), "list_groups 必须是列表的列表。"
    if not list_groups:
        return

    for group_pos, group in enumerate(list_groups):
        msg = f"组必须以列表的列表形式给出，但在位置 {group_pos} 处找到 {group}。"
        assert isinstance(group, list), msg
        assert len(group) > 0, "禁止空组，请移除空列表 []。"

    flat_list = [item for sublist in list_groups for item in sublist]
    unique_elements = np.unique(flat_list)
    msg = "一个特征只能出现在一个组中，请检查您的 grouped_features。"
    assert len(unique_elements) == len(flat_list), msg

    if unique_elements.size > 0:
        highest_feat = np.max(unique_elements)
        assert highest_feat < input_dim, f"特征数量为 {input_dim}，但一个组包含了 {highest_feat}。"


def filter_weights(weights):
    """确保权重格式正确。与框架无关，直接复用。"""
    err_msg = "请为回归、多任务或预训练提供列表或np.array格式的权重: "
    if isinstance(weights, int) and weights == 1:
        raise ValueError(err_msg + "给定了整数 1。")
    if isinstance(weights, dict):
        raise ValueError(err_msg + "给定了字典。")


def validate_eval_set(eval_set, eval_name, X_train, y_train):
    """
    (MindSpore 版本)
    检查评估集的形状是否与 (X_train, y_train) 兼容。
    """
    eval_name = eval_name or [f"val_{i}" for i in range(len(eval_set))]
    assert len(eval_set) == len(eval_name), "eval_set 和 eval_name 长度必须相同"

    if len(eval_set) > 0:
        assert all(len(elem) == 2 for elem in eval_set), "eval_set 中的每个元组都需要有两个元素"

    for name, (X, y) in zip(eval_name, eval_set):
        check_input(X)
        msg = (f"X_{name} {X.shape} 和 X_train {X_train.shape} 维度不匹配")
        assert len(X.shape) == len(X_train.shape), msg

        msg = (f"y_{name} {y.shape} 和 y_train {y_train.shape} 维度不匹配")
        assert len(y.shape) == len(y_train.shape), msg

        msg = (f"X_{name} ({X.shape[1]}) 和 X_train ({X_train.shape[1]}) 的列数不同")
        assert X.shape[1] == X_train.shape[1], msg

        if len(y_train.shape) == 2:
            msg = (f"y_{name} ({y.shape[1]}) 和 y_train ({y_train.shape[1]}) 的列数不同")
            assert y.shape[1] == y_train.shape[1], msg

        msg = (f"X_{name} ({X.shape[0]}) 和 y_{name} ({y.shape[0]}) 的行数需要相同")
        assert X.shape[0] == y.shape[0], msg

    # 【关键修复】确保函数最后返回了正确的值
    return eval_name, eval_set
