# export_model_def.py
# 这是一个只为导出而生的、被极致精简的模型定义文件。

import mindspore as ms
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore.common.initializer import XavierUniform
import numpy as np

# 注意：这里需要您项目中的 sparsemax 和 GhostBatchNorm
# 如果它们在其他文件中，请确保这里的 import 路径正确
# 为了方便，我将您源码中的 GhostBatchNorm 等也复制了过来
from mindspore_tabnet.mindspore_sparsemax import Sparsemax


# Helper functions for weight initialization (与原文件一致)
def initialize_non_glu(module, input_dim, output_dim):
    module.weight.set_data(ms.common.initializer.initializer(XavierUniform(), module.weight.shape, module.weight.dtype))
    if module.has_bias:
        module.bias.set_data(ms.common.initializer.initializer('zeros', module.bias.shape, module.bias.dtype))


def initialize_glu(module, input_dim, output_dim):
    module.weight.set_data(ms.common.initializer.initializer(XavierUniform(), module.weight.shape, module.weight.dtype))
    if module.has_bias:
        module.bias.set_data(ms.common.initializer.initializer('zeros', module.bias.shape, module.bias.dtype))


# --- 从原文件中复制过来的基础模块，保持结构一致 ---
class GhostBatchNorm(nn.Cell):
    def __init__(self, input_dim, virtual_batch_size=128, momentum=0.01):
        super(GhostBatchNorm, self).__init__()
        self.input_dim = input_dim
        self.bn = nn.BatchNorm1d(self.input_dim, momentum=momentum)

    def construct(self, x):
        return self.bn(x)


class GLU_Layer(nn.Cell):
    def __init__(self, input_dim, output_dim, fc=None, virtual_batch_size=128, momentum=0.02):
        super(GLU_Layer, self).__init__()
        self.output_dim = output_dim
        if fc:
            self.fc = fc
        else:
            self.fc = nn.Dense(input_dim, 2 * output_dim, has_bias=False)
        initialize_glu(self.fc, input_dim, 2 * output_dim)
        self.bn = GhostBatchNorm(2 * output_dim, virtual_batch_size=virtual_batch_size, momentum=momentum)
        self.sigmoid = nn.Sigmoid()

    def construct(self, x):
        x = self.fc(x)
        x = self.bn(x)
        out = ops.mul(x[:, :self.output_dim], self.sigmoid(x[:, self.output_dim:]))
        return out


class GLU_Block(nn.Cell):
    def __init__(self, input_dim, output_dim, n_glu=2, first=False, shared_layers=None, virtual_batch_size=128,
                 momentum=0.02):
        super(GLU_Block, self).__init__()
        self.first = first
        self.shared_layers = shared_layers
        self.n_glu = n_glu
        self.glu_layers = nn.CellList()
        params = {"virtual_batch_size": virtual_batch_size, "momentum": momentum}
        fc = shared_layers[0] if shared_layers else None
        self.glu_layers.append(GLU_Layer(input_dim, output_dim, fc=fc, **params))
        for glu_id in range(1, self.n_glu):
            fc = shared_layers[glu_id] if shared_layers else None
            self.glu_layers.append(GLU_Layer(output_dim, output_dim, fc=fc, **params))

    def construct(self, x):
        scale = ops.sqrt(ms.Tensor(0.5, ms.float32))
        if self.first:
            x = self.glu_layers[0](x)
            layers_left = range(1, self.n_glu)
        else:
            layers_left = range(self.n_glu)
        for glu_id in layers_left:
            x = ops.add(x, self.glu_layers[glu_id](x))
            x = x * scale
        return x


class AttentiveTransformer(nn.Cell):
    def __init__(self, input_dim, group_dim, virtual_batch_size=128, momentum=0.02, mask_type="sparsemax"):
        super(AttentiveTransformer, self).__init__()
        self.fc = nn.Dense(input_dim, group_dim, has_bias=False)
        initialize_non_glu(self.fc, input_dim, group_dim)
        self.bn = GhostBatchNorm(group_dim, virtual_batch_size=virtual_batch_size, momentum=momentum)
        if mask_type == "sparsemax":
            self.selector = Sparsemax(axis=-1)
        else:
            self.selector = nn.Softmax(axis=-1)

    def construct(self, priors, processed_feat):
        x = self.fc(processed_feat)
        x = self.bn(x)
        x = ops.mul(x, priors)
        x = self.selector(x)
        return x


class FeatTransformer(nn.Cell):
    def __init__(self, input_dim, output_dim, shared_layers, n_glu_independent, virtual_batch_size=128, momentum=0.02):
        super(FeatTransformer, self).__init__()
        common_params = {"virtual_batch_size": virtual_batch_size, "momentum": momentum}
        if shared_layers is None:
            self.shared = nn.Identity()
            is_first = True
        else:
            self.shared = GLU_Block(input_dim, output_dim, first=True, shared_layers=shared_layers,
                                    n_glu=len(shared_layers), **common_params)
            is_first = False
        if n_glu_independent == 0:
            self.specifics = nn.Identity()
        else:
            spec_input_dim = input_dim if is_first else output_dim
            self.specifics = GLU_Block(spec_input_dim, output_dim, first=is_first, n_glu=n_glu_independent,
                                       **common_params)

    def construct(self, x):
        x = self.shared(x)
        x = self.specifics(x)
        return x


class EmbeddingGenerator(nn.Cell):
    # 这个类与原文件完全一致，直接复制
    def __init__(self, input_dim, cat_dims, cat_idxs, cat_emb_dims, group_matrix):
        super(EmbeddingGenerator, self).__init__()
        if not cat_dims or not cat_idxs:
            self.skip_embedding = True
            self.post_embed_dim = input_dim
            self.embedding_group_matrix = ms.Tensor(group_matrix, ms.float32) if group_matrix is not None else None
            return
        self.skip_embedding = False
        self.post_embed_dim = int(input_dim - len(cat_idxs) + sum(cat_emb_dims))
        self.embeddings = nn.CellList()
        for cat_dim, emb_dim in zip(cat_dims, cat_emb_dims):
            self.embeddings.append(nn.Embedding(cat_dim, emb_dim))
        self.continuous_idx = np.ones(input_dim, dtype=bool)
        self.continuous_idx[cat_idxs] = 0
        if group_matrix is not None:
            n_groups = group_matrix.shape[0]
            self.embedding_group_matrix = np.zeros((n_groups, self.post_embed_dim))
            post_emb_idx = 0
            cat_feat_counter = 0
            for init_feat_idx in range(input_dim):
                if self.continuous_idx[init_feat_idx]:
                    self.embedding_group_matrix[:, post_emb_idx] = group_matrix[:, init_feat_idx]
                    post_emb_idx += 1
                else:
                    n_embeddings = cat_emb_dims[cat_feat_counter]
                    self.embedding_group_matrix[:, post_emb_idx:post_emb_idx + n_embeddings] = group_matrix[:,
                                                                                               init_feat_idx,
                                                                                               np.newaxis] / n_embeddings
                    post_emb_idx += n_embeddings
                    cat_feat_counter += 1
            self.embedding_group_matrix = ms.Tensor(self.embedding_group_matrix, ms.float32)
        else:
            self.embedding_group_matrix = None

    def construct(self, x):
        if self.skip_embedding:
            return x
        cols = []
        cat_feat_counter = 0
        for feat_init_idx in range(x.shape[1]):
            if self.continuous_idx[feat_init_idx]:
                cols.append(x[:, feat_init_idx:feat_init_idx + 1].astype(ms.float32))
            else:
                embedded_col = self.embeddings[cat_feat_counter](x[:, feat_init_idx].astype(ms.int32))
                cols.append(embedded_col)
                cat_feat_counter += 1
        return ops.concat(cols, axis=1)


# --- 以下是为导出而生的、被“阉割”的核心模块 ---

class TabNetEncoderForExport(nn.Cell):
    """TabNetEncoder的纯推理版本，完全不计算M_loss"""

    def __init__(self, input_dim, output_dim, n_d, n_a, n_steps, gamma, n_independent,
                 n_shared, epsilon, virtual_batch_size, momentum, mask_type, group_attention_matrix):
        super(TabNetEncoderForExport, self).__init__()
        # __init__ 方法与原版完全一样，保证参数名和层结构一致
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.is_multi_task = isinstance(output_dim, list)
        self.n_d = n_d
        self.n_a = n_a
        self.n_steps = n_steps
        self.gamma = gamma
        self.epsilon = epsilon
        self.n_independent = n_independent
        self.n_shared = n_shared
        self.mask_type = mask_type
        self.initial_bn = nn.BatchNorm1d(self.input_dim, momentum=0.01)
        self.matmul = ops.MatMul()

        if group_attention_matrix is None:
            self.group_attention_matrix = ops.eye(self.input_dim, self.input_dim, ms.float32)
            self.attention_dim = self.input_dim
        else:
            self.group_attention_matrix = ms.Tensor(group_attention_matrix, ms.float32)
            self.attention_dim = self.group_attention_matrix.shape[0]

        shared_feat_transform = nn.CellList() if self.n_shared > 0 else None
        if self.n_shared > 0:
            shared_feat_transform.append(nn.Dense(self.input_dim, 2 * (n_d + n_a), has_bias=False))
            for i in range(1, self.n_shared):
                shared_feat_transform.append(nn.Dense(n_d + n_a, 2 * (n_d + n_a), has_bias=False))

        self.initial_splitter = FeatTransformer(self.input_dim, n_d + n_a, shared_feat_transform,
                                                n_glu_independent=self.n_independent,
                                                virtual_batch_size=virtual_batch_size, momentum=momentum)
        self.feat_transformers = nn.CellList()
        self.att_transformers = nn.CellList()
        for _ in range(n_steps):
            self.feat_transformers.append(
                FeatTransformer(self.input_dim, n_d + n_a, shared_feat_transform, n_glu_independent=self.n_independent,
                                virtual_batch_size=virtual_batch_size, momentum=momentum))
            self.att_transformers.append(
                AttentiveTransformer(n_a, self.attention_dim, virtual_batch_size=virtual_batch_size, momentum=momentum,
                                     mask_type=self.mask_type))

    def construct(self, x, prior=None):
        x = self.initial_bn(x)
        bs = x.shape[0]
        if prior is None:
            prior = ops.ones((bs, self.attention_dim), x.dtype)

        att = self.initial_splitter(x)[:, self.n_d:]

        # 【核心修改】直接初始化一个累加器，而不是一个列表
        aggregated_output = 0

        for step in range(self.n_steps):
            M = self.att_transformers[step](prior, att)
            prior = ops.mul(self.gamma - M, prior)
            M_feature_level = self.matmul(M, self.group_attention_matrix)
            masked_x = ops.mul(M_feature_level, x)
            out = self.feat_transformers[step](masked_x)
            d = out[:, :self.n_d]

            # 【核心修改】直接累加结果，而不是 append 到列表
            aggregated_output = aggregated_output + d

            att = out[:, self.n_d:]

        # 【核心修改】直接返回求和后的单个 Tensor
        return aggregated_output


class MindSporeTabNetNoEmbeddingsForExport(nn.Cell):
    """MindSporeTabNetNoEmbeddings的纯推理版本"""

    def __init__(self, input_dim, output_dim, n_d, n_a, n_steps, gamma,
                 n_independent, n_shared, epsilon, virtual_batch_size, momentum,
                 mask_type, group_attention_matrix):
        super(MindSporeTabNetNoEmbeddingsForExport, self).__init__()
        # __init__ 方法与原版完全一样
        self.is_multi_task = isinstance(output_dim, list)
        self.relu = nn.ReLU()
        self.encoder = TabNetEncoderForExport(  # 注意：这里调用的是导出版的Encoder
            input_dim=input_dim, output_dim=output_dim, n_d=n_d, n_a=n_a, n_steps=n_steps,
            gamma=gamma, n_independent=n_independent, n_shared=n_shared, epsilon=epsilon,
            virtual_batch_size=virtual_batch_size, momentum=momentum, mask_type=mask_type,
            group_attention_matrix=group_attention_matrix
        )
        if self.is_multi_task:
            self.multi_task_mappings = nn.CellList()
            for task_dim in output_dim:
                task_mapping = nn.Dense(n_d, task_dim, has_bias=False)
                initialize_non_glu(task_mapping, n_d, task_dim)
                self.multi_task_mappings.append(task_mapping)
        else:
            self.final_mapping = nn.Dense(n_d, output_dim, has_bias=False)
            initialize_non_glu(self.final_mapping, n_d, output_dim)

    def construct(self, x):
        # 【核心修改】encoder 现在直接返回求和后的结果，不再是列表
        res = self.encoder(x)

        # 【核心修改】不再需要 stack 和 sum 操作
        res = self.relu(res)

        if self.is_multi_task:
            out = tuple(task_mapping(res) for task_mapping in self.multi_task_mappings)
        else:
            out = self.final_mapping(res)
        return out


class MindSporeTabNetForExport(nn.Cell):
    """MindSporeTabNet的纯推理版本，这是最终我们要用的模型类"""

    def __init__(self, input_dim, output_dim, n_d=8, n_a=8, n_steps=3,
                 gamma=1.3, cat_idxs=[], cat_dims=[], cat_emb_dim=1,
                 n_independent=2, n_shared=2, epsilon=1e-15, virtual_batch_size=128,
                 momentum=0.02, mask_type="sparsemax", group_attention_matrix=None):
        super(MindSporeTabNetForExport, self).__init__()
        # __init__ 方法与原版完全一样
        self.cat_idxs = cat_idxs or []
        self.cat_dims = cat_dims or []
        if isinstance(cat_emb_dim, int):
            self.cat_emb_dim = [cat_emb_dim] * len(self.cat_idxs)
        else:
            self.cat_emb_dim = cat_emb_dim
        self.input_dim = input_dim
        self.embedder = EmbeddingGenerator(input_dim, self.cat_dims, self.cat_idxs, self.cat_emb_dim,
                                           group_attention_matrix)
        self.post_embed_dim = self.embedder.post_embed_dim
        self.tabnet = MindSporeTabNetNoEmbeddingsForExport(  # 注意：这里调用的是导出版的NoEmbeddings
            input_dim=self.post_embed_dim, output_dim=output_dim, n_d=n_d, n_a=n_a, n_steps=n_steps,
            gamma=gamma, n_independent=n_independent, n_shared=n_shared,
            epsilon=epsilon, virtual_batch_size=virtual_batch_size,
            momentum=momentum, mask_type=mask_type,
            group_attention_matrix=self.embedder.embedding_group_matrix,
        )

    def construct(self, x):
        # <<< 核心修改：construct方法被极致精简 >>>
        x = self.embedder(x)
        out = self.tabnet(x)
        return out