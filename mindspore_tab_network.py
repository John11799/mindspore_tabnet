# mindspore_tabnet/mindspore_tab_network.py

import mindspore as ms
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore.common.initializer import XavierUniform
import numpy as np
from .mindspore_sparsemax import Sparsemax


# Helper functions for weight initialization
def initialize_non_glu(module, input_dim, output_dim):
    """
    MindSpore: 使用XavierUniform初始化。
    """
    module.weight.set_data(ms.common.initializer.initializer(
        XavierUniform(),
        module.weight.shape,
        module.weight.dtype
    ))
    if module.has_bias:
        module.bias.set_data(ms.common.initializer.initializer(
            'zeros', module.bias.shape, module.bias.dtype
        ))
    return


def initialize_glu(module, input_dim, output_dim):
    """
    MindSpore: 使用XavierUniform初始化。
    """
    module.weight.set_data(ms.common.initializer.initializer(
        XavierUniform(),
        module.weight.shape,
        module.weight.dtype
    ))
    if module.has_bias:
        module.bias.set_data(ms.common.initializer.initializer(
            'zeros', module.bias.shape, module.bias.dtype
        ))
    return


class GhostBatchNorm(nn.Cell):
    """
    【诊断性修改】:
    为了最终隔离问题，我们暂时将GBN简化为一个标准的BatchNorm1d。
    这移除了有风险的循环逻辑，以便我们验证网络其余部分的正确性。
    这本身不是一个修复，而是一个诊断步骤。
    """
    def __init__(self, input_dim, virtual_batch_size=128, momentum=0.01):
        super(GhostBatchNorm, self).__init__()
        self.input_dim = input_dim
        self.bn = nn.BatchNorm1d(self.input_dim, momentum=momentum)

    def construct(self, x):
        # 无论何种模式，都直接调用标准BN
        return self.bn(x)

class GLU_Layer(nn.Cell):
    """Gated Linear Unit层。"""

    def __init__(
            self, input_dim, output_dim, fc=None, virtual_batch_size=128, momentum=0.02
    ):
        super(GLU_Layer, self).__init__()
        self.output_dim = output_dim
        if fc:
            self.fc = fc
        else:
            self.fc = nn.Dense(input_dim, 2 * output_dim, has_bias=False)
        initialize_glu(self.fc, input_dim, 2 * output_dim)

        self.bn = GhostBatchNorm(
            2 * output_dim, virtual_batch_size=virtual_batch_size, momentum=momentum
        )
        self.sigmoid = nn.Sigmoid()

    def construct(self, x):
        x = self.fc(x)
        x = self.bn(x)
        out = ops.mul(x[:, :self.output_dim], self.sigmoid(x[:, self.output_dim:]))
        return out


class GLU_Block(nn.Cell):
    """GLU块，可能包含共享层和独立层。"""

    def __init__(
            self,
            input_dim,
            output_dim,
            n_glu=2,
            first=False,
            shared_layers=None,
            virtual_batch_size=128,
            momentum=0.02,
    ):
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
    """注意力变换器，用于生成注意力掩码。"""

    def __init__(
            self,
            input_dim,
            group_dim,
            virtual_batch_size=128,
            momentum=0.02,
            mask_type="sparsemax",
    ):
        super(AttentiveTransformer, self).__init__()
        self.fc = nn.Dense(input_dim, group_dim, has_bias=False)
        initialize_non_glu(self.fc, input_dim, group_dim)
        self.bn = GhostBatchNorm(
            group_dim, virtual_batch_size=virtual_batch_size, momentum=momentum
        )

        if mask_type == "sparsemax":
            self.selector = Sparsemax(axis=-1)
        elif mask_type == "softmax":
            self.selector = nn.Softmax(axis=-1)
        else:
            raise NotImplementedError("请为masktype选择 'sparsemax' 或 'softmax'。")

    def construct(self, priors, processed_feat):
        x = self.fc(processed_feat)
        x = self.bn(x)
        x = ops.mul(x, priors)
        x = self.selector(x)
        return x


class FeatTransformer(nn.Cell):
    def __init__(
            self,
            input_dim,
            output_dim,
            shared_layers,
            n_glu_independent,
            virtual_batch_size=128,
            momentum=0.02,
    ):
        super(FeatTransformer, self).__init__()

        # 这个字典只包含通用的参数
        common_params = {
            "virtual_batch_size": virtual_batch_size,
            "momentum": momentum,
        }

        if shared_layers is None:
            self.shared = nn.Identity()
            is_first = True
        else:
            # 【关键修复】创建共享块时，n_glu 由 len(shared_layers) 决定
            # 并且只传递 common_params，而不是包含 n_glu_independent 的 params
            self.shared = GLU_Block(
                input_dim,
                output_dim,
                first=True,
                shared_layers=shared_layers,
                n_glu=len(shared_layers),  # <--- n_glu 只在这里被传递一次
                **common_params,
            )
            is_first = False

        if n_glu_independent == 0:
            self.specifics = nn.Identity()
        else:
            # 【关键修复】创建独立块时，n_glu 由 n_glu_independent 决定
            spec_input_dim = input_dim if is_first else output_dim
            self.specifics = GLU_Block(
                spec_input_dim,
                output_dim,
                first=is_first,
                n_glu=n_glu_independent,  # <--- 显式传递 n_glu
                **common_params
            )

    def construct(self, x):
        x = self.shared(x)
        x = self.specifics(x)
        return x


class EmbeddingGenerator(nn.Cell):
    """标准的特征嵌入生成器。"""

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


class RandomObfuscator(nn.Cell):
    """创建并应用混淆掩码，用于自监督预训练。"""

    def __init__(self, pretraining_ratio, group_matrix):
        super(RandomObfuscator, self).__init__()
        self.pretraining_ratio = pretraining_ratio
        self.group_matrix = ms.Tensor((group_matrix > 0), dtype=ms.float32)
        self.num_groups = group_matrix.shape[0]
        self.bernoulli = ops.Bernoulli()

    def construct(self, x):
        bs = x.shape[0]
        obfuscated_groups = self.bernoulli(ops.full((bs, self.num_groups), self.pretraining_ratio))
        obfuscated_vars = ops.matmul(obfuscated_groups, self.group_matrix)
        masked_input = ops.mul(1 - obfuscated_vars, x)
        return masked_input, obfuscated_groups, obfuscated_vars


class TabNetEncoder(nn.Cell):
    """TabNet编码器，是模型的核心。"""

    def __init__(self, input_dim, output_dim, n_d, n_a, n_steps, gamma, n_independent,
                 n_shared, epsilon, virtual_batch_size, momentum, mask_type, group_attention_matrix, for_export=False,):
        super(TabNetEncoder, self).__init__()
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
        self.for_export = for_export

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

        self.initial_splitter = FeatTransformer(
            self.input_dim, n_d + n_a, shared_feat_transform,
            n_glu_independent=self.n_independent,
            virtual_batch_size=virtual_batch_size, momentum=momentum,
        )

        self.feat_transformers = nn.CellList()
        self.att_transformers = nn.CellList()

        for _ in range(n_steps):
            self.feat_transformers.append(FeatTransformer(
                self.input_dim, n_d + n_a, shared_feat_transform,
                n_glu_independent=self.n_independent,
                virtual_batch_size=virtual_batch_size, momentum=momentum,
            ))
            self.att_transformers.append(AttentiveTransformer(
                n_a, self.attention_dim,
                virtual_batch_size=virtual_batch_size, momentum=momentum, mask_type=self.mask_type,
            ))

    # 找到 def construct(self, x, prior=None):
    # 将其整个方法体替换为以下代码：
    def construct(self, x, prior=None):
        x = self.initial_bn(x)
        bs = x.shape[0]
        if prior is None:
            prior = ops.ones((bs, self.attention_dim), x.dtype)

        M_loss = 0.
        att = self.initial_splitter(x)[:, self.n_d:]
        steps_output = []
        for step in range(self.n_steps):
            M = self.att_transformers[step](prior, att)
            # 只有在训练模式下才计算 M_loss
            if not self.for_export:
                M_loss += ops.mean(ops.mul(M, ops.log(M + self.epsilon)).sum(axis=1))
            prior = ops.mul(self.gamma - M, prior)
            M_feature_level = ops.matmul(M, self.group_attention_matrix)
            masked_x = ops.mul(M_feature_level, x)
            out = self.feat_transformers[step](masked_x)
            d = out[:, :self.n_d]
            steps_output.append(d)
            att = out[:, self.n_d:]

        # 【核心修正】: 无论如何都返回两个值
        M_loss /= self.n_steps
        return steps_output, M_loss

    def forward_masks(self, x):
        x = self.initial_bn(x)
        bs = x.shape[0]
        prior = ops.ones((bs, self.attention_dim), x.dtype)
        M_explain = ops.zeros_like(x)
        att = self.initial_splitter(x)[:, self.n_d:]
        masks = {}

        for step in range(self.n_steps):
            M = self.att_transformers[step](prior, att)
            M_feature_level = ops.matmul(M, self.group_attention_matrix)
            masks[step] = M_feature_level
            prior = ops.mul(self.gamma - M, prior)
            masked_x = ops.mul(M_feature_level, x)
            out = self.feat_transformers[step](masked_x)
            d = nn.ReLU()(out[:, :self.n_d])
            step_importance = ops.sum(d, dim=1)
            M_explain += ops.mul(M_feature_level, ops.expand_dims(step_importance, -1))
            att = out[:, self.n_d:]

        return M_explain, masks


class TabNetDecoder(nn.Cell):
    """TabNet解码器，用于预训练时的特征重构。"""

    def __init__(self, input_dim, n_d=8, n_steps=3, n_independent=1,
                 n_shared=1, virtual_batch_size=128, momentum=0.02):
        super(TabNetDecoder, self).__init__()
        self.input_dim = input_dim
        self.n_d = n_d

        shared_feat_transform = nn.CellList() if n_shared > 0 else None
        if n_shared > 0:
            for i in range(n_shared):
                shared_feat_transform.append(nn.Dense(n_d, 2 * n_d, has_bias=False))

        self.feat_transformers = nn.CellList()
        for _ in range(n_steps):
            self.feat_transformers.append(FeatTransformer(
                n_d, n_d, shared_feat_transform,
                n_glu_independent=n_independent,
                virtual_batch_size=virtual_batch_size, momentum=momentum,
            ))

        self.reconstruction_layer = nn.Dense(n_d, self.input_dim, has_bias=False)
        initialize_non_glu(self.reconstruction_layer, n_d, self.input_dim)

    def construct(self, steps_output):
        res = 0.
        for i, step_output in enumerate(steps_output):
            x = self.feat_transformers[i](step_output)
            res = ops.add(res, x)
        res = self.reconstruction_layer(res)
        return res


class MindSporeTabNetNoEmbeddings(nn.Cell):
    """不包含嵌入层的TabNet主干网络。"""

    def __init__(self, input_dim, output_dim, n_d, n_a, n_steps, gamma,
                 n_independent, n_shared, epsilon, virtual_batch_size, momentum,
                 mask_type, group_attention_matrix, for_export=False,):
        super(MindSporeTabNetNoEmbeddings, self).__init__()
        self.is_multi_task = isinstance(output_dim, list)
        self.relu = nn.ReLU()

        self.encoder = TabNetEncoder(
            input_dim=input_dim, output_dim=output_dim, n_d=n_d, n_a=n_a, n_steps=n_steps,
            gamma=gamma, n_independent=n_independent, n_shared=n_shared, epsilon=epsilon,
            virtual_batch_size=virtual_batch_size, momentum=momentum, mask_type=mask_type,
            group_attention_matrix=group_attention_matrix,
            for_export=for_export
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
        # 【核心修正】: 在if/else之前，为 M_loss 提供一个默认值
        M_loss = 0.0

        encoder_output = self.encoder(x)

        # Encoder现在总是返回两个值，我们用两个变量接收
        steps_output, M_loss = encoder_output

        # self.M_loss = M_loss # <--- 删除或注释掉所有 self.M_loss 的赋值

        res = ops.stack(steps_output, axis=0).sum(axis=0)
        res = self.relu(res)

        if self.is_multi_task:
            out = [task_mapping(res) for task_mapping in self.multi_task_mappings]
        else:
            out = self.final_mapping(res)

        # 将 M_loss 作为第二个返回值传递出去
        return out, M_loss

    def forward_masks(self, x):
        return self.encoder.forward_masks(x)


class MindSporeTabNet(nn.Cell):
    """
    完整的、用于监督学习的MindSpore TabNet模型。
    """

    def __init__(self, input_dim, output_dim, n_d=8, n_a=8, n_steps=3,
                 gamma=1.3, cat_idxs=[], cat_dims=[], cat_emb_dim=1,
                 n_independent=2, n_shared=2, epsilon=1e-15, virtual_batch_size=128,
                 momentum=0.02, mask_type="sparsemax", group_attention_matrix=None,for_export=False,):
        super(MindSporeTabNet, self).__init__()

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

        self.tabnet = MindSporeTabNetNoEmbeddings(
            input_dim=self.post_embed_dim,
            output_dim=output_dim,
            n_d=n_d, n_a=n_a, n_steps=n_steps,
            gamma=gamma, n_independent=n_independent, n_shared=n_shared,
            epsilon=epsilon, virtual_batch_size=virtual_batch_size,
            momentum=momentum, mask_type=mask_type,
            group_attention_matrix=self.embedder.embedding_group_matrix,
            for_export=for_export  # <<< 传递开关
        )

    def construct(self, x):
        x = self.embedder(x)
        out, M_loss = self.tabnet(x)

        # 【最终修正】: 根据模式返回不同的输出
        if self.training:
            # 训练时，返回元组给 TabNetLoss
            return out, M_loss
        else:
            # 评估或推理时，只返回 logits 给 Model.eval 或导出
            return out

    def forward_masks(self, x):
        x = self.embedder(x)
        return self.tabnet.forward_masks(x)


class MindSporeTabNetPretraining(nn.Cell):
    """
    完整的、用于自监督预训练的MindSpore TabNet模型。
    """

    def __init__(self, input_dim, pretraining_ratio=0.2, n_d=8, n_a=8, n_steps=3,
                 gamma=1.3, cat_idxs=[], cat_dims=[], cat_emb_dim=1,
                 n_independent=2, n_shared=2, epsilon=1e-15, virtual_batch_size=128,
                 momentum=0.02, mask_type="sparsemax", n_shared_decoder=1,
                 n_indep_decoder=1, group_attention_matrix=None):
        super(MindSporeTabNetPretraining, self).__init__()

        self.cat_idxs = cat_idxs or []
        self.cat_dims = cat_dims or []
        if isinstance(cat_emb_dim, int):
            self.cat_emb_dim = [cat_emb_dim] * len(self.cat_idxs)
        else:
            self.cat_emb_dim = cat_emb_dim

        self.embedder = EmbeddingGenerator(input_dim, self.cat_dims, self.cat_idxs, self.cat_emb_dim,
                                           group_attention_matrix)
        self.post_embed_dim = self.embedder.post_embed_dim

        self.masker = RandomObfuscator(pretraining_ratio, self.embedder.embedding_group_matrix)

        self.encoder = TabNetEncoder(
            input_dim=self.post_embed_dim, output_dim=self.post_embed_dim,
            n_d=n_d, n_a=n_a, n_steps=n_steps, gamma=gamma,
            n_independent=n_independent, n_shared=n_shared, epsilon=epsilon,
            virtual_batch_size=virtual_batch_size, momentum=momentum, mask_type=mask_type,
            group_attention_matrix=self.embedder.embedding_group_matrix,
        )

        self.decoder = TabNetDecoder(
            self.post_embed_dim, n_d=n_d, n_steps=n_steps,
            n_independent=n_indep_decoder, n_shared=n_shared_decoder,
            virtual_batch_size=virtual_batch_size, momentum=momentum,
        )

    def construct(self, x):
        embedded_x = self.embedder(x)
        if self.training:
            masked_x, obfuscated_groups, obfuscated_vars = self.masker(embedded_x)
            prior = 1 - obfuscated_groups
            steps_out, _ = self.encoder(masked_x, prior=prior)
            res = self.decoder(steps_out)
            return res, embedded_x, obfuscated_vars
        else:
            steps_out, _ = self.encoder(embedded_x)
            res = self.decoder(steps_out)
            return res, embedded_x, ops.ones_like(embedded_x)

    def forward_masks(self, x):
        embedded_x = self.embedder(x)
        return self.encoder.forward_masks(embedded_x)