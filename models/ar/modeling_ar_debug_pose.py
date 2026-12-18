# Copyright (2024) Bytedance Ltd. and/or its affiliates

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""AR model."""
import torch
import torch.nn as nn
from timm.models import create_model
import models.ar  # noqa: F401
import transformers
import sys
sys.path.append('third_party/flamingo-pytorch')
from flamingo_pytorch import PerceiverResampler
import einops
from .vit_wrapper import FiLMedPrismaticVisionBackbone
from transformers import AutoModel, AutoTokenizer
from transformers import GPT2Model
from models.ar.vision_transformer import Block
from models.ar.transformer_utils import get_2d_sincos_pos_embed
from torch import Tensor

from models.HandFormer.models.hf_pose_szf import HF_Pose

import torch
import torch.nn as nn

import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

class TemporalEnsembler:
    def __init__(self, temporal_ensemble_coeff: float, chunk_size: int) -> None:
        """Temporal ensembling as described in Algorithm 2 of https://huggingface.co/papers/2304.13705.

        The weights are calculated as wᵢ = exp(-temporal_ensemble_coeff * i) where w₀ is the oldest action.
        They are then normalized to sum to 1 by dividing by Σwᵢ. Here's some intuition around how the
        coefficient works:
            - Setting it to 0 uniformly weighs all actions.
            - Setting it positive gives more weight to older actions.
            - Setting it negative gives more weight to newer actions.
        NOTE: The default value for `temporal_ensemble_coeff` used by the original ACT work is 0.01. This
        results in older actions being weighed more highly than newer actions (the experiments documented in
        https://github.com/huggingface/lerobot/pull/319 hint at why highly weighing new actions might be
        detrimental: doing so aggressively may diminish the benefits of action chunking).

        Here we use an online method for computing the average rather than caching a history of actions in
        order to compute the average offline. For a simple 1D sequence it looks something like:

        ```
        import torch

        seq = torch.linspace(8, 8.5, 100)
        print(seq)

        m = 0.01
        exp_weights = torch.exp(-m * torch.arange(len(seq)))
        print(exp_weights)

        # Calculate offline
        avg = (exp_weights * seq).sum() / exp_weights.sum()
        print("offline", avg)

        # Calculate online
        for i, item in enumerate(seq):
            if i == 0:
                avg = item
                continue
            avg *= exp_weights[:i].sum()
            avg += item * exp_weights[i]
            avg /= exp_weights[: i + 1].sum()
        print("online", avg)
        ```
        """
        self.chunk_size = chunk_size
        self.ensemble_weights = torch.exp(-temporal_ensemble_coeff * torch.arange(chunk_size))
        self.ensemble_weights_cumsum = torch.cumsum(self.ensemble_weights, dim=0)
        self.reset()

    def reset(self):
        """Resets the online computation variables."""
        self.ensembled_actions = None
        # (chunk_size,) count of how many actions are in the ensemble for each time step in the sequence.
        self.ensembled_actions_count = None

    def update(self, actions: Tensor) -> Tensor:
        """
        Takes a (batch, chunk_size, action_dim) sequence of actions, update the temporal ensemble for all
        time steps, and pop/return the next batch of actions in the sequence.
        """
        self.ensemble_weights = self.ensemble_weights.to(device=actions.device)
        self.ensemble_weights_cumsum = self.ensemble_weights_cumsum.to(device=actions.device)
        if self.ensembled_actions is None:
            # Initializes `self._ensembled_action` to the sequence of actions predicted during the first
            # time step of the episode.
            self.ensembled_actions = actions.clone()
            # Note: The last dimension is unsqueeze to make sure we can broadcast properly for tensor
            # operations later.
            self.ensembled_actions_count = torch.ones(
                (self.chunk_size, 1), dtype=torch.long, device=self.ensembled_actions.device
            )
        else:
            # self.ensembled_actions will have shape (batch_size, chunk_size - 1, action_dim). Compute
            # the online update for those entries.
            self.ensembled_actions *= self.ensemble_weights_cumsum[self.ensembled_actions_count - 1]
            self.ensembled_actions += actions[:, :-1] * self.ensemble_weights[self.ensembled_actions_count]
            self.ensembled_actions /= self.ensemble_weights_cumsum[self.ensembled_actions_count]
            self.ensembled_actions_count = torch.clamp(self.ensembled_actions_count + 1, max=self.chunk_size)
            # The last action, which has no prior online average, needs to get concatenated onto the end.
            self.ensembled_actions = torch.cat([self.ensembled_actions, actions[:, -1:]], dim=1)
            self.ensembled_actions_count = torch.cat(
                [self.ensembled_actions_count, torch.ones_like(self.ensembled_actions_count[-1:])]
            )
        # "Consume" the first action.
        action, self.ensembled_actions, self.ensembled_actions_count = (
            self.ensembled_actions[:, 0],
            self.ensembled_actions[:, 1:],
            self.ensembled_actions_count[1:],
        )
        return action


def reshape_exo_to_seq_chunk(exo_tensor, seq_len, chunk_size):
    """
    将exo张量从 [b, seq+chunk, ...] 重塑为 [b, seq, chunk, ...]
    核心逻辑：第i个seq位置包含 exo[:, i+1:i+1+chunk, ...]（跳过第i帧，取未来chunk帧）
    
    Args:
        exo_tensor: 原始exo张量，形状为 [b, T, ...]，其中 T = seq_len + chunk_size
        seq_len: 目标seq维度长度
        chunk_size: 目标chunk维度长度
    
    Returns:
        exo_reshaped: 重塑后的张量，形状为 [b, seq_len, chunk_size, ...]
    """
    # 1. 严格校验输入长度（避免维度不匹配）
    T = exo_tensor.shape[1]
    assert T == seq_len + chunk_size, \
        f"exo总长度{T}必须等于seq_len({seq_len}) + chunk_size({chunk_size})"
    
    # 2. 构建滑窗索引（核心：每个seq位置i对应 i+1 ~ i+chunk 帧）
    # 生成基础索引矩阵 [seq_len, chunk_size]
    # 行i的起始索引是i+1，步长1，共chunk个元素
    indices = (torch.arange(seq_len).unsqueeze(1) + 1) + torch.arange(chunk_size).unsqueeze(0)
    
    # 修正：正确的最后一个索引校验逻辑
    # 最后一个索引应该 = (seq_len-1) + chunk_size = seq_len + chunk_size - 1
    expected_last_idx = seq_len + chunk_size - 1
    assert indices[-1, -1] == expected_last_idx, \
        f"索引越界！最后一个索引应为{expected_last_idx}（exo最大有效索引），实际是{indices[-1, -1]}"
    
    # 额外校验：所有索引都不能超过exo的最大有效索引
    assert torch.all(indices < T), \
        f"索引超出exo有效范围！exo最大索引是{T-1}，但生成的索引包含{indices[indices >= T]}"
    
    # 3. 按索引取值并重塑形状
    exo_reshaped = exo_tensor[:, indices, ...]
    
    return exo_reshaped


class AdaLN(nn.Module):
    """
    自适应层归一化 (Adaptive LayerNorm)
    不使用原本 LayerNorm 的 learnable parameters，而是由 Condition 生成 gamma 和 beta
    """
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.eps = eps
        # 这里的 norm 不需要参数，因为参数由外部生成
        self.norm = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=eps)

    def forward(self, x, gamma, beta):
        # x: [Batch, Seq, Chunk, C]
        # gamma, beta: [Batch, Seq, 1, C] (需要广播)
        return self.norm(x) * (1 + gamma) + beta


## local
class ExoSoftAlignPoseRefiner(nn.Module):
    def __init__(self, hidden_size, num_heads=4, dropout=0.0):
        super().__init__()
        
        # 1. 预处理 Norm
        # 在 Attention 对齐之前，Pose 使用标准 Norm，不进行任何调制
        # 此时 Pose 分布是原始的，不受未对齐 Exo 的干扰
        self.norm_pose_pre = nn.LayerNorm(hidden_size)
        
        # 2. Cross Attention (核心组件：软对齐)
        # 这里的 Query 是 Pose，Key/Value 是 Local Exo
        # 作用：自动在时间窗口内搜索对应的特征，解决不同步问题
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_size, 
            num_heads=num_heads, 
            dropout=dropout, 
            batch_first=True
        )
        
        # 3. Attention 门控 (Gate)
        # 作用：控制对齐后的 Exo 特征注入到 Pose 主干的比例
        # 结构：Linear -> Sigmoid (输出范围 0~1)
        self.attn_gate = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.Sigmoid()
        )

        # self.attn_gate = nn.Sequential(
        #     nn.Linear(hidden_size, 1),
        #     nn.Sigmoid()
        # )

        # 4. 调制器 (Modulator)
        # 输入：对齐后的 Exo 特征 (Aligned Exo)
        # 输出：3 个参数 (gamma, beta, alpha) 用于控制 FFN 部分
        # 注意：这里不需要像 Global 那样输出 6 个参数，因为 Attention 部分不由 Exo 调制
        self.aligned_modulator = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 3 * hidden_size, bias=True)
        )

        # 5. FFN 部分的 AdaLN
        # 使用 Modulator 生成的参数进行归一化
        self.norm_ffn = AdaLN(hidden_size)
        
        # 6. Feed Forward Network
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 4, hidden_size),
            nn.Dropout(dropout),
            nn.GELU()
        )
        
        # *** 执行初始化 ***
        self._init_weights()

    def forward(self, pose_embed, exo_local_embed):
        """
        Args:
            pose_embed:      [Batch, Seq, Chunk, Hidden]
            exo_local_embed: [Batch, Seq, Chunk, Hidden] (可能存在时间偏移)
        """
        b, s, chunk, c = pose_embed.shape
        
        # -----------------------------------------------------------
        # Step 1: 准备数据 (Flatten Batch & Seq)
        # -----------------------------------------------------------
        # 我们关注 Chunk 内部的时间对齐，所以把 B 和 S 合并
        pose_flat = pose_embed.view(b * s, chunk, c)      # [BS, Chunk, C]
        pose_flat_res = pose_flat

        exo_flat = exo_local_embed.view(b * s, chunk, c)  # [BS, Chunk, C]
        
        # -----------------------------------------------------------
        # Step 2: Cross Attention (Align & Inject)
        # -----------------------------------------------------------
        # 2.1 标准 Norm
        pose_normed = self.norm_pose_pre(pose_flat)
        
        # 2.2 Attention 对齐
        # Query=Pose, Key/Val=Exo
        # 即使 Exo[t] 与 Pose[t] 不对齐，Attention 也能通过权重抓取到正确的 Exo 特征
        aligned_exo, _ = self.cross_attn(query=pose_normed, key=exo_flat, value=exo_flat)
        
        # 2.3 门控注入
        # gate 在初始化时接近 0，防止初始噪声破坏 Pose
        gate = self.attn_gate(aligned_exo)
        pose_flat = pose_flat + gate * aligned_exo
        
        # -----------------------------------------------------------
        # Step 3: FFN Block (Modulate & Compute)
        # -----------------------------------------------------------
        # 3.1 生成参数
        # 既然 aligned_exo 已经是对齐好的有用信息，我们用它来生成调制参数
        params = self.aligned_modulator(aligned_exo)
        gamma, beta, alpha = params.chunk(3, dim=-1) # 每个形状都是 [BS, Chunk, C]
        
        # 3.2 AdaLN (Dense Modulation)
        # 这里的 gamma/beta 是逐时间步 (Dense) 作用的
        normed_pose_ffn = self.norm_ffn(pose_flat, gamma, beta)
        
        # 3.3 FFN 计算
        ffn_out = self.ffn(normed_pose_ffn)
        
        # 3.4 门控残差
        # alpha 初始化为 0，确保 FFN 初始无影响
        pose_flat = pose_flat_res + alpha * ffn_out #+ pose_flat
        
        # -----------------------------------------------------------
        # Step 4: 还原形状
        # -----------------------------------------------------------
        return pose_flat.view(b, s, chunk, c)

    def _init_weights(self):
        """
        混合初始化策略：Zero Init + Xavier Uniform + Sigmoid Bias Trick
        """
        
        # ---------------------------------------------------------
        # 1. 零初始化 Modulator (控制 FFN 影响)
        # ---------------------------------------------------------
        # 效果: gamma=0, beta=0, alpha=0
        # 此时 AdaLN 退化为 LayerNorm，FFN 分支输出权重为 0
        nn.init.constant_(self.aligned_modulator[1].weight, 0)
        nn.init.constant_(self.aligned_modulator[1].bias, 0)

        # ---------------------------------------------------------
        # 2. 零初始化 + 负偏置 Gate (控制 Attention 影响)
        # ---------------------------------------------------------
        # Linear 输出 -> 0
        nn.init.constant_(self.attn_gate[0].weight, 0)
        # Bias -> -6.0
        # Sigmoid(-6.0) ≈ 0.0024
        # 这样确保初始时刻 Attention 的注入量微乎其微，避免 Training Collapse
        nn.init.constant_(self.attn_gate[0].bias, -6.0) 

        # ---------------------------------------------------------
        # 3. Xavier 初始化 Cross Attention
        # ---------------------------------------------------------
        for p in self.cross_attn.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
            elif p.dim() == 1:
                nn.init.constant_(p, 0)

        # ---------------------------------------------------------
        # 4. Xavier 初始化 FFN
        # ---------------------------------------------------------
        for m in self.ffn.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)


# global
class ExoGuidedPoseRefiner(nn.Module):
    def __init__(self, hidden_size, num_heads=4, dropout=0.0):
        super().__init__()

        # 1. 调制器 (Modulator): 将 Exo 特征映射为 6 个控制参数
        # 输出包含:
        # Attn: gamma1, beta1, alpha1
        # FFN:  gamma2, beta2, alpha2
        self.ada_modulator = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )

        # 2. 核心组件
        self.norm_pose = AdaLN(hidden_size)  # Attn 前的 Norm
        self.norm_ffn = AdaLN(hidden_size)  # FFN 前的 Norm

        # Cross Attention: 让 Pose 去查询 Exo 的具体信息
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        # FFN (Pointwise Feed Forward)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 4, hidden_size),
            nn.Dropout(dropout),
            nn.GELU()
        )

        # *** 初始化权重 ***
        self._init_weights()

    def forward(self, pose_embed, exo_embed):
        """
        Args:
            pose_embed: [Batch, Seq, Chunk, Hidden] -> 主要特征
            exo_embed:  [Batch, Seq, 1, Hidden]      -> 全局指导特征
        """
        b, s, chunk, c = pose_embed.shape

        # -----------------------------------------------------------
        # Step 1: 生成调制参数 (Modulation Parameters)
        # -----------------------------------------------------------
        # exo_embed: [B, S, 1, C] -> shift_params: [B, S, 1, 6*C]
        shift_params = self.ada_modulator(exo_embed)

        # 将参数切分为 6 份，每份 [B, S, 1, C]
        (gamma1, beta1, alpha1, gamma2, beta2, alpha2) = shift_params.chunk(6, dim=-1)

        # -----------------------------------------------------------
        # Step 2: 处理形状以便并行计算
        # -----------------------------------------------------------
        # Pose Flatten: [B*S, Chunk, C]
        pose_flat = pose_embed.view(b * s, chunk, c)
        pose_flat_res = pose_flat

        # Exo Flatten: [B*S, 1, C]
        exo_flat = exo_embed.view(b * s, 1, c)

        # 参数 Reshape 函数: [B, S, 1, C] -> [B*S, 1, C]
        # 这里的 1 会自动广播到 Chunk 维度
        def reshape_param(param):
            return param.view(b * s, 1, c)

        # -----------------------------------------------------------
        # Step 3: Attention Block (With AdaLN + Zero Gate)
        # -----------------------------------------------------------
        # 3.1 AdaLN: 使用 Exo 参数调节 Pose
        normed_pose = self.norm_pose(pose_flat, reshape_param(gamma1), reshape_param(beta1))

        # 3.2 Cross Attention
        # Query = Modulated Pose, Key/Value = Exo
        attn_out, _ = self.cross_attn(query=normed_pose, key=exo_flat, value=exo_flat)

        # 3.3 Gated Residual: alpha1 控制注入量
        pose_flat = pose_flat + reshape_param(alpha1) * attn_out

        # -----------------------------------------------------------
        # Step 4: FFN Block (With AdaLN + Zero Gate)
        # -----------------------------------------------------------
        # 4.1 AdaLN
        normed_pose_ffn = self.norm_ffn(pose_flat, reshape_param(gamma2), reshape_param(beta2))

        # 4.2 FFN Calculation
        ffn_out = self.ffn(normed_pose_ffn)

        # 4.3 Gated Residual
        pose_flat = pose_flat_res + reshape_param(alpha2) * ffn_out #+ pose_flat

        # -----------------------------------------------------------
        # Step 5: 还原形状
        # -----------------------------------------------------------
        return pose_flat.view(b, s, chunk, c)

    def _init_weights(self):
        """
        初始化策略：
        1. Modulator (Zero Init): 确保初始状态为 Identity Mapping，不干扰 Pose。
        2. Attention/FFN (Xavier Uniform): 确保深度网络中的梯度流动稳定性。
        """
        # ---------------------------------------------------------
        # 1. 零初始化 Modulator (最关键)
        # ---------------------------------------------------------
        # 初始化 Modulator 最后一层 Linear 为 0
        # 结果: gamma=0, beta=0, alpha=0
        # 效果: 初始时 AdaLN 退化为 LayerNorm，Gate 关闭，模块直通
        nn.init.constant_(self.ada_modulator[1].weight, 0)
        nn.init.constant_(self.ada_modulator[1].bias, 0)

        # ---------------------------------------------------------
        # 2. Xavier 初始化 Cross Attention
        # ---------------------------------------------------------
        # 对 MultiheadAttention 的参数进行 Xavier 初始化
        for p in self.cross_attn.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
            elif p.dim() == 1:
                # 偏置项初始化为 0
                nn.init.constant_(p, 0)

        # ---------------------------------------------------------
        # 3. Xavier 初始化 FFN
        # ---------------------------------------------------------
        for m in self.ffn.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)


class AR(nn.Module):
    def __init__(
            self,
            model_clip,
            model_mae,
            dino_dir,
            rgb_shape,
            patch_size,
            keypoint_num,
            keypoint_dim,
            hidden_size,
            sequence_length,
            chunk_size,
            training_target,
            img_feat_dim,
            patch_feat_dim,
            lang_feat_dim,
            resampler_params,
            without_norm_pixel_loss,
            use_hand_rgb=False,
            frozen_visual=True,
            frozen_text=True,
            mode='train',
            **kwargs
    ):
        super().__init__()

        print('-------------------init-------------------')

        self.mode = mode

        self.sequence_length = sequence_length
        self.chunk_size = chunk_size

        self.keypoint_num = keypoint_num
        self.keypoint_dim = keypoint_dim

        # GPT
        self.hidden_size = hidden_size
        config = transformers.GPT2Config(
            vocab_size=1,
            n_embd=hidden_size,
            **kwargs
        )

        self.transformer = GPT2Model(config)

        # Perciever resampler
        self.n_patch_latents = resampler_params['num_latents']
        self.perceiver_resampler = PerceiverResampler(
            dim=patch_feat_dim,
            depth=resampler_params['depth'],
            dim_head=resampler_params['dim_head'],
            heads=resampler_params['heads'],
            num_latents=self.n_patch_latents,
            num_media_embeds=resampler_params['num_media_embeds'])  
        
        self.perceiver_resampler_dino = PerceiverResampler(
            dim=768,
            depth=resampler_params['depth'],
            dim_head=resampler_params['dim_head'],
            heads=resampler_params['heads'],
            num_latents=self.n_patch_latents,
            num_media_embeds=resampler_params['num_media_embeds'])  

        # CLIP for language encoding
        self.model_clip = model_clip
        if frozen_text:
            for _, param in self.model_clip.named_parameters():
                param.requires_grad = False

        # MAE for image encoding
        self.model_mae = model_mae
        if frozen_visual:
            for _, param in self.model_mae.named_parameters():
                param.requires_grad = False
        
        self.patch_size = patch_size
        self.image_size = rgb_shape
        self.img_feat_dim = img_feat_dim
        self.lang_feat_dim = lang_feat_dim
        self.patch_feat_dim = patch_feat_dim
        self.use_hand_rgb = use_hand_rgb

        self.pose_pred = False
        self.fwd_pred = False
        self.global_exo_pred = False
        self.local_exo_pred = False

        if 'pose_pred' in training_target:
            self.pose_pred = True
        if 'fwd_pred' in training_target:
            self.fwd_pred = True
        if 'global_exo_pred' in training_target:
            self.global_exo_pred = True
        if 'local_exo_pred' in training_target:
            self.local_exo_pred = True
            
        # if not self.novel:
        print('use dino v2')
        if os.path.exists(dino_dir):
            self.dino = AutoModel.from_pretrained(dino_dir,device_map='cpu')
            print('use local dinov2')
        else:
            self.dino = AutoModel.from_pretrained('facebook/dinov2-base',device_map='cpu')
        for param in self.dino.parameters():
            param.requires_grad = False
        self.dino = FiLMedPrismaticVisionBackbone(self.dino)

        self.without_norm_pixel_loss = without_norm_pixel_loss

        ### handformer extract hand pose feature
        self.pose_encoder = HF_Pose(
                        microaction_window_size=1, num_joints=21, num_classes=24,
                        embedding_dim_final=self.hidden_size, use_2d_pose=False, dropout=0, microaction_overlap=0.0, # [0.0, 0.99)
                        trajectory_atten_dim_per_head=4, trajectory_tcn_kernel_size=1, trajectory_tcn_stride=[1,1,1], trajectory_tcn_dilations=[1,1],
                        use_global_wrist_reference=True, include_orientation_in_global_wrist_ref=True, use_both_wrists=True, separate_hands=True,
                        tf_heads=8, tf_layers=2
                    )

        # ####################### project layers ##########################3
        # # Relative timestep embedding
        self.embed_timestep = nn.Embedding(self.sequence_length, hidden_size)

        # Embedding function for languages
        self.embed_lang = torch.nn.Linear(self.lang_feat_dim, hidden_size)

        # # Embedding functions for images
        self.embed_img = torch.nn.Linear(self.img_feat_dim, hidden_size)
        self.embed_dino_img = torch.nn.Linear(self.img_feat_dim, hidden_size)
        self.embed_patch = torch.nn.Linear(self.patch_feat_dim, hidden_size)
        self.embed_dino_patch = torch.nn.Linear(self.patch_feat_dim, hidden_size)
        # Layer norm
        self.embed_ln = nn.LayerNorm(hidden_size)

        # # pose query token
        self.pose_chunk_queries = nn.Embedding(chunk_size, hidden_size)  ## pose chunk 令牌
        self.pose_chunk_queries.weight.data.fill_(0) # finetune it from zero weight

        ### exo global
        self.global_exo_queries = nn.Embedding(1, hidden_size)

        ### exo local
        self.local_exo_queries = nn.Embedding(chunk_size, hidden_size)

        # # Observation query token
        self.obs_queries = nn.Embedding(self.n_patch_latents + 1, self.hidden_size)

        ## exo g guide and init
        self.g_exo_guide = ExoGuidedPoseRefiner(self.hidden_size, num_heads=8, dropout=0.0)
        #########

        ## exo l guide and init
        self.l_exo_guide = ExoSoftAlignPoseRefiner(self.hidden_size, num_heads=8, dropout=0.0)
        #########

        ###################################
        # pose prediction
        self.pred_pose_mlps = nn.ModuleList([
            nn.Linear(hidden_size, hidden_size)])

        self.pred_pose = nn.Linear(hidden_size, self.keypoint_num * (self.keypoint_dim+1))  ## +1 指的是valid
        ##################################

        # pose prediction global
        self.pred_exo_mlps = nn.ModuleList([
            nn.Linear(hidden_size, self.img_feat_dim)])

        # pose prediction local
        self.pred_exo_mlps_local = nn.ModuleList([
            nn.Linear(hidden_size, self.img_feat_dim)])

        # # Forward prediction
        self.decoder_embed = nn.Linear(hidden_size, hidden_size, bias=True)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, 1, hidden_size))
        decoder_depth = 2
        self.decoder_blocks = nn.ModuleList([
            Block(hidden_size, 16, 4, qkv_bias=True, qk_scale=None, norm_layer=nn.LayerNorm)
            for i in range(decoder_depth)])
        self.decoder_norm = nn.LayerNorm(hidden_size)
        self.decoder_pred = nn.Linear(hidden_size, self.patch_size**2 * 3, bias=True) # decoder to patch
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, (self.image_size//self.patch_size)**2,
            hidden_size), requires_grad=False)  # (1, n_patch, h)
        decoder_pos_embed = get_2d_sincos_pos_embed(self.decoder_pos_embed.shape[-1], (self.image_size//self.patch_size)) #(196*384)
        self.decoder_pos_embed.data.copy_(torch.from_numpy(decoder_pos_embed).float().unsqueeze(0))

    def forward(self, 
                rgb_img,
                pose_state, 
                language, 
                attention_mask,
                rgb_img_exo=None,
                mask_exo=None,
    ):
        
        prediction = self.forward_predict(
            rgb_img,
            pose_state, 
            language, 
            attention_mask,
            self.mode,
            rgb_img_exo,
            mask_exo)
            
        return prediction

    def forward_predict(self, 
                rgb_img,
                pose_state, 
                language, 
                attention_mask,
                mode='train',
                rgb_img_exo=None,
                mask_exo=None
    ):
        
        obs_preds = None
        obs_targets = None
        pose_preds = None
        pose_valid_preds = None
        global_exo_pred_embedding = None
        global_exo_target_embedding = None
        local_exo_pred_embedding = None
        local_exo_target_embedding = None
        local_masks_exo = None
        
        batch_size, sequence_length, c, h, w = rgb_img.shape

        ## pose state
        pose_state = pose_state.permute(0, 3, 1, 2) # b, seq_len, keypoint_num, keypoint_dim -- > b, keypoint_dim, seq_len, keypoint_num
        keypoint_num_single = self.keypoint_num // 2
        pose_state_input = pose_state.view(batch_size, self.keypoint_dim, self.sequence_length, keypoint_num_single, 2)
        pose_state_embedding_global, pose_state_embedding = self.pose_encoder(pose_state_input) #batch_out_action_feature, batch_out_maction_features

        # Embed language
        lang_embeddings = self.model_clip.encode_text(language) # B, 512
        lang_embeddings = lang_embeddings / (lang_embeddings.norm(dim=1, keepdim=True) + 1e-6) # normalization 
        # B,512 | Linear(512,384)
        lang_embeddings = self.embed_lang(lang_embeddings.float())  # (b, h)
        
        # Get obs and patch feature from MAE
        # B*t, 768;B*t, 196, 768 
        obs_embeddings, patch_embeddings = self.model_mae(
            rgb_img.view(batch_size*sequence_length, c, h, w)
            )  # (b * t, img_feat_dim), (b * t, n_patches, patch_feat_dim)
        # B, chunk_size, 768
        obs_embeddings = obs_embeddings.view(batch_size, sequence_length, -1)  # (b, t, img_feat_dim)

        if mode == 'train':
            #########################################################
            # Get obs and patch feature from MAE (exo)
            batch_size_exo, sequence_length_exo, c_exo, h_exo, w_exo = rgb_img_exo.shape
            obs_embeddings_exo, patch_embeddings_exo = self.model_mae(
                rgb_img_exo.view(batch_size_exo*sequence_length_exo, c, h, w)
                )  
            obs_embeddings_exo = obs_embeddings_exo.view(batch_size_exo, sequence_length_exo, -1)  # (b, sequence_length_exo, img_feat_dim)
            mask_exo_expanded = mask_exo.unsqueeze(-1)  # [b, seq, 1]
            ###目前exo视频长度是[b,seq+chunk, ...],可以将其组织成[b, seq, chunk, ...] 第1个seq对应 第2-11个chunk， 以此类推
            ##它的具体含义是：对于序列中的每一个时刻 t 取出 从 t+1 开始到未来chunksize的帧

            ### 组织local exo chunk 和 mask chunk
            local_embeddings_exo = reshape_exo_to_seq_chunk(obs_embeddings_exo, self.sequence_length, self.chunk_size)
            local_masks_exo = reshape_exo_to_seq_chunk(mask_exo_expanded, self.sequence_length, self.chunk_size)
            ########

            #### 计算exo视频全局特征 ######
            global_embeddings_exo = (obs_embeddings_exo * mask_exo_expanded).sum(dim=1)  # [b, c]
            valid_count_exo = mask_exo_expanded.sum(dim=1).clamp(min=1e-6)  # [b, 1]
            global_embeddings_exo = global_embeddings_exo / valid_count_exo  # [b, c]
            global_embeddings_exo = global_embeddings_exo.unsqueeze(1)
            ######################################################
        else:
            global_embeddings_exo = None
            local_embeddings_exo = None
            local_masks_exo = None

        # get dino features       
        B,T,C,H,W = rgb_img.shape
        dino_out = self.dino(pixel_values=rgb_img.reshape(B*T, C, H, W), language_embeddings=lang_embeddings.view(B, 1, -1))
        dino_embeddings = dino_out.pooler_output
        dino_patch_embeddings = dino_out.last_hidden_state
        n_dino_patches = dino_patch_embeddings.shape[1]
        dino_embeddings = einops.rearrange(dino_embeddings, '(b t) c-> b t  c', b=B, t=T)
        n_dino_embeddings = 1

        # pixel_level target
        if self.fwd_pred:
            p = self.patch_size # 16
            h_p = h // p
            w_p = w // p
            # B, chunk_size, 3, patch_num_h, patch_size, patch_num_w, patch_size
            rgb_img = rgb_img.reshape(shape=(batch_size, sequence_length, 3, h_p, p, w_p, p)) 
            obs_targets = rgb_img.permute(0, 1, 3, 5, 4, 6, 2)
            obs_targets = obs_targets.reshape(shape=(batch_size, sequence_length, h_p * w_p, (p**2) * 3))  # (b, t, n_patches, p*p*3)
            # norm the target 
            obs_targets = (obs_targets - obs_targets.mean(dim=-1, keepdim=True)
                ) / (obs_targets.var(dim=-1, unbiased=True, keepdim=True).sqrt() + 1e-6)
        
        # Use resampler to process patch embeddings: main obs (MAE)
        patch_embeddings = patch_embeddings.unsqueeze(1)  # (b * t, 1, n_patches, patch_feat_dim)
        patch_embeddings = self.perceiver_resampler(patch_embeddings)  # (b * t, 1, n_patch_latents, patch_feat_dim)
        patch_embeddings = patch_embeddings.squeeze(1)  # (b * t, n_patch_latents, patch_feat_dim)
        patch_embeddings = patch_embeddings.view(batch_size, sequence_length, self.n_patch_latents, self.patch_feat_dim)  # (b, t, n_patch_latents, patch_feat_dim)

        # Use resampler to process patch embeddings: (DINO)       
        dino_patch_embeddings = dino_patch_embeddings.unsqueeze(1)
        dino_patch_embeddings = self.perceiver_resampler_dino(dino_patch_embeddings)
        dino_patch_embeddings = dino_patch_embeddings.squeeze(1)
        dino_patch_embeddings = dino_patch_embeddings.view(batch_size, sequence_length, self.n_patch_latents, -1)  # (b, t, n_patch_latents, patch_feat_dim)

        # Embed images and patches linear
        obs_embeddings = self.embed_img(obs_embeddings.float())  # (b, t, h)
        dino_obs_embeddings = self.embed_dino_img(dino_embeddings.float())  # (b, t, h)
        patch_embeddings = self.embed_patch(patch_embeddings.float())  # (b, t, n_patch_latents, h)
        dino_patch_embeddings = self.embed_dino_patch(dino_patch_embeddings.float())  # (b, t, n_dino_patches, h)

        # Add timestep embeddings
        time_embeddings = self.embed_timestep.weight  # (seq_len, h)
        lang_embeddings = lang_embeddings.view(batch_size, 1, -1) + time_embeddings
        pose_state_embedding = pose_state_embedding + time_embeddings

        # patch embedding add time
        patch_embeddings = patch_embeddings + time_embeddings.view(sequence_length, 1, self.hidden_size)
        dino_patch_embeddings = dino_patch_embeddings + time_embeddings.view(sequence_length, 1, self.hidden_size) ### 原来没有

        # global embedding add time
        obs_embeddings = obs_embeddings + time_embeddings
        dino_obs_embeddings = dino_obs_embeddings + time_embeddings

        #准备序列输入
        # Format sequence: lang 1 , state 1 , mae patch 9, mae obs 1, dino patch 9, dino obs 1, [ACT], [OBS], 
        lang_embeddings = lang_embeddings.view(batch_size, sequence_length, 1, self.hidden_size)
        pose_state_embedding = pose_state_embedding.view(batch_size, sequence_length, 1, self.hidden_size)
        obs_embeddings = obs_embeddings.view(batch_size, sequence_length, 1, self.hidden_size)
        dino_obs_embeddings = dino_obs_embeddings.view(batch_size, sequence_length, 1, self.hidden_size)
        stacked_inputs = torch.cat(
                (lang_embeddings, 
                 pose_state_embedding, 
                 patch_embeddings, 
                 obs_embeddings,
                 dino_patch_embeddings,
                 dino_obs_embeddings,
                ), dim=2)  # (b, t, n_tokens, h)

        if self.pose_pred:
            ### pose
            # 1, 384
            # pose_queries = self.pose_queries.weight  # (1, h)
            pose_chunk_queries = self.pose_chunk_queries.weight #+ pose_queries # (chunk_size, h)
            # query 10 times
            pose_chunk_queries = pose_chunk_queries.view(1, 1, self.chunk_size, self.hidden_size).repeat(batch_size, sequence_length, 1, 1)  # (b, t, chunk_size, h)
            stacked_inputs = torch.cat((stacked_inputs, pose_chunk_queries), dim=2)  # (b, t, n_tokens, h)

        if self.fwd_pred:
            obs_queries = self.obs_queries.weight  # (n_patch_latents + 1, h)
            #  query 10 times
            obs_queries = obs_queries.view(1, 1, self.n_patch_latents + 1, self.hidden_size).repeat(batch_size, sequence_length, 1, 1)  # (b, t, n_patch_latents + 1, h)
            stacked_inputs = torch.cat((stacked_inputs, obs_queries), dim=2)
        
        if self.global_exo_pred:
            global_exo_queries = self.global_exo_queries.weight
            global_exo_queries = global_exo_queries.view(1, 1, 1, self.hidden_size).repeat(batch_size, sequence_length, 1, 1)
            stacked_inputs = torch.cat((stacked_inputs,  global_exo_queries), dim=2)

        ### local 
        if self.local_exo_pred:
            local_exo_queries = self.local_exo_queries.weight
            local_exo_queries = local_exo_queries.view(1, 1, self.chunk_size, self.hidden_size).repeat(batch_size, sequence_length, 1, 1)
            stacked_inputs = torch.cat((stacked_inputs,  local_exo_queries), dim=2)

        # Number of tokens
        n_lang_tokens = 1
        n_pose_state_tokens = 1
        n_patch_tokens = self.n_patch_latents # 9
        n_obs_tokens = 1
        n_dino_patch_tokens = self.n_patch_latents # 9
        n_dino_obs_tokens = 1

        n_tokens = n_lang_tokens + n_pose_state_tokens + n_patch_tokens + n_obs_tokens + n_dino_patch_tokens + n_dino_obs_tokens

        # 输出的token
        n_pose_pred_tokens = self.chunk_size
        n_local_exo_pred_tokens = self.chunk_size

        if self.pose_pred:
            pose_query_token_start_i = n_tokens
            n_tokens += self.chunk_size # chunk pose

        if self.fwd_pred:
            obs_query_token_start_i = n_tokens
            n_tokens += (n_patch_tokens + n_obs_tokens)

        ### exo
        if self.global_exo_pred:
            global_exo_query_token_start_i = n_tokens
            n_tokens += 1

        if self.local_exo_pred:
            local_exo_query_token_start_i = n_tokens
            n_tokens += self.chunk_size # chunk exo frames

        # Layer norm
        stacked_inputs = stacked_inputs.reshape(batch_size, n_tokens * sequence_length, self.hidden_size)
        stacked_inputs = self.embed_ln(stacked_inputs)

        # Attention mask 对seq的mask
        stacked_attention_mask = attention_mask.view(batch_size, sequence_length, 1)

        ## repeat
        stacked_attention_mask = stacked_attention_mask.repeat(
            1, 1, n_lang_tokens + n_pose_state_tokens + n_patch_tokens + n_obs_tokens + n_dino_obs_tokens + n_dino_patch_tokens)

        if self.pose_pred:
            pose_query_attention_mask = torch.zeros((batch_size, sequence_length, n_pose_pred_tokens), dtype=torch.long, device=stacked_inputs.device) # pose
            stacked_attention_mask = torch.cat((stacked_attention_mask, pose_query_attention_mask), dim=2)

        if self.fwd_pred:
            obs_query_attention_mask = torch.zeros((batch_size, sequence_length, n_patch_tokens + n_obs_tokens), dtype=torch.long, device=stacked_inputs.device)
            stacked_attention_mask = torch.cat((stacked_attention_mask, obs_query_attention_mask), dim=2)

        ### exo
        if self.global_exo_pred:
            global_exo_attention_mask = torch.zeros((batch_size, sequence_length, 1), dtype=torch.long, device=stacked_inputs.device) 
            stacked_attention_mask = torch.cat((stacked_attention_mask, global_exo_attention_mask), dim=2)

        if self.local_exo_pred:
            local_exo_attention_mask = torch.zeros((batch_size, sequence_length, n_local_exo_pred_tokens), dtype=torch.long, device=stacked_inputs.device) 
            stacked_attention_mask = torch.cat((stacked_attention_mask, local_exo_attention_mask), dim=2)

        stacked_attention_mask = stacked_attention_mask.reshape(batch_size, n_tokens * sequence_length)

        # GPT-2 forward pass
        transformer_outputs = self.transformer(
            inputs_embeds=stacked_inputs, # b,l,c
            attention_mask=stacked_attention_mask, # b, l
        )

        x = transformer_outputs['last_hidden_state']
        x = x.reshape(batch_size, sequence_length, n_tokens, self.hidden_size)

        ###exo
        # global
        if self.global_exo_pred:
            global_exo_pred_embedding = x[:, :, global_exo_query_token_start_i:(global_exo_query_token_start_i+1)]
            global_exo_guidance = global_exo_pred_embedding
            
            for pred_exo_mlp in self.pred_exo_mlps:
                global_exo_pred_embedding = pred_exo_mlp(global_exo_pred_embedding)

            if global_embeddings_exo is not None:
                global_exo_target_embedding = global_embeddings_exo.unsqueeze(1).repeat(1,self.sequence_length,1,1)

        # local
        if self.local_exo_pred:
            local_exo_pred_embedding = x[:, :, local_exo_query_token_start_i:(local_exo_query_token_start_i+self.chunk_size)]
            local_exo_guidance = local_exo_pred_embedding

            for pred_exo_mlp_local in self.pred_exo_mlps_local:
                local_exo_pred_embedding = pred_exo_mlp_local(local_exo_pred_embedding)

            if (local_embeddings_exo is not None) and (local_masks_exo is not None):
                local_exo_target_embedding = local_embeddings_exo
                local_masks_exo = local_masks_exo.squeeze(-1)


        # pose prediction
        if self.pose_pred:
            pose_embedding = x[:, :, pose_query_token_start_i:(pose_query_token_start_i+self.chunk_size)]

            #####################################
            ## exo global local guide
            # pose_embedding_g = self.g_exo_guide(pose_embedding, global_exo_guidance)
            # pose_embedding_l = self.l_exo_guide(pose_embedding, local_exo_guidance)
            # pose_embedding = pose_embedding_g + pose_embedding_l

            # sequential
            pose_embedding_g = self.g_exo_guide(pose_embedding, global_exo_guidance)
            pose_embedding_g_l = self.l_exo_guide(pose_embedding_g, local_exo_guidance)
            pose_embedding = pose_embedding_g_l

            ###################################

            for pred_pose_mlp in self.pred_pose_mlps:
                pose_embedding = pred_pose_mlp(pose_embedding)

            # pose and valid prediction
            pose_joint_valid_preds = self.pred_pose(pose_embedding)  # (b, t, chunk_size, act_dim - 1)
            pose_joint_valid_preds = pose_joint_valid_preds.view(batch_size, self.sequence_length, self.chunk_size, self.keypoint_num, self.keypoint_dim + 1) #最后一维表示valid

            ## 拆分 (前3维为 x,y,z 第4维为这个关节的valid)
            pose_preds = pose_joint_valid_preds[...,:3]
            pose_valid_preds = pose_joint_valid_preds[..., 3:].squeeze(-1)

        # Forward prediction (reconstruction image)
        if self.fwd_pred:
            mask_token = self.mask_token  # (1, 1, 1, h)
            mask_tokens = mask_token.repeat(batch_size, sequence_length, (self.image_size//self.patch_size)**2, 1)  # (b, l, n_patches, h)
            mask_tokens = mask_tokens + self.decoder_pos_embed.unsqueeze(0).repeat(batch_size, sequence_length, 1, 1)  # (b, l, n_patches, h)
            obs_pred = self.decoder_embed(x[:, :, obs_query_token_start_i:(obs_query_token_start_i + self.n_patch_latents + n_obs_tokens)])  # (b, l, n_patch_latents + 1, h)
            obs_pred_ = torch.cat([obs_pred, mask_tokens], dim=2)  # (b, l, n_patches + n_patch_latens + 1, h)
            obs_pred_ = obs_pred_.reshape(-1, obs_pred_.shape[-2], obs_pred_.shape[-1])  # (b * l, n_patches + n_patch_latens + 1, h)
            for blk in self.decoder_blocks:
                obs_pred_ = blk(obs_pred_)
            obs_pred_ = self.decoder_norm(obs_pred_)
            obs_preds = self.decoder_pred(obs_pred_)  # (b * l, n_patches + n_patch_latens + 1, h)
            obs_preds = obs_preds.reshape(batch_size, sequence_length, -1, obs_preds.shape[-1])  # (b, l, n_patches + n_patch_latens + 1, h)
            obs_preds = obs_preds[:, :, (self.n_patch_latents+n_obs_tokens):]  # (b, l, n_patches, h)


        # output
        prediction = {
            'obs_preds': obs_preds,
            'obs_targets': obs_targets,
            'pose_preds': pose_preds,
            'pose_valid_preds': pose_valid_preds,
            'global_exo_pred_embedding': global_exo_pred_embedding,
            'global_exo_target_embedding': global_exo_target_embedding,
            'local_exo_pred_embedding': local_exo_pred_embedding,
            'local_exo_target_embedding': local_exo_target_embedding,
            'local_masks_exo': local_masks_exo
        }
        return prediction
    