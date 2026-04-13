
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, Tuple

class SinusoidalPositionEncoding(nn.Module):


    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-torch.log(torch.tensor(10000.0)) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer("pe", pe)

    def forward(self, x: Tensor) -> Tensor:
        """x: [B, T, D]"""
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)



class CVAEEncoder(nn.Module):

    def __init__(
        self,
        action_dim: int,
        obs_dim: int,
        latent_dim: int,
        chunk_size: int,
        d_model: int,
        nhead: int,
        num_encoder_layers: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.chunk_size = chunk_size

        # 将动作序列投影到 d_model
        self.action_proj = nn.Linear(action_dim, d_model)
        # 将观测投影到 d_model，作为 CLS token 的条件
        self.obs_proj = nn.Linear(obs_dim, d_model)

        # CLS token，用于聚合序列信息
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))

        self.pos_enc = SinusoidalPositionEncoding(d_model, max_len=chunk_size + 1, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)

        # 投影到均值和对数方差
        self.mu_proj = nn.Linear(d_model, latent_dim)
        self.logvar_proj = nn.Linear(d_model, latent_dim)

    def forward(self, obs: Tensor, actions: Tensor) -> Tuple[Tensor, Tensor]:

        B = obs.size(0)

        # 构建序列：[CLS, a_0, a_1, ..., a_{T-1}]
        cls = self.cls_token.expand(B, -1, -1)                   # [B, 1, D]
        act_emb = self.action_proj(actions)                        # [B, T, D]

        # 将观测信息加入 CLS token 的初始值
        obs_emb = self.obs_proj(obs).unsqueeze(1)                 # [B, 1, D]
        cls = cls + obs_emb

        seq = torch.cat([cls, act_emb], dim=1)                    # [B, T+1, D]
        seq = self.pos_enc(seq)

        encoded = self.transformer_encoder(seq)                    # [B, T+1, D]
        cls_out = encoded[:, 0]                                    # [B, D]

        mu = self.mu_proj(cls_out)
        logvar = self.logvar_proj(cls_out)
        return mu, logvar


class ACTTransformerDecoder(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        latent_dim: int,
        chunk_size: int,
        d_model: int,
        nhead: int,
        num_decoder_layers: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.chunk_size = chunk_size
        self.d_model = d_model

        # 输入投影
        self.obs_proj = nn.Linear(obs_dim, d_model)
        self.z_proj = nn.Linear(latent_dim, d_model)

        # 可学习的查询 token（每个时间步一个）
        self.query_embed = nn.Embedding(chunk_size, d_model)

        self.pos_enc_memory = SinusoidalPositionEncoding(d_model, max_len=16, dropout=dropout)
        self.pos_enc_query = SinusoidalPositionEncoding(d_model, max_len=chunk_size, dropout=dropout)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_decoder_layers)

        # 动作输出头
        self.action_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, action_dim),
            nn.Tanh(),  # 输出映射到 [-1, 1]，对接 Isaac Lab Action Scale
        )

    def forward(self, obs: Tensor, z: Tensor) -> Tensor:
        """
        Args:
            obs: [B, obs_dim]
            z:   [B, latent_dim]
        Returns:
            actions: [B, chunk_size, action_dim]
        """
        B = obs.size(0)

        # 构建 memory：[obs_token, z_token]
        obs_token = self.obs_proj(obs).unsqueeze(1)   # [B, 1, D]
        z_token = self.z_proj(z).unsqueeze(1)          # [B, 1, D]
        memory = torch.cat([obs_token, z_token], dim=1)  # [B, 2, D]
        memory = self.pos_enc_memory(memory)

        # 构建查询序列（可学习 + 位置编码）
        idx = torch.arange(self.chunk_size, device=obs.device)
        queries = self.query_embed(idx).unsqueeze(0).expand(B, -1, -1)  # [B, T, D]
        queries = self.pos_enc_query(queries)

        decoded = self.transformer_decoder(queries, memory)   # [B, T, D]
        actions = self.action_head(decoded)                    # [B, T, action_dim]
        return actions


# ===========================================================================
# ACT 完整模型
# ===========================================================================
class ACTPolicy(nn.Module):
    """
    ACT (Action Chunking with Transformers) 完整策略。

    训练模式:
        forward(obs, actions) -> (pred_actions, mu, logvar)
        损失 = MSE(pred_actions, actions) + beta * KL(N(mu,σ) || N(0,1))

    推理模式:
        forward(obs) -> pred_actions  (z 置零，走先验路径)
    """

    def __init__(
        self,
        obs_dim: int = 21,
        action_dim: int = 21,
        chunk_size: int = 20,
        latent_dim: int = 32,
        d_model: int = 256,
        nhead: int = 8,
        num_encoder_layers: int = 4,
        num_decoder_layers: int = 4,
        dropout: float = 0.1,
        kl_weight: float = 10.0,
    ):
        super().__init__()
        self.chunk_size = chunk_size
        self.latent_dim = latent_dim
        self.kl_weight = kl_weight

        self.cvae_encoder = CVAEEncoder(
            action_dim=action_dim,
            obs_dim=obs_dim,
            latent_dim=latent_dim,
            chunk_size=chunk_size,
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            dropout=dropout,
        )

        self.decoder = ACTTransformerDecoder(
            obs_dim=obs_dim,
            action_dim=action_dim,
            latent_dim=latent_dim,
            chunk_size=chunk_size,
            d_model=d_model,
            nhead=nhead,
            num_decoder_layers=num_decoder_layers,
            dropout=dropout,
        )

    def reparameterize(self, mu: Tensor, logvar: Tensor) -> Tensor:
        """重参数化采样。"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(
        self,
        obs: Tensor,
        actions: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Optional[Tensor], Optional[Tensor]]:
        """
        Args:
            obs:     [B, obs_dim]
            actions: [B, chunk_size, action_dim]  训练时传入，推理时为 None

        Returns:
            pred_actions: [B, chunk_size, action_dim]
            mu:           [B, latent_dim]  或 None（推理时）
            logvar:       [B, latent_dim]  或 None（推理时）
        """
        if actions is not None:
            # ---- 训练路径：通过 CVAE encoder 采样 z ----
            mu, logvar = self.cvae_encoder(obs, actions)
            z = self.reparameterize(mu, logvar)
        else:
            # ---- 推理路径：z 使用先验均值 0 ----
            mu, logvar = None, None
            z = torch.zeros(obs.size(0), self.latent_dim, device=obs.device)

        pred_actions = self.decoder(obs, z)
        return pred_actions, mu, logvar

    def compute_loss(
        self,
        obs: Tensor,
        actions: Tensor,
    ) -> Tuple[Tensor, dict]:
        """
        计算训练损失。
        Returns:
            total_loss: scalar
            metrics:    dict，包含各分项损失，用于 WandB 记录
        """
        pred_actions, mu, logvar = self.forward(obs, actions)

        # 重建损失（L1 比 MSE 对离群点更鲁棒）
        recon_loss = F.l1_loss(pred_actions, actions)

        # KL 散度
        kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

        total_loss = recon_loss + self.kl_weight * kl_loss

        metrics = {
            "loss/total": total_loss.item(),
            "loss/recon": recon_loss.item(),
            "loss/kl": kl_loss.item(),
        }
        return total_loss, metrics

    @torch.no_grad()
    def predict(self, obs: Tensor) -> Tensor:
        """推理接口，返回 chunk_size 步动作序列。"""
        self.eval()
        pred_actions, _, _ = self.forward(obs)
        return pred_actions


# ===========================================================================
# 全局单例（兼容 Isaac Lab MDP 调度器）
# ===========================================================================
_EXPERT_MODEL: Optional[ACTPolicy] = None


def get_expert_model(
    checkpoint_path: Optional[str] = None,
    device: str = "cuda",
    **model_kwargs,
) -> Optional[ACTPolicy]:
    """
    获取全局专家模型单例。
    在 Isaac Lab 的 MDP rewards.py 中直接调用即可，无需重复实例化。

    Args:
        checkpoint_path: .pth 文件路径，None 则返回未初始化模型
        device:          推理设备
        **model_kwargs:  透传给 ACTPolicy.__init__ 的超参数
    """
    global _EXPERT_MODEL
    if _EXPERT_MODEL is None and checkpoint_path is not None:
        _EXPERT_MODEL = ACTPolicy(**model_kwargs).to(device)
        ckpt = torch.load(checkpoint_path, map_location=device)
        # 兼容直接保存 state_dict 或包含 'model' 键的 checkpoint
        state_dict = ckpt.get("model", ckpt)
        _EXPERT_MODEL.load_state_dict(state_dict)
        _EXPERT_MODEL.eval()
        print(f"[ACTPolicy] 专家模型已从 {checkpoint_path} 加载，设备: {device}")
    return _EXPERT_MODEL


def reset_expert_model() -> None:
    """重置单例，用于测试或重新加载。"""
    global _EXPERT_MODEL
    _EXPERT_MODEL = None