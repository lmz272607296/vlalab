import os
import sys
import time
import random
import logging
from pathlib import Path
from typing import Tuple, Dict

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import Dataset, DataLoader, random_split
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

import hydra
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm


try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from model import ACTPolicy

log = logging.getLogger(__name__)

class ChopstickACTDataset(Dataset):

    def __init__(
        self,
        file_path: str,
        obs_key: str = "observations",
        action_key: str = "actions",
        chunk_size: int = 20,
        auto_chunk: bool = True,
    ):
        super().__init__()
        self.chunk_size = chunk_size
        self.auto_chunk = auto_chunk

        with h5py.File(file_path, "r") as f:
            obs_raw = np.array(f[obs_key], dtype=np.float32)
            act_raw = np.array(f[action_key], dtype=np.float32)
        self.obs_mean = obs_raw.mean(axis=0)
        self.obs_std = obs_raw.std(axis=0) + 1e-6
        obs_norm = (obs_raw - self.obs_mean) / self.obs_std

        if auto_chunk:
            N = len(obs_norm)
            self.obs = obs_norm  
            actions_chunked = np.zeros((N, chunk_size, act_raw.shape[-1]), dtype=np.float32)
            for i in range(N):
                end = min(i + chunk_size, N)
                length = end - i
                actions_chunked[i, :length] = act_raw[i:end]

                if length < chunk_size:
                    actions_chunked[i, length:] = act_raw[-1]

            self.actions = actions_chunked  
        else:

            assert act_raw.ndim == 3, (
                "auto_chunk=False 时，actions 须为 [N, chunk_size, action_dim]"
            )
            self.obs = obs_norm
            self.actions = act_raw

        log.info(
            f"数据集加载完毕 | 样本数: {len(self.obs)} | "
            f"obs_dim: {self.obs.shape[-1]} | chunk_size: {self.actions.shape[1]}"
        )

    def __len__(self) -> int:
        return len(self.obs)

    def __getitem__(self, idx: int) -> Tuple[Tensor, Tensor]:
        obs = torch.from_numpy(self.obs[idx])
        actions = torch.from_numpy(self.actions[idx])
        return obs, actions

    def get_normalizer_stats(self) -> Dict[str, np.ndarray]:
        return {"obs_mean": self.obs_mean, "obs_std": self.obs_std}



def build_scheduler(optimizer, cfg_scheduler, cfg_train, steps_per_epoch: int):
    """
    构建带 warmup 的 CosineAnnealing 调度器。
    """
    name = cfg_scheduler.name
    warmup_epochs = cfg_scheduler.get("warmup_epochs", 0)
    min_lr = cfg_scheduler.get("min_lr", 1e-6)
    total_epochs = cfg_train.epochs

    if name == "cosine":
        cosine = CosineAnnealingLR(
            optimizer,
            T_max=max(total_epochs - warmup_epochs, 1),
            eta_min=min_lr,
        )
        if warmup_epochs > 0:
            warmup = LinearLR(
                optimizer,
                start_factor=0.1,
                end_factor=1.0,
                total_iters=warmup_epochs,
            )
            scheduler = SequentialLR(
                optimizer,
                schedulers=[warmup, cosine],
                milestones=[warmup_epochs],
            )
        else:
            scheduler = cosine
    elif name == "none":
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda e: 1.0)
    else:
        raise ValueError(f"未知调度器: {name}")

    return scheduler

def init_wandb(cfg: DictConfig, model: ACTPolicy) -> None:
    if not (cfg.wandb.enabled and WANDB_AVAILABLE):
        if cfg.wandb.enabled and not WANDB_AVAILABLE:
            log.warning("WandB 未安装，跳过日志记录。pip install wandb 即可启用。")
        return

    run_name = cfg.wandb.name or f"act_{time.strftime('%m%d_%H%M%S')}"
    wandb.init(
        project=cfg.wandb.project,
        entity=cfg.wandb.entity or None,
        name=run_name,
        tags=list(cfg.wandb.tags),
        config=OmegaConf.to_container(cfg, resolve=True),
    )
    wandb.watch(model, log="gradients", log_freq=200)
    log.info(f"WandB run 已启动: {run_name}")


def log_wandb(metrics: dict, step: int, enabled: bool) -> None:
    if enabled and WANDB_AVAILABLE and wandb.run is not None:
        wandb.log(metrics, step=step)


def train_one_epoch(
    model: ACTPolicy,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: str,
    grad_clip: float,
    global_step: int,
    log_every: int,
    wandb_enabled: bool,
) -> Tuple[float, int]:
    model.train()
    total_loss = 0.0
    n_batches = 0

    pbar = tqdm(loader, desc="Train", leave=False, dynamic_ncols=True)
    for obs, actions in pbar:
        obs = obs.to(device)
        actions = actions.to(device)

        loss, metrics = model.compute_loss(obs, actions)

        optimizer.zero_grad()
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        total_loss += loss.item()
        n_batches += 1
        global_step += 1

        pbar.set_postfix(
            loss=f"{loss.item():.5f}",
            recon=f"{metrics['loss/recon']:.5f}",
            kl=f"{metrics['loss/kl']:.5f}",
        )

        if global_step % log_every == 0:
            log_wandb(
                {f"train/{k.split('/')[-1]}": v for k, v in metrics.items()},
                step=global_step,
                enabled=wandb_enabled,
            )

    return total_loss / max(n_batches, 1), global_step


@torch.no_grad()
def validate(
    model: ACTPolicy,
    loader: DataLoader,
    device: str,
) -> dict:
    model.eval()
    agg = {"loss/total": 0.0, "loss/recon": 0.0, "loss/kl": 0.0}
    n = 0

    for obs, actions in loader:
        obs = obs.to(device)
        actions = actions.to(device)
        _, metrics = model.compute_loss(obs, actions)
        for k in agg:
            agg[k] += metrics[k]
        n += 1

    return {k: v / max(n, 1) for k, v in agg.items()}



@hydra.main(
    config_path=str(PROJECT_ROOT / "/deltadisk/dachuang/robot_project/hand/source/hand/config/learning"),
    config_name="bc",
    version_base=None,
)
def train(cfg: DictConfig) -> None:
    # ---- 固定随机种子 ----
    seed = cfg.get("seed", 42)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    log.info("=" * 60)
    log.info("ACT 种子专家策略训练")
    log.info(OmegaConf.to_yaml(cfg))
    log.info("=" * 60)

    device = cfg.device if torch.cuda.is_available() else "cpu"
    save_dir = Path(PROJECT_ROOT) / cfg.save.dir
    save_dir.mkdir(parents=True, exist_ok=True)

    # ---- 数据集 ----
    full_dataset = ChopstickACTDataset(
        file_path=cfg.data.path,
        obs_key=cfg.data.obs_key,
        action_key=cfg.data.action_key,
        chunk_size=cfg.model.chunk_size,
        auto_chunk=cfg.data.auto_chunk,
    )

    val_size = int(cfg.data.val_split * len(full_dataset))
    train_size = len(full_dataset) - val_size
    train_set, val_set = random_split(
        full_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(seed),
    )

    train_loader = DataLoader(
        train_set,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=cfg.train.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory,
    )

    log.info(f"训练集: {train_size} 样本 | 验证集: {val_size} 样本")

    # ---- 模型 ----
    model = ACTPolicy(
        obs_dim=cfg.model.obs_dim,
        action_dim=cfg.model.action_dim,
        chunk_size=cfg.model.chunk_size,
        latent_dim=cfg.model.latent_dim,
        d_model=cfg.model.d_model,
        nhead=cfg.model.nhead,
        num_encoder_layers=cfg.model.num_encoder_layers,
        num_decoder_layers=cfg.model.num_decoder_layers,
        dropout=cfg.model.dropout,
        kl_weight=cfg.model.kl_weight,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info(f"模型参数量: {total_params / 1e6:.2f}M")

    # ---- 优化器 & 调度器 ----
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.train.lr,
        weight_decay=cfg.train.weight_decay,
    )
    scheduler = build_scheduler(
        optimizer, cfg.train.scheduler, cfg.train,
        steps_per_epoch=len(train_loader),
    )

    # ---- WandB ----
    wandb_enabled = cfg.wandb.enabled and WANDB_AVAILABLE
    init_wandb(cfg, model)

    # ---- 保存归一化统计量（供推理时使用）----
    norm_stats = full_dataset.get_normalizer_stats()
    np.save(save_dir / "normalizer_stats.npy", norm_stats)
    log.info(f"归一化统计量已保存至: {save_dir / 'normalizer_stats.npy'}")

    # ---- 训练循环 ----
    best_val_loss = float("inf")
    global_step = 0
    log_every = cfg.wandb.log_every_n_steps

    for epoch in range(1, cfg.train.epochs + 1):
        t0 = time.time()

        train_loss, global_step = train_one_epoch(
            model, train_loader, optimizer, device,
            cfg.train.grad_clip, global_step, log_every, wandb_enabled,
        )

        val_metrics = validate(model, val_loader, device)
        val_loss = val_metrics["loss/total"]

        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]
        elapsed = time.time() - t0

        # ---- 控制台日志 ----
        log.info(
            f"Epoch [{epoch:>4d}/{cfg.train.epochs}] "
            f"| train_loss: {train_loss:.5f} "
            f"| val_loss: {val_loss:.5f} "
            f"| val_recon: {val_metrics['loss/recon']:.5f} "
            f"| val_kl: {val_metrics['loss/kl']:.5f} "
            f"| lr: {current_lr:.2e} "
            f"| {elapsed:.1f}s"
        )

        # ---- WandB epoch 级别日志 ----
        epoch_metrics = {
            "epoch": epoch,
            "train/loss_total": train_loss,
            "val/loss_total": val_loss,
            "val/loss_recon": val_metrics["loss/recon"],
            "val/loss_kl": val_metrics["loss/kl"],
            "train/lr": current_lr,
        }
        log_wandb(epoch_metrics, step=global_step, enabled=wandb_enabled)

        # ---- 保存最优 checkpoint ----
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            ckpt = {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "val_loss": val_loss,
                "cfg": OmegaConf.to_container(cfg, resolve=True),
            }
            best_path = save_dir / "seed_expert_best.pth"
            torch.save(ckpt, best_path)
            log.info(f"✓ 最优模型已保存 (val_loss={val_loss:.5f}): {best_path}")

            if wandb_enabled and wandb.run is not None:
                wandb.summary["best_val_loss"] = best_val_loss
                wandb.summary["best_epoch"] = epoch

        # ---- 定期快照 ----
        if epoch % cfg.save.save_every_n_epochs == 0:
            snap_path = save_dir / f"snapshot_epoch{epoch:04d}.pth"
            torch.save(
                {"epoch": epoch, "model": model.state_dict(), "val_loss": val_loss},
                snap_path,
            )
            log.info(f"快照已保存: {snap_path}")

    # ---- 保存最终模型（兼容旧接口的 seed_expert.pth）----
    final_path = save_dir / "seed_expert.pth"
    torch.save(model.state_dict(), final_path)
    log.info(f"训练完成！最终模型已保存至: {final_path}")
    log.info(f"最优验证损失: {best_val_loss:.5f}")

    if wandb_enabled and wandb.run is not None:
        wandb.finish()


if __name__ == "__main__":
    train()