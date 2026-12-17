"""MLP expert routing from Qwen3 hidden states on grouped development data."""

import logging
from pathlib import Path
from typing import Dict, List

import numpy as np

logger = logging.getLogger(__name__)

# 专家索引映射
EXPERT_TO_IDX: Dict[str, int] = {
    'text': 0,
    'image': 1,
    'flowchart': 2,
    'general': 3,
}
IDX_TO_EXPERT: Dict[int, str] = {v: k for k, v in EXPERT_TO_IDX.items()}
ALL_EXPERTS: List[str] = ['text', 'image', 'flowchart', 'general']


class RouterMLP:
    """Map a normalized hidden state to four expert probabilities."""

    def __init__(
        self,
        input_dim: int = 4096,
        hidden1: int = 512,
        hidden2: int = 256,
        num_classes: int = 4,
        dropout1: float = 0.15,
        dropout2: float = 0.10,
    ):
        try:
            import torch
            import torch.nn as nn
        except ImportError:
            raise RuntimeError("RouterMLP 需要安装 PyTorch")

        self.input_dim = input_dim
        self.hidden1 = hidden1
        self.hidden2 = hidden2
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        class _MLP(nn.Module):
            def __init__(self):
                super().__init__()
                # Block1：高维压缩，提取粗粒度域特征
                self.block1 = nn.Sequential(
                    nn.Linear(input_dim, hidden1),
                    nn.LayerNorm(hidden1),
                    nn.GELU(),
                    nn.Dropout(dropout1),
                )
                # Block2：特征精炼，学习类间细粒度边界
                self.block2 = nn.Sequential(
                    nn.Linear(hidden1, hidden2),
                    nn.LayerNorm(hidden2),
                    nn.GELU(),
                    nn.Dropout(dropout2),
                )
                # Skip：残差跳跃投影，无 bias 避免额外偏置干扰 LayerNorm
                # 梯度可绕过 Block2 直接回传，缓解 text-general 边界的梯度消失
                self.skip = nn.Linear(hidden1, hidden2, bias=False)
                # 分类头
                self.head = nn.Linear(hidden2, num_classes)

            def forward(self, x):
                h1 = self.block1(x)
                # 残差融合：精炼特征 + 跳跃连接，共同送入分类头
                h2 = self.block2(h1) + self.skip(h1)
                return self.head(h2)

        self.model = _MLP().to(self.device)
        self.num_classes = num_classes
        total_params = sum(p.numel() for p in self.model.parameters())
        logger.info(
            f"RouterMLP 初始化完成 | 参数量: {total_params:,} | 设备: {self.device} | "
            f"架构: {input_dim}→{hidden1}→(residual)→{hidden2}→{num_classes}"
        )

    # ──────────────────────────────────────
    # 权重管理
    # ──────────────────────────────────────

    def save(self, path) -> None:
        """保存模型权重（含架构元数据，供 load 时精确重建）"""
        import torch
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                'state_dict': self.model.state_dict(),
                'input_dim': self.input_dim,
                'hidden1': self.hidden1,
                'hidden2': self.hidden2,
            },
            path,
        )

    def load(self, path) -> bool:
        import torch

        state = torch.load(path, map_location=self.device, weights_only=True)
        for name in ("input_dim", "hidden1", "hidden2"):
            if state[name] != getattr(self, name):
                raise ValueError(f"Router shape mismatch for {name}")
        self.model.load_state_dict(state["state_dict"], strict=True)
        self.model.eval()
        return True

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """
        返回各专家的路由概率分布

        Args:
            features: np.ndarray, shape (N, input_dim)，L2归一化后的hidden state

        Returns:
            probs: np.ndarray, shape (N, 4)，各专家概率（text/image/flowchart/general）
        """
        import torch
        import torch.nn.functional as F

        self.model.eval()
        with torch.no_grad():
            x = torch.tensor(features, dtype=torch.float32).to(self.device)
            logits = self.model(x)

            probs = F.softmax(logits, dim=-1).cpu().numpy()
        return probs
