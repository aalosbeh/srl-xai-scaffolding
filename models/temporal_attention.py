"""
Temporal Attention Network (TAN) for SRL Breakdown Detection.

Architecture:
  Stage 1: Dilated Causal Temporal Convolutions (TCN) with residual connections
  Stage 2: Multi-Head Self-Attention over the temporal axis
  Stage 3: Weighted Temporal Pooling + Classification Head

Author: Anas Alsobeh (anas.alsobeh@uvu.edu)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import List, Tuple, Optional


class CausalConv1d(nn.Module):
    """Causal convolution ensuring no information leakage from future."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int = 1,
    ):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            padding=self.padding, dilation=dilation
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with causal padding truncation.

        Args:
            x: Input tensor of shape (batch, channels, seq_len).

        Returns:
            Output tensor of shape (batch, channels, seq_len).
        """
        out = self.conv(x)
        if self.padding > 0:
            out = out[:, :, :-self.padding]
        return out


class TemporalConvBlock(nn.Module):
    """Residual temporal convolutional block with dilation."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.conv1 = CausalConv1d(
            in_channels, out_channels, kernel_size, dilation
        )
        self.conv2 = CausalConv1d(
            out_channels, out_channels, kernel_size, dilation
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()

        # Residual connection with 1x1 conv if channel dims differ
        self.residual = (
            nn.Conv1d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through residual temporal conv block.

        Args:
            x: Input tensor of shape (batch, channels, seq_len).

        Returns:
            Output tensor of shape (batch, out_channels, seq_len).
        """
        residual = self.residual(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.dropout(out)
        return self.relu(out + residual)


class MultiHeadTemporalAttention(nn.Module):
    """Multi-head self-attention over the temporal dimension."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        assert embed_dim % num_heads == 0, (
            f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"
        )
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(embed_dim)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Multi-head self-attention forward pass.

        Args:
            x: Input tensor of shape (batch, seq_len, embed_dim).
            mask: Optional attention mask of shape (batch, seq_len).

        Returns:
            Tuple of (output, attention_weights).
            output: (batch, seq_len, embed_dim).
            attention_weights: (batch, num_heads, seq_len, seq_len).
        """
        batch_size, seq_len, _ = x.shape
        residual = x

        # Project queries, keys, values
        q = self.q_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim)
        v = self.v_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim)

        # Transpose for attention: (batch, heads, seq_len, head_dim)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Scaled dot-product attention
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / self.scale

        if mask is not None:
            mask_expanded = mask.unsqueeze(1).unsqueeze(2)  # (batch, 1, 1, seq_len)
            attn_scores = attn_scores.masked_fill(mask_expanded == 0, float("-inf"))

        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        # Apply attention to values
        attn_output = torch.matmul(attn_weights, v)

        # Reshape and project output
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, seq_len, self.embed_dim
        )
        output = self.out_proj(attn_output)
        output = self.dropout(output)

        # Residual connection and layer norm
        output = self.layer_norm(output + residual)

        return output, attn_weights


class WeightedTemporalPooling(nn.Module):
    """Learnable weighted pooling over the temporal dimension."""

    def __init__(self, embed_dim: int):
        super().__init__()
        self.attention_fc = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.Tanh(),
            nn.Linear(embed_dim // 2, 1),
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Weighted temporal pooling.

        Args:
            x: Input tensor of shape (batch, seq_len, embed_dim).
            mask: Optional mask of shape (batch, seq_len).

        Returns:
            Pooled output of shape (batch, embed_dim).
        """
        # Compute attention weights for each time step
        weights = self.attention_fc(x).squeeze(-1)  # (batch, seq_len)

        if mask is not None:
            weights = weights.masked_fill(mask == 0, float("-inf"))

        weights = F.softmax(weights, dim=-1)  # (batch, seq_len)

        # Weighted sum
        pooled = torch.bmm(weights.unsqueeze(1), x).squeeze(1)  # (batch, embed_dim)
        return pooled


class TemporalAttentionNetwork(nn.Module):
    """Complete Temporal Attention Network for SRL breakdown detection.

    Architecture:
      1. Input projection: (batch, seq_len, n_features) -> (batch, hidden_dim, seq_len)
      2. Temporal Convolutional Blocks with dilations and residuals
      3. Multi-Head Self-Attention over the temporal axis
      4. Weighted Temporal Pooling
      5. Classification head with dropout and sigmoid outputs
    """

    def __init__(
        self,
        n_features: int = 15,
        tcn_channels: List[int] = None,
        tcn_kernel_sizes: List[int] = None,
        tcn_dilations: List[int] = None,
        attention_heads: int = 4,
        attention_dim: int = 64,
        fc_hidden_dim: int = 64,
        dropout: float = 0.3,
        n_classes: int = 5,
    ):
        super().__init__()

        if tcn_channels is None:
            tcn_channels = [64, 64]
        if tcn_kernel_sizes is None:
            tcn_kernel_sizes = [3, 5]
        if tcn_dilations is None:
            tcn_dilations = [1, 2]

        # Input projection
        self.input_proj = nn.Linear(n_features, tcn_channels[0])

        # Temporal Convolutional Blocks
        tcn_layers = []
        in_ch = tcn_channels[0]
        for out_ch, ks, dil in zip(tcn_channels, tcn_kernel_sizes, tcn_dilations):
            tcn_layers.append(
                TemporalConvBlock(in_ch, out_ch, ks, dil, dropout=dropout * 0.5)
            )
            in_ch = out_ch
        self.tcn = nn.Sequential(*tcn_layers)

        # Projection to attention dimension if needed
        self.pre_attention_proj = (
            nn.Linear(in_ch, attention_dim)
            if in_ch != attention_dim
            else nn.Identity()
        )

        # Multi-Head Self-Attention
        self.attention = MultiHeadTemporalAttention(
            attention_dim, attention_heads, dropout=dropout * 0.5
        )

        # Weighted Temporal Pooling
        self.pooling = WeightedTemporalPooling(attention_dim)

        # Classification Head
        self.classifier = nn.Sequential(
            nn.Linear(attention_dim, fc_hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fc_hidden_dim, n_classes),
        )

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through the complete TAN.

        Args:
            x: Input features of shape (batch, seq_len, n_features).
            mask: Optional padding mask of shape (batch, seq_len).

        Returns:
            Tuple of (logits, attention_weights).
            logits: (batch, n_classes) raw output before sigmoid.
            attention_weights: (batch, num_heads, seq_len, seq_len).
        """
        batch_size, seq_len, n_feat = x.shape

        # Input projection: (batch, seq_len, n_features) -> (batch, seq_len, hidden)
        h = self.input_proj(x)

        # TCN expects (batch, channels, seq_len)
        h = h.transpose(1, 2)
        h = self.tcn(h)
        h = h.transpose(1, 2)  # back to (batch, seq_len, channels)

        # Project to attention dim
        h = self.pre_attention_proj(h)

        # Multi-head self-attention
        h, attn_weights = self.attention(h, mask=mask)

        # Weighted temporal pooling
        pooled = self.pooling(h, mask=mask)

        # Classification
        logits = self.classifier(pooled)

        return logits, attn_weights

    def predict_proba(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predict breakdown probabilities (after sigmoid).

        Args:
            x: Input features of shape (batch, seq_len, n_features).
            mask: Optional padding mask.

        Returns:
            Probabilities of shape (batch, n_classes).
        """
        logits, _ = self.forward(x, mask)
        return torch.sigmoid(logits)
