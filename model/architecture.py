"""
CacheGuard CNN-LSTM model architecture.

Hybrid CNN-LSTM that:
  - Uses 1D CNN to extract local temporal patterns from HPC time-series
  - Uses LSTM to model longer-range temporal dependencies
  - Classifies into 7 classes (benign + 6 attack types)

Input:  [batch, seq_len=50, channels=8]
Output: [batch, num_classes=7]  — raw logits (use CrossEntropyLoss)
"""

import torch
import torch.nn as nn


class CacheGuard(nn.Module):
    def __init__(
        self,
        input_channels: int = 8,
        num_classes: int = 7,
        window_size: int = 50,
        cnn_filters: list = None,
        lstm_hidden: int = 128,
        lstm_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        if cnn_filters is None:
            cnn_filters = [64, 128, 256]

        # CNN feature extractor: 3 stages of Conv1D → BN → ReLU → Pool
        self.conv1 = nn.Sequential(
            nn.Conv1d(input_channels, cnn_filters[0], kernel_size=3, padding=1),
            nn.BatchNorm1d(cnn_filters[0]),
            nn.ReLU(),
            nn.MaxPool1d(2),          # seq_len: 50 → 25
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(cnn_filters[0], cnn_filters[1], kernel_size=3, padding=1),
            nn.BatchNorm1d(cnn_filters[1]),
            nn.ReLU(),
            nn.MaxPool1d(2),          # 25 → 12
        )
        self.conv3 = nn.Sequential(
            nn.Conv1d(cnn_filters[1], cnn_filters[2], kernel_size=3, padding=1),
            nn.BatchNorm1d(cnn_filters[2]),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(4),  # → 4 time steps (keeps some temporal structure for LSTM)
        )

        # LSTM temporal modeler
        self.lstm = nn.LSTM(
            input_size=cnn_filters[2],
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
            bidirectional=False,
        )

        # Classification head
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(lstm_hidden, num_classes),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, seq_len=50, channels=8]
        # Conv1D needs [batch, channels, seq_len]
        x = x.permute(0, 2, 1)

        x = self.conv1(x)   # [batch, 64,  25]
        x = self.conv2(x)   # [batch, 128, 12]
        x = self.conv3(x)   # [batch, 256,  4]

        # LSTM expects [batch, seq_len, features]
        x = x.permute(0, 2, 1)   # [batch, 4, 256]

        lstm_out, _ = self.lstm(x)        # [batch, 4, 128]
        x = lstm_out[:, -1, :]            # last time step: [batch, 128]

        return self.classifier(x)         # [batch, 7]


class EnsembleSentinel(nn.Module):
    """Ensemble of multiple CacheGuard models for improved robustness."""

    def __init__(self, models: list):
        super().__init__()
        self.models = nn.ModuleList(models)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = torch.stack([m(x) for m in self.models], dim=0)
        return logits.mean(dim=0)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = CacheGuard()
    dummy = torch.randn(32, 50, 8)
    out = model(dummy)
    print(f"Input:  {dummy.shape}")
    print(f"Output: {out.shape}")
    print(f"Parameters: {count_parameters(model):,}")
