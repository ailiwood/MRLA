import torch
import torch.nn as nn

class ResCAE_BiGRU(nn.Module):
    """
    Ref: [Ref_H] ResCAE-BiGRU Framework (2025)
    Simplified: 1D ResNet AutoEncoder style feature extractor + BiGRU classifier
    """
    def __init__(self, input_channels, num_classes):
        super(ResCAE_BiGRU, self).__init__()
        
        # Encoder (ResCAE part)
        # Input: (B, 1, Feature_Len) -> Feature_Len typically ~40-50 for UNSW
        self.conv1 = nn.Conv1d(input_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(32)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(64)
        
        # Residual connection simulation
        self.res_conv = nn.Conv1d(input_channels, 64, kernel_size=1)
        
        # BiGRU Part
        self.gru = nn.GRU(input_size=64, hidden_size=64, num_layers=2, 
                          batch_first=True, bidirectional=True)
        
        self.fc = nn.Sequential(
            nn.Linear(64 * 2, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        # x: (B, 1, L)
        residual = self.res_conv(x)
        
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        out = self.relu(out)
        
        # GRU input: (B, L, C)
        out = out.permute(0, 2, 1)
        
        # BiGRU
        out, _ = self.gru(out)
        
        # Mean Pooling
        out = torch.mean(out, dim=1)
        
        return self.fc(out)


class Transformer_CNN(nn.Module):
    """
    Ref: [Ref_I] Transformer-CNN Hybrid (2024)
    Structure: Transformer Encoder -> CNN Layers -> MLP
    """
    def __init__(self, input_channels, num_classes):
        super(Transformer_CNN, self).__init__()
        
        # Transformer Part
        # Assumes input x is (B, 1, L). We treat 'L' as sequence length, '1' as feature dim.
        # But usually Transformer expects (B, Seq, Feat).
        # We will embed the single channel to 64 dims.
        self.embedding = nn.Linear(1, 64)
        
        encoder_layer = nn.TransformerEncoderLayer(d_model=64, nhead=4, dim_feedforward=128, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        
        # CNN Part (1D)
        # Input to CNN will be (B, 64, L)
        self.cnn = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1) # Global Pool
        )
        
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        # x: (B, 1, L) -> permute to (B, L, 1) for embedding
        x = x.permute(0, 2, 1)
        x = self.embedding(x) # (B, L, 64)
        
        x = self.transformer(x) # (B, L, 64)
        
        # Permute for CNN: (B, 64, L)
        x = x.permute(0, 2, 1)
        
        x = self.cnn(x) # (B, 256, 1)
        x = x.squeeze(-1)
        
        return self.fc(x)


class DANets(nn.Module):
    """
    Ref: [Ref_G] Deep Abstract Networks (2024)
    Simulated using a Deep MLP with Residual Blocks (ResNet-MLP style)
    """
    def __init__(self, input_channels, num_classes):
        super(DANets, self).__init__()
        
        self.flatten = nn.Flatten()
        
        # We assume input dimension is around 40-50 for UNSW. 
        # But we will use a linear layer to project to hidden dim first.
        # Since we don't know exact input dim here, we use lazy linear or assume dynamic.
        # Let's assume input_dim is handled by first layer. 
        # Note: x is (B, 1, L). Flatten -> (B, L).
        # We define a block builder.
        
        self.input_proj = nn.LazyLinear(256)
        
        self.block1 = self._make_block(256)
        self.block2 = self._make_block(256)
        self.block3 = self._make_block(256)
        
        self.fc = nn.Linear(256, num_classes)

    def _make_block(self, dim):
        return nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.ReLU()
        )

    def forward(self, x):
        x = self.flatten(x)
        x = self.input_proj(x)
        
        # Residual Blocks
        x = x + self.block1(x)
        x = x + self.block2(x)
        x = x + self.block3(x)
        
        return self.fc(x)