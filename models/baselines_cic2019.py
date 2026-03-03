import torch
import torch.nn as nn

class LSTM_BA(nn.Module):
    """
    Ref: [Ref_D] LSTM with Bayes approximation (Simulated by Dropout/Ensemble layers)
    Simple but effective RNN structure.
    """
    def __init__(self, input_channels, num_classes):
        super(LSTM_BA, self).__init__()
        # Input shape: (Batch, 1, 78) -> (Batch, 78, 1) if we treat features as sequence
        # Or (Batch, 78) for dense. Here we use feature sequence.
        
        self.lstm = nn.LSTM(input_size=1, hidden_size=64, num_layers=2, 
                            batch_first=True, dropout=0.5)
        self.fc = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        # x: [Batch, 1, 78] -> [Batch, 78, 1]
        x = x.permute(0, 2, 1)
        
        out, _ = self.lstm(x)
        # Take last time step
        out = out[:, -1, :]
        return self.fc(out)

class RNN_GRU(nn.Module):
    """
    Ref: [Ref_E] Ramzan et al. (2023) - Sensors
    GRU based model for DDoS.
    """
    def __init__(self, input_channels, num_classes):
        super(RNN_GRU, self).__init__()
        
        self.gru = nn.GRU(input_size=1, hidden_size=128, num_layers=2, 
                          batch_first=True, bidirectional=True)
        
        self.fc = nn.Sequential(
            nn.Linear(128 * 2, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        # x: [Batch, 1, 78] -> [Batch, 78, 1]
        x = x.permute(0, 2, 1)
        
        out, _ = self.gru(x)
        # Global Average Pooling
        out = torch.mean(out, dim=1)
        return self.fc(out)

class CNN_ViT(nn.Module):
    """
    Ref: [Ref_F] (2024) Hybrid CNN + Vision Transformer (Simplified for 1D)
    CNN extracts local features, ViT encoder captures global dependencies.
    """
    def __init__(self, input_channels, num_classes):
        super(CNN_ViT, self).__init__()
        
        # CNN Feature Extractor
        self.cnn = nn.Sequential(
            nn.Conv1d(input_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(32),
            nn.MaxPool1d(2), # 78 -> 39
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.MaxPool1d(2)  # 39 -> 19
        )
        
        # Transformer Encoder (ViT part)
        encoder_layer = nn.TransformerEncoderLayer(d_model=64, nhead=4, dim_feedforward=128, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):
        # CNN: [Batch, 1, 78] -> [Batch, 64, 19]
        x = self.cnn(x)
        
        # Transformer expects [Batch, Seq, Feature], so permute
        # [Batch, 64, 19] -> [Batch, 19, 64]
        x = x.permute(0, 2, 1)
        
        x = self.transformer(x)
        
        # Back to [Batch, 64, 19] for pooling
        x = x.permute(0, 2, 1)
        
        x = self.gap(x).squeeze(-1)
        return self.fc(x)