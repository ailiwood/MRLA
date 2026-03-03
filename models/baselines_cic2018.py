import torch
import torch.nn as nn

class DNN_PSO(nn.Module):
    """
    Ref: Alzughaibi, S., & El Khediri, S. (2023). 
    A cloud intrusion detection systems based on DNN using backpropagation and PSO...
    Applied Sciences.
    
    修正说明：
    CIC2018数据集经过DataLoader处理后的形状通常为 [Batch, 1, 78]。
    Flatten后形状为 [Batch, 78]。
    因此，全连接层的输入维度必须是 78，而不是通道数 1。
    """
    def __init__(self, input_channels, num_classes):
        super(DNN_PSO, self).__init__()
        

        self.input_dim = 78 
        
        self.flatten = nn.Flatten()
        
        self.net = nn.Sequential(
            nn.Linear(self.input_dim, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.2),
            
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        # x shape: [Batch, 1, 78] -> Flatten -> [Batch, 78]
        x = self.flatten(x) 
        return self.net(x)


class DCNN_BiLSTM(nn.Module):
    """
    Ref: Hnamte, V., & Hussain, J. (2023). 
    DCNNBiLSTM: An efficient hybrid deep learning-based intrusion detection system.
    Telematics and Informatics Reports.
    结构：1D-CNN layers -> Bi-LSTM -> Dense
    """
    def __init__(self, input_channels, num_classes):
        super(DCNN_BiLSTM, self).__init__()
        

        self.cnn = nn.Sequential(
            nn.Conv1d(input_channels, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.MaxPool1d(2),
            
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.MaxPool1d(2)
        )
        
        # Bi-LSTM 部分
        # 经过两层 MaxPool1d(2)，序列长度 78 -> 39 -> 19
        self.lstm = nn.LSTM(input_size=128, hidden_size=128, 
                            num_layers=1, batch_first=True, bidirectional=True)
        
        # 全连接层
        self.fc = nn.Sequential(
            nn.Linear(128 * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        # x: [Batch, Channel, Length]
        x = self.cnn(x)
        
        # LSTM 需要 [Batch, Seq_Len, Features]
        # x shape 变为 [Batch, 128, 19] -> permute -> [Batch, 19, 128]
        x = x.permute(0, 2, 1) 
        
        out, (hn, cn) = self.lstm(x)
        
        # 取最后一个时间步的输出
        out = out[:, -1, :] 
        
        out = self.fc(out)
        return out


class Hybrid_CNN_LSTM(nn.Module):
    """
    Ref: Bamber, S. S., et al. (2025). 
    A hybrid CNN-LSTM approach for intelligent cyber intrusion detection system.
    Computers & Security.
    结构：Parallel CNN or Stacked CNN -> LSTM -> Output
    """
    def __init__(self, input_channels, num_classes):
        super(Hybrid_CNN_LSTM, self).__init__()
        
        self.conv1 = nn.Sequential(
            nn.Conv1d(input_channels, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.MaxPool1d(2)
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.MaxPool1d(2)
        )
        
        # 经过两层 MaxPool，输入特征维度变为 128
        self.lstm = nn.LSTM(128, 100, batch_first=True)
        
        self.fc = nn.Linear(100, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        
        # Reshape for LSTM: [B, C, L] -> [B, L, C]
        x = x.permute(0, 2, 1)
        
        x, _ = self.lstm(x)
        
        # 取最后一个时间步
        x = x[:, -1, :]
        
        return self.fc(x)