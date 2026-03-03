import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from tqdm import tqdm

# 引用现有工具
from config import get_config
from tools.dataloader import Cic_2018_Dataset
from tools.center_crop import device
from tools.file_name_cic2018 import parse_cic_filename


from models.baselines_cic2018 import DNN_PSO, DCNN_BiLSTM, Hybrid_CNN_LSTM

def train_one_epoch(model, loader, criterion, optimizer, epoch, total_epochs):
    model.train()
    loop = tqdm(loader, desc=f"Training Epoch {epoch+1}/{total_epochs}", leave=False)
    for xb, yb in loop:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        out = model(xb)
        loss = criterion(out, yb)
        loss.backward()
        optimizer.step()
        loop.set_postfix(loss=loss.item())

def evaluate(model, loader):
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for xb, yb in tqdm(loader, desc="Evaluating", leave=False):
            xb, yb = xb.to(device), yb.to(device)
            out = model(xb)
            preds = out.argmax(dim=1)
            all_preds.append(preds.cpu())
            all_labels.append(yb.cpu())
    
    y_pred = torch.cat(all_preds).numpy()
    y_true = torch.cat(all_labels).numpy()
    
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
        'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
        'f1': f1_score(y_true, y_pred, average='weighted', zero_division=0)
    }

def main():
    cfg = get_config()

    if "cic2018" not in cfg.data_name:
        print(f"Warning: data_name in config is {cfg.data_name}, forcing to a CIC2018 file for demo.")
        cfg.data_name = "cic2018_02_14_2018" 

    print(f"🚀 Starting Baseline Training on CIC2018 | Data: {cfg.data_name} | Device: {device}")

    # 2. 准备数据 (仅加载一次，供所有模型复用)
    print("Loading Datasets...")

    train_ds = Cic_2018_Dataset(data_dir=cfg.data_dir, data_name=cfg.data_name, split='train')
    test_ds = Cic_2018_Dataset(data_dir=cfg.data_dir, data_name=cfg.data_name, split='test')
    
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False)
    
    num_classes = train_ds.num_classes
    input_channels = cfg.input_channels # 通常为 1
    
    print(f"Data Loaded. Classes: {num_classes}, Input Channels: {input_channels}")

    # 3. 定义要运行的 Baseline 模型列表
    # 字典格式：{ "显示名称": 模型类 }
    models_to_run = {
        "DNN-PSO": DNN_PSO,
        "DCNN-BiLSTM": DCNN_BiLSTM,
        "Hybrid CNN-LSTM": Hybrid_CNN_LSTM
    }

    # 4. 循环训练每个模型
    for model_name, model_class in models_to_run.items():
        print(f"\n{'='*20} Training Model: {model_name} {'='*20}")
        
        # 初始化模型
        model = model_class(input_channels=input_channels, num_classes=num_classes).to(device)
        
        # 定义优化器和损失函数
        optimizer = optim.Adam(model.parameters(), lr=cfg.lr) # 使用简单的Adam即可
        criterion = nn.CrossEntropyLoss()
        
        run_epochs = 100
        
        start_time = time.time()
        for epoch in range(run_epochs):
            train_one_epoch(model, train_loader, criterion, optimizer, epoch, run_epochs)

        total_time = time.time() - start_time
        
        # 最终测试集评估
        print(f"Evaluating {model_name} on Test Set...")
        metrics = evaluate(model, test_loader)
        
        # 5. 输出结果 (可直接复制到论文表格)
        print(f"\n📊 Results for {model_name}:")
        print(f"  Accuracy : {metrics['accuracy']*100:.2f}%")
        print(f"  Precision: {metrics['precision']*100:.2f}%")
        print(f"  Recall   : {metrics['recall']*100:.2f}%")
        print(f"  F1 Score : {metrics['f1']*100:.2f}%")
        print(f"  Time Cost: {total_time:.2f}s")
        print("-" * 60)

if __name__ == "__main__":
    main()