import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from tqdm import tqdm
from config import get_config
from tools.dataloader import Cic_2019_dataset
from tools.center_crop import device
from models.baselines_cic2019 import LSTM_BA, RNN_GRU, CNN_ViT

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
    

    if "cic2019" not in cfg.data_name:
        print(f"Warning: forcing data_name to 'cic2019_LDAP' for demo.")
        cfg.data_name = "cic2019_LDAP" 

    print(f"🚀 Starting Baseline Training on CIC2019 | Data: {cfg.data_name} | Device: {device}")

    # 加载数据
    print("Loading CIC2019 Datasets (may take a while)...")
    train_ds = Cic_2019_dataset(data_dir=cfg.data_dir, data_name=cfg.data_name, split="train", device=device)
    test_ds = Cic_2019_dataset(data_dir=cfg.data_dir, data_name=cfg.data_name, split="test", device=device)
    
    # 调大 batch_size 加速，因为 2019 数据量大
    train_loader = DataLoader(train_ds, batch_size=1024, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=1024, shuffle=False)
    
    num_classes = train_ds.num_classes
    input_channels = cfg.input_channels # 1
    
    print(f"Data Loaded. Classes: {num_classes}, Input Channels: {input_channels}")

    # 定义模型列表
    models_to_run = {
        "LSTM-BA": LSTM_BA,
        "RNN-GRU": RNN_GRU,
    }

    for model_name, model_class in models_to_run.items():
        print(f"\n{'='*20} Training Model: {model_name} {'='*20}")
        
        model = model_class(input_channels=input_channels, num_classes=num_classes).to(device)
        
        optimizer = optim.AdamW(model.parameters(), lr=1e-3) # 稍微调大一点LR
        criterion = nn.CrossEntropyLoss()
        
        run_epochs = 100
        
        start_time = time.time()
        for epoch in range(run_epochs):
            train_one_epoch(model, train_loader, criterion, optimizer, epoch, run_epochs)

        total_time = time.time() - start_time
        
        print(f"Evaluating {model_name} on Test Set...")
        metrics = evaluate(model, test_loader)
        
        print(f"\n📊 Results for {model_name}:")
        print(f"  Accuracy : {metrics['accuracy']*100:.2f}%")
        print(f"  Precision: {metrics['precision']*100:.2f}%")
        print(f"  Recall   : {metrics['recall']*100:.2f}%")
        print(f"  F1 Score : {metrics['f1']*100:.2f}%")
        print(f"  Time Cost: {total_time:.2f}s")
        print("-" * 60)

if __name__ == "__main__":
    main()