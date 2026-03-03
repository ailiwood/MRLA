import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from tqdm import tqdm
from config import get_config
from tools.dataloader import UNSWNB15
from tools.center_crop import device
from models.baselines_unsw import ResCAE_BiGRU, Transformer_CNN, DANets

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
    

    if cfg.data_name != "unsw_nb15":
        print(f"Warning: forcing data_name to 'unsw_nb15'.")
        cfg.data_name = "unsw_nb15" 

    print(f"🚀 Starting Baseline Training on UNSW-NB15 | Data: {cfg.data_name} | Device: {device}")


    print("Loading UNSW-NB15 Datasets...")
    train_ds = UNSWNB15(split="train", device=device)
    test_ds = UNSWNB15(split="test", device=device)
    
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False)
    
    num_classes = train_ds.num_classes
    input_channels = cfg.input_channels # 1
    
    print(f"Data Loaded. Classes: {num_classes}, Input Channels: {input_channels}")

    # 定义模型列表
    models_to_run = {
        "ResCAE-BiGRU": ResCAE_BiGRU,
        "Transformer-CNN": Transformer_CNN,
        "DANets": DANets
    }

    for model_name, model_class in models_to_run.items():
        print(f"\n{'='*20} Training Model: {model_name} {'='*20}")
        
        model = model_class(input_channels=input_channels, num_classes=num_classes).to(device)
        
        # 使用 AdamW，学习率稍低因为 DANets 和 Transformer 比较敏感
        optimizer = optim.AdamW(model.parameters(), lr=5e-4) 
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