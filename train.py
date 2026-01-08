'''
Defines a training epoch and validation epoch and calls the metric functions.
'''
import torch
import tqdm
from scripts.utils import calculate_accuracy, calculate_iou, calculate_tsr_metrics

def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    running_acc = 0.0
    running_iou = 0.0
    
    for data in tqdm.tqdm(dataloader, desc = 'Training'):
        images, masks, _ = data
        images = images.to(device)
        masks = masks.to(device)
        
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, masks)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        running_loss += loss.item()
        running_acc += calculate_accuracy(logits, masks)
        running_iou += calculate_iou(logits, masks, num_classes = 5)

    avg_loss = running_loss / len(dataloader)
    avg_acc = running_acc / len(dataloader)
    avg_iou = running_iou / len(dataloader)
    
    return avg_loss, avg_acc, avg_iou, 0.0 

def validate_epoch(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    running_acc = 0.0
    running_iou = 0.0
    running_pred_tsr = 0.0
    running_real_tsr = 0.0
    
    with torch.no_grad():
        for data in tqdm.tqdm(dataloader, desc = 'Validation'):
            images, masks, _ = data
            images = images.to(device)
            masks = masks.to(device)
            
            logits = model(images)
            loss = criterion(logits, masks)
            
            preds = torch.argmax(logits, dim=1)
            
            running_loss += loss.item()
            running_acc += calculate_accuracy(logits, masks)
            running_iou += calculate_iou(logits, masks, num_classes=5)
            
            pred_tsr, real_tsr = calculate_tsr_metrics(logits, masks)
            running_pred_tsr += pred_tsr
            running_real_tsr += real_tsr
            
    avg_loss = running_loss / len(dataloader)
    avg_acc = running_acc / len(dataloader)
    avg_iou = running_iou / len(dataloader)
    avg_pred_tsr = running_pred_tsr / len(dataloader)
    avg_real_tsr = running_real_tsr / len(dataloader)
    
    return avg_loss, avg_acc, avg_iou, avg_pred_tsr, avg_real_tsr