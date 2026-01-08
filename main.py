'''
Script runs the pipeline to predict the Tumor to Stroma Ratio from the Breast Cancer Segmentation Dataset by training 4 different models 
(Custom, UNet, DeepLab3Plus, MAnet) chosen by the user.
Dataset: https://www.kaggle.com/datasets/whats2000/breast-cancer-semantic-segmentation-bcss
'''
import torch
import hydra
from torch.utils.data import DataLoader
import segmentation_models_pytorch as smp
import torch.nn as nn
import matplotlib.pyplot as plt
from omegaconf import DictConfig
import os
from scripts.dataset import BCSSDataset, get_transforms
from scripts.models import BCSSModel
from scripts.train import train_epoch, validate_epoch
from scripts.figures import (generate_qualitative_strip, generate_bland_altman, generate_iou_boxplot, generate_confusion_matrix)

class HybridLoss(nn.Module):
    def __init__(self, weights, device):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)
        self.dice = smp.losses.DiceLoss(mode='multiclass', from_logits=True)
        
    def forward(self, logits, masks):
        loss_ce = self.ce(logits, masks)
        loss_dice = self.dice(logits, masks)
        return loss_ce + loss_dice

@hydra.main(config_path = 'config', config_name = 'config', version_base = '1.2') #Connects to the config.yaml file containing all the settings to run the script
def main(cfg: DictConfig):
    if torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')
    print(f'Using device: {device}')
    
    torch.manual_seed(42)
    frac = cfg.data.get('fraction', 0.1) #Sets what proportion of the dataset is to be used for training and validation

    #Finds training data
    training_data = BCSSDataset(data_dir = os.path.join(cfg.data.root_dir, 'train_512'),
                                mask_dir = os.path.join(cfg.data.root_dir, 'train_mask_512'),
                                transform = get_transforms(split = 'train'),
                                fraction = frac)
    #Finds validation data
    validation_data = BCSSDataset(data_dir = os.path.join(cfg.data.root_dir, 'val_512'),
                                  mask_dir = os.path.join(cfg.data.root_dir, 'val_mask_512'), 
                                  transform = get_transforms(split = 'val'),
                                  fraction = frac)
    #Loads training data
    training_dataloader = DataLoader(training_data,
                                     batch_size = cfg.train.batch_size,
                                     shuffle = True,
                                     num_workers = cfg.train.num_workers)
    #Loads validation data
    validation_dataloader = DataLoader(validation_data,
                                       batch_size = cfg.train.batch_size,
                                       shuffle = False,
                                       num_workers = cfg.train.num_workers)
    #Defines model to be used
    model = BCSSModel(arch = cfg.model.architecture,
                      encoder_name = cfg.model.backbone,
                      in_channels = 3,
                      out_classes = cfg.data.num_classes)
    model.to(device)
    class_weights = torch.tensor([0.1, 1.0, 2.0, 5.0, 5.0]).to(device) #Sets the weights for each class to be predicted
    criterion = HybridLoss(weights=class_weights, device=device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.train.learning_rate, weight_decay=1e-3)
    #Initialize Scheduler
    #If loss doesn't improve for 3 epochs, drop the LR
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode = 'min', factor = 0.5, patience = 2)

    bad_epoch_threshold = 1.4 
    print('Starting training with Hybrid Loss (CE + Dice)')
    
    best_loss = float('inf')
    training_history = []
    validation_history = []

    #Creates txt document to save training results
    with open('training_log.txt', 'w') as f:
        f.write('Epoch, Train Loss, Val Loss, Train Acc, Val Acc, Train IoU, Val IoU, Val TSR\n')
    
    #Epoch loop
    for epoch in range(cfg.train.epochs):
        print(f'\nEpoch {epoch+1}/{cfg.train.epochs}')

        #Calls function that calculates training metrics
        train_loss, train_acc, train_iou, _ = train_epoch(model, training_dataloader, criterion, optimizer, device)
        training_history.append(train_loss)
        
        #Calls function that calculates validation metrics
        val_loss, val_acc, val_iou, val_pred_tsr, val_real_tsr = validate_epoch(model, validation_dataloader, criterion, device)
        validation_history.append(val_loss)

        #Saves training results to document
        file_path = 'training_log.txt'
        with open(file_path, 'a') as file:
            file.write(f'Epoch {epoch+1}\n')
            file.write(f'Train: Loss={train_loss:.4f}, Acc={train_acc:.2%}, IoU={train_iou:.4f}\n')
            file.write(f'Val:   Loss={val_loss:.4f}, Acc={val_acc:.2%}, IoU={val_iou:.4f}, Pred TSR={val_pred_tsr:.4f}, Real TSR={val_real_tsr:.4f}\n')
            file.write('-' * 30 + '\n')
        current_lr = optimizer.param_groups[0]['lr']
        print(f'Train Loss: {train_loss:.4f} | Acc: {train_acc:.1%} | IoU: {train_iou:.4f} | LR: {current_lr:.2e}')
        print(f'Val   Loss: {val_loss:.4f} | Acc: {val_acc:.1%} | IoU: {val_iou:.4f} | Pred TSR: {val_pred_tsr:.4f} | Real TSR: {val_real_tsr:.4f}')

        #Saves best model based on improved validation loss
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(model.state_dict(), 'best_model.pth')
            print(f'New best model saved (Loss: {best_loss:.4f})')
        elif val_loss > (best_loss * bad_epoch_threshold):
            print(f'Bad Epoch (Loss spiked to {val_loss:.4f})')
            print(f'Reverting to previous best state')
            model.load_state_dict(torch.load('best_model.pth'))
        
        #Scheduler updates
        scheduler.step(val_loss)
    
    #Saves final model for testing
    final_path = os.path.join(os.getcwd(), 'final_model.pth')
    torch.save(model.state_dict(), final_path)
    print('Training complete. Saved final_model.pth')

    #Plots figures
    #Qualitative Strip
    generate_qualitative_strip(model, validation_dataloader, device)

    #=Bland-Altman
    generate_bland_altman(model, validation_dataloader, device)

    #IoU Box Plot
    generate_iou_boxplot(model, validation_dataloader, device)

    #Confusion Matrix
    generate_confusion_matrix(model, validation_dataloader, device)
    
    #Plots loss curves
    plt.figure(figsize=(10, 6))
    plt.plot(training_history, label='Training Loss')
    plt.plot(validation_history, label='Validation Loss')
    plt.title(f'Training Progress - {cfg.model.architecture}')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig('loss_curve.png')
    print('Training complete. Results saved')

if __name__ == '__main__':
    main()