'''
Script handling the data extraction and plotting for figures.
'''
#https://rowannicholls.github.io/python/statistics/agreement/bland_altman.html

import torch
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import statsmodels.api as sm
from tqdm import tqdm
from sklearn.metrics import confusion_matrix, roc_curve, auc
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

#Helper functions taht extract data for plotting functions
def get_iou_score(pred_mask, gt_mask, target_class = 1):
    """Calculates IoU for a single image for a specific class."""
    pred_inds = (pred_mask == target_class)
    target_inds = (gt_mask == target_class)
    intersection = (pred_inds & target_inds).sum().item()
    union = (pred_inds | target_inds).sum().item()
    return intersection / union if union > 0 else 0.0

def create_difference_map(gt_mask, pred_mask, target_class = 1):
    """Creates RGB map: Green=Hit, Cyan=FP, Magenta=FN"""
    H, W = gt_mask.shape
    diff_map = np.ones((H, W, 3), dtype=np.uint8) * 255
    
    gt_is_target = (gt_mask == target_class)
    pred_is_target = (pred_mask == target_class)

    diff_map[gt_is_target & pred_is_target] = [0, 200, 0]    #True Positive
    diff_map[(~gt_is_target) & pred_is_target] = [0, 200, 255] #False Positive
    diff_map[gt_is_target & (~pred_is_target)] = [255, 0, 255] #False Negative
    return diff_map


#Quantative Strip
def generate_qualitative_strip(model, dataloader, device, save_path = 'research_figure_1.png'):
    """Scans dataset for Best/Median/Worst examples and plots them."""
    print(f'Generating Qualitative Strip')
    model.eval()
    results = []
    
    with torch.no_grad():
        for images, masks, _ in tqdm(dataloader, desc = 'Scanning for Examples'):
            images = images.to(device)
            logits = model(images)
            preds = torch.argmax(logits, dim=1)
            
            for i in range(images.shape[0]):
                curr_mask = masks[i].cpu().numpy()
                curr_pred = preds[i].cpu().numpy()

                #Identify images with tumor
                if (curr_mask == 1).sum() < 100: continue
                
                score = get_iou_score(curr_pred, curr_mask, target_class = 1)
                
                #Un-normalize image
                curr_img = images[i].permute(1, 2, 0).cpu().numpy()
                curr_img = np.clip((curr_img * 0.229) + 0.485, 0, 1)
                
                results.append({'iou': score, 'image': curr_img, 'mask': curr_mask, 'pred': curr_pred})
    
    results.sort(key = lambda x: x['iou'])
    if len(results) < 3: return

    samples = [
    {**results[-1], 'title': f"Best Case (IoU: {results[-1]['iou']:.2f})"},
    {**results[len(results)//2], 'title': f"Median Case (IoU: {results[len(results)//2]['iou']:.2f})"},
    {**results[0], 'title': f"Worst Case (IoU: {results[0]['iou']:.2f})"}
]

    rows, cols = 4, 3
    fig, axes = plt.subplots(rows, cols, figsize = (12, 16), constrained_layout=True)
    cmap = ListedColormap(['black', 'red', 'limegreen', 'blue', 'gold'])
    row_labels = ['Original H&E', 'Ground Truth', 'Prediction', 'Difference Map\n(Tumor)']

    for i, sample in enumerate(samples):
        axes[0, i].imshow(sample['image'])
        axes[0, i].set_title(sample['title'], fontsize = 14)
        if i == 0: axes[0, i].set_ylabel(row_labels[0], fontsize = 14, fontweight = 'bold')

        axes[1, i].imshow(sample['mask'], cmap = cmap, vmin = 0, vmax = 4, interpolation = 'nearest')
        if i == 0: axes[1, i].set_ylabel(row_labels[1], fontsize = 14, fontweight = 'bold')

        axes[2, i].imshow(sample['pred'], cmap = cmap, vmin = 0, vmax = 4, interpolation = 'nearest')
        if i == 0: axes[2, i].set_ylabel(row_labels[2], fontsize = 14, fontweight = 'bold')

        axes[3, i].imshow(create_difference_map(sample['mask'], sample['pred']))
        if i == 0: axes[3, i].set_ylabel(row_labels[3], fontsize = 14, fontweight = 'bold')

    legend_elements = [
        Patch(facecolor = [0, 0.78, 0], label = 'True Positive'),
        Patch(facecolor = [0, 0.78, 1], label = 'False Positive'),
        Patch(facecolor = [1, 0, 1], label = 'False Negative'),
    ]
    axes[3, 0].legend(handles = legend_elements, loc = 'lower right', fontsize = 8)

    for ax in axes.flat: ax.set_xticks([]); ax.set_yticks([])
    plt.savefig(save_path, dpi = 300, bbox_inches = 'tight')
    plt.close()


#Bland Altman plot
def generate_bland_altman(model, dataloader, device, save_path = 'figure2_bland_altman.png'):
    """Collects TSR data and plots Bland-Altman."""
    print(f'Generating Bland Altman plot')
    model.eval()
    real_tsr, pred_tsr = [], []

    with torch.no_grad():
        for images, masks, _ in tqdm(dataloader, desc = 'Collecting TSR Data'):
            images, masks = images.to(device), masks.to(device)
            preds = torch.argmax(model(images), dim = 1)
            
            for i in range(len(images)):
                #Calculate real tsr
                t_r, s_r = (masks[i] == 1).sum().item(), (masks[i] == 2).sum().item()
                real_tsr.append(t_r / (t_r + s_r) if (t_r + s_r) > 0 else 0.0)
                
                #Calculate predicted tsr
                t_p, s_p = (preds[i] == 1).sum().item(), (preds[i] == 2).sum().item()
                pred_tsr.append(t_p / (t_p + s_p) if (t_p + s_p) > 0 else 0.0)

    f, ax = plt.subplots(1, figsize = (8, 5))
    sm.graphics.mean_diff_plot(np.array(real_tsr), np.array(pred_tsr), ax = ax, scatter_kwds = {'alpha': 0.5, 's': 25})
    plt.title('Bland-Altman Plot: Automated vs. Manual TSR')
    plt.xlabel('Mean TSR ((Pred + Real) / 2)')
    plt.ylabel('Difference (Pred - Real)')
    plt.tight_layout()
    plt.savefig(save_path, dpi = 300)
    plt.close()

#IoU Box plot
def generate_iou_boxplot(model, dataloader, device, save_path = 'figure3_boxplot.png'):
    """Collects IoU per class and plots Box+Strip plot."""
    print(f'Generating IoU Box Plot')
    model.eval()
    class_map = {1: 'Tumor', 2: 'Stroma', 3: 'Inflammatory', 4: 'Necrosis'}
    data_list = []

    with torch.no_grad():
        for images, masks, _ in tqdm(dataloader, desc = 'Collecting IoU Data'):
            images, masks = images.to(device), masks.to(device)
            preds = torch.argmax(model(images), dim = 1)
            
            for i in range(len(images)):
                c_mask, c_pred = masks[i].cpu().numpy(), preds[i].cpu().numpy()
                for idx, name in class_map.items():
                    if (c_mask == idx).sum() == 0: continue
                    
                    inter = ((c_pred == idx) & (c_mask == idx)).sum()
                    union = ((c_pred == idx) | (c_mask == idx)).sum()
                    score = inter / union if union > 0 else 0.0
                    data_list.append({'IoU Score': score, 'Tissue Type': name})

    # --- Plotting ---
    df = pd.DataFrame(data_list)
    plt.figure(figsize = (10, 6))
    sns.set_style('whitegrid')
    
    ax = sns.boxplot(x = 'Tissue Type',
                     y = 'IoU Score',
                     data = df,
                     palette = 'Set2',
                     linewidth = 1.5,
                     fliersize = 0)
    sns.stripplot(x = 'Tissue Type',
                  y = 'IoU Score',
                  data = df,
                  color = 'black', 
                  size = 3, 
                  alpha = 0.3, 
                  jitter = True)

    counts = df['Tissue Type'].value_counts()
    for i, name in enumerate(class_map.values()):
        if name in counts:
            ax.text(i, -0.12, f'n={counts[name]}', ha = 'center', fontsize = 10, color = 'gray')

    plt.title('Validation IoU Distribution per Tissue Type', fontweight = 'bold')
    plt.ylim(-0.05, 1.05)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


#Confusion Matrix
def generate_confusion_matrix(model, dataloader, device, save_path = 'figure4_confusion_matrix.png'):
    """Accumulates pixel-wise predictions and plots normalized Matrix."""
    print(f'Generating Confusion Matrix')
    model.eval()
    cm = np.zeros((5, 5), dtype=np.int64)

    with torch.no_grad():
        for images, masks, _ in tqdm(dataloader, desc = 'Accumulating Matrix'):
            images, masks = images.to(device), masks.to(device)
            preds = torch.argmax(model(images), dim=1)
            
            y_true = masks.view(-1).cpu().numpy()
            y_pred = preds.view(-1).cpu().numpy()
            cm += confusion_matrix(y_true, y_pred, labels = np.arange(5))

    cm_norm = cm.astype('float') / (cm.sum(axis = 1, keepdims = True) + 1e-7)
    names = ['Background', 'Tumor', 'Stroma', 'Inflam', 'Necrosis']
    
    plt.figure(figsize = (10, 8))
    sns.set(font_scale = 1.2)
    sns.heatmap(cm_norm, annot = True, fmt = '.1%', cmap = 'Blues', xticklabels = names, yticklabels = names)
    plt.title('Pixel-Wise Confusion Matrix (Recall)', fontweight = 'bold')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(save_path, dpi = 300)
    plt.close()


