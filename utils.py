'''
Script calculates accuracy, average IoU and TSR. 
'''

import torch
import matplotlib.pyplot as plt
import numpy as np

def calculate_accuracy(logits, masks):
    """
    logits: (Batch_Size, 5, H, W) - Raw model output
    masks: (Batch_Size, H, W) - Ground truth labels
    """
    #Convert Logits to Predictions (Get the Class ID with highest score)
    preds = torch.argmax(logits, dim = 1)
    
    #Compare with Ground Truth
    correct_pixels = (preds == masks).sum().item()
    total_pixels = torch.numel(masks)
    
    #Return percentage
    return correct_pixels / total_pixels


def calculate_iou(logits, masks, num_classes=5):
    """
    Calculates the Intersection over Union (IoU) for each class and calculates average IoU.
    """
    #Convert Logits to Class Indices
    preds = torch.argmax(logits, dim = 1)
    
    iou_per_class = []
    
    #Calculate individual class score
    for cls in range(num_classes):
        pred_inds = (preds == cls)
        target_inds = (masks == cls)

        intersection = (pred_inds & target_inds).sum().item()
        union = (pred_inds | target_inds).sum().item()

        if union == 0:
            continue
        else:
            iou_per_class.append(intersection / union)

    if len(iou_per_class) == 0:
        return 0.0
    return sum(iou_per_class) / len(iou_per_class)

def calculate_tsr_metrics(logits, masks):
    preds = torch.argmax(logits, dim = 1)

    def get_batch_tsr(batch_masks):
        tsr_scores = []
        for i in range(batch_masks.shape[0]):
            tumor = (batch_masks[i] == 1).sum().item()
            stroma = (batch_masks[i] == 2).sum().item()
            total = tumor + stroma
            
            if total == 0:
                tsr_scores.append(0.0)
            else:
                tsr_scores.append(tumor / total)
        
        if len(tsr_scores) == 0: 
            return 0.0
        return sum(tsr_scores) / len(tsr_scores)

    pred_tsr = get_batch_tsr(preds)
    real_tsr = get_batch_tsr(masks)
    
    return pred_tsr, real_tsr