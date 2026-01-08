import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import argparse
import seaborn as sns
from torch.utils.data import DataLoader
from tqdm import tqdm
from scripts.dataset import BCSSDataset, get_transforms
from scripts.models import BCSSModel

def calculate_batch_tsr(preds, class_index_tumor = 1, class_index_stroma = 2):
    """Calculates TSR based purely on Model Predictions"""
    tsr_values = []
    for i in range(preds.shape[0]):
        tumor_count = (preds[i] == class_index_tumor).sum().item()
        stroma_count = (preds[i] == class_index_stroma).sum().item()
        total = tumor_count + stroma_count
        
        if total > 0:
            tsr_values.append(tumor_count / total)
        else:
            tsr_values.append(0.0)
    return tsr_values

def save_uncertainty_plot(image_tensor, pred_tensor, logits_tensor, name, save_dir):
    img = image_tensor[0].cpu().numpy().transpose(1, 2, 0)
    img = np.clip((img * 0.229) + 0.485, 0, 1)
    pred = pred_tensor[0].cpu().numpy()
    
    #Uncertainty calculation
    probs = torch.softmax(logits_tensor, dim = 1)
    log_probs = torch.log(probs + 1e-6)
    entropy = -(probs * log_probs).sum(dim=1).squeeze(0).cpu().numpy()
    
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1); plt.imshow(img); plt.title(f'Original: {name}'); plt.axis('off')
    plt.subplot(1, 3, 2); plt.imshow(pred, cmap = 'jet', vmin = 0, vmax = 4, interpolation = 'nearest'); plt.title('Prediction'); plt.axis('off')
    plt.subplot(1, 3, 3); plt.imshow(entropy,
                                     cmap = 'inferno',
                                     vmin = 0,
                                     vmax= 1.6); plt.title('Uncertainty (Entropy)'); plt.axis('off'); plt.colorbar(fraction = 0.046, pad = 0.04)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'uncertainty_{name}.png'))
    plt.close()

def plot_prediction_histogram(pred_tsr, save_dir):
    plt.figure(figsize = (10, 6))
    sns.histplot(pred_tsr, color = 'orange', label = 'AI Model Predictions', kde = True, bins = 20, alpha = 0.6)
    
    plt.title('Predicted Tumor Burden Distribution', fontsize = 14, fontweight = 'bold')
    plt.xlabel('Tumor-Stroma Ratio (TSR)', fontsize = 12)
    plt.ylabel('Number of Patients', fontsize = 12)
    plt.legend()
    plt.xlim(0, 1)
    
    plt.savefig(os.path.join(save_dir, 'figure_pred_histogram.png'), dpi = 300)
    plt.close()
    print(f'Saved Prediction Histogram')

def run_inference(model_path, data_dir, output_dir, arch, backbone):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(output_dir, exist_ok=True)

    test_data_dir = os.path.join(data_dir, 'test') 
    print(f'Loading Test Data from: {test_data_dir}')
    
    test_dataset = BCSSDataset(
        data_dir = test_data_dir, 
        mask_dir = None,
        transform = get_transforms(split = 'val')
    )
    test_loader = DataLoader(test_dataset, batch_size = 1, shuffle = False)
    print(f'Found {len(test_dataset)} test images')

    print(f'Loading model from {model_path}')
    model = BCSSModel(arch = arch, encoder_name = backbone, in_channels = 3, out_classes = 5)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    all_pred_tsr = []
    
    results_file_path = os.path.join(output_dir, 'tsr_predictions.csv')
    print('Running predictions')
    
    with open(results_file_path, 'w') as f:
        f.write('Image_ID,Pred_TSR\n')
        
        with torch.no_grad():
            for i, (images, image_name) in enumerate(tqdm(test_loader)):
                images = images.to(device)

                logits = model(images)
                preds = torch.argmax(logits, dim=1) 

                batch_pred_tsr = calculate_batch_tsr(preds)
                all_pred_tsr.extend(batch_pred_tsr)

                if isinstance(image_name, tuple) or isinstance(image_name, list):
                    image_name = image_name[0]

                f.write(f'{image_name},{batch_pred_tsr[0]:.4f}\n')

                if i < 15:
                    save_uncertainty_plot(images, preds, logits, image_name, output_dir)

    plot_prediction_histogram(all_pred_tsr, output_dir)
    print(f'Predictions saved to {output_dir}')

if __name__ == '__main__':

    # model_path = 'C:\Users\siddh\Breast Cancer Segmentation\final_model.pth'
    # data_dir = 'C:\Users\siddh\Breast Cancer Segmentation\data'
    # output_dir = 'C:\Users\siddh\Breast Cancer Segmentation\test_results'

    # run_inference(
    #     model_path = model_path,
    #     data_dir = data_dir,
    #     output_dir = output_dir,
    #     arch = 'Custom',
    #     backbone = 'resnet34')
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, required=True, help='Path to .pth model file')
    parser.add_argument('--data_dir', type=str, required=True, help='Root directory containing "test" folder')
    parser.add_argument('--output_dir', type=str, default='./inference_results', help='Where to save results')
    parser.add_argument('--arch', type=str, default='Custom', help='Model architecture (Custom, Unet, etc.)')
    parser.add_argument('--backbone', type=str, default='resnet34', help='Encoder backbone')
    
    args = parser.parse_args()

    run_inference(
        model_path=args.model_path,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        arch=args.arch,
        backbone=args.backbone
    )
