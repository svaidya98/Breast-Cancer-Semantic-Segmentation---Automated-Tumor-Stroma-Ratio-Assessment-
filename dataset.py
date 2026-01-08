'''
Loads and transforms the images for training and validation.
'''
import os
import numpy as np
import cv2
import torch 
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image

#Simplified segmentation map 
map_table = np.zeros(256, dtype=np.int64)

map_table[1] = 1  # Tumor -> Tumor
map_table[2] = 2  # Stroma -> Stroma
map_table[3] = 3  # Lymphocytes -> Inflammatory
map_table[4] = 4  # Necrosis -> Necrosis

class BCSSDataset(Dataset):
    def __init__(self, data_dir, mask_dir = None, transform = None, fraction = 1.0):
        self.data_dir = data_dir
        self.mask_dir = mask_dir
        self.transform = transform

        self.images = sorted(os.listdir(data_dir))

        #Initializes the dataset fraction
        if fraction < 1.0:
            subset_size = int(len(self.images) * fraction)
            subset_size = max(1, subset_size)
            self.images = self.images[:subset_size]
            print(f"Dataset subset active: Using {len(self.images)} images")

        if len(self.images) == 0:
            raise RuntimeError(f"No images found in {data_dir}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]
        img_path = os.path.join(self.data_dir, img_name)

        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.mask_dir is not None:
            mask_path = os.path.join(self.mask_dir, img_name)
            try:
                mask_pil = Image.open(mask_path)
                raw_mask = np.array(mask_pil)
            except Exception:
                raw_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            
            mask = map_table[raw_mask]
            
            if self.transform:
                augmented = self.transform(image=image, mask=mask)
                image = augmented['image']
                mask = augmented['mask']
            
            mask = mask.long()
            return image, mask, img_name
        
        else:
            #for final testing without masks
            if self.transform:
                augmented = self.transform(image=image)
                image = augmented['image']

        return image, img_name

def get_transforms(split="train"):
    """
    Returns the Albumentations pipeline for Training or Validation.
    """
    if split == "train":
        #Resizes the images during training at each epoch
        return A.Compose([
            A.Resize(512, 512),
            A.HorizontalFlip(p=0.7),
            A.VerticalFlip(p=0.7),
            A.Rotate(limit=180, p=0.8),
            A.Affine(scale=(0.9, 1.1), rotate=(-45, 45), p=0.5),
            A.ElasticTransform(alpha=1, sigma=50, p=0.4),

            A.GaussianBlur(blur_limit=(3, 7), p=0.3),
            A.GaussNoise(p=0.3),

            A.CoarseDropout(
                num_holes_range=(1, 8),       #Minimum 1 hole, Maximum 8 holes
                hole_height_range=(8, 32),    #Height between 8 and 32 pixels
                hole_width_range=(8, 32),     #Width between 8 and 32 pixels
                p=0.5),

            #Randomly change color to prevent overfitting to specific stains
            A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=0.7),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.7),
            
            #CLAHE: Enhances contrast
            A.CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=0.5),
            
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2()
        ])
    else:
        #Resize and normalize
        return A.Compose([
            A.Resize(256, 256),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2()
        ])
