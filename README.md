#Breast Cancer Histology Segmentation & Automated TSR Assessment


##Executive Summary
This repository contains an end-to-end deep learning pipeline designed to automate the calculation of the **Tumor-Stroma Ratio (TSR)** in breast cancer histology slides. High stromal content in breast tumors is a known indicator of poor clinical prognosis, but manual visual estimation by pathologists suffers from high inter-observer variability. 

This project solves that by deploying a custom **Attention U-Net** to accurately segment complex histological structures and automatically compute reproducible TSR metrics, serving as a reliable computational pathology tool.



##Key Technical Highlights

* **Custom Architecture:** Engineered a modified Attention U-Net, integrating **Squeeze-and-Excitation (SE) blocks** to model channel interdependencies and utilizing **Mish activations** to improve gradient flow and prevent dead neurons in deep layers.
* **Overcoming Mode Collapse:** Implemented a custom **Hybrid Loss function** (Label-Smoothed Cross-Entropy + Dice Loss) with aggressive class weighting (up to 5x penalty) to force the network to learn rare, difficult classes like Necrosis rather than collapsing to majority classes.
* **Robust Preprocessing Pipeline:** Built a highly augmented, stain-invariant data pipeline using `Albumentations`. Applied elastic deformations, Cutout regularizations, and HSV shifts to ensure the model generalizes across different lab staining protocols.
* **Clinical Interpretability:** Beyond standard IoU metrics, the evaluation suite includes **Bland-Altman plots** for statistical TSR agreement, qualitative prediction strips, and **Entropy-based Uncertainty Maps** to show pathologists exactly where the model is unsure.

##Model Architecture

The core segmentation engine is built on PyTorch. After benchmarking standard models (DeepLabV3+, MAnet), a customized Attention U-Net was developed. Attention gates in the decoder skip connections allow the network to autonomously suppress background noise and highlight salient tumor boundaries without explicit spatial supervision.

##Dataset & Structure
The model was trained on the Breast Cancer Semantic Segmentation (BCSS) dataset, classifying pixels into 5 distinct categories: Background, Tumor, Stroma, Inflammatory, and Necrosis.

Data is cleanly split and managed using finalized dataframes (`train_final.csv` and `test_final.csv`) to ensure strict separation of training and evaluation cohorts, preventing data leakage during cross-validation.

##Tech Stack
* **Deep Learning Framework:** PyTorch, Segmentation Models PyTorch (SMP)
* **Computer Vision:** OpenCV, Albumentations
* **Experiment Management:** Hydra (for reproducible configuration management)
* **Data Manipulation & Analysis:** Pandas, NumPy, Scikit-learn
* **Visualization:** Matplotlib, Seaborn
