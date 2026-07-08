# CSC3109 Machine Learning Group Project — Aerial Scene Recognition

## Project Overview
This project implements a 4-class image classification system for aerial scene recognition using deep learning. The system classifies aerial images into:
- **baseball_field**
- **basketball_court**
- **football_field**
- **tennis_court**

## Dataset Structure
```
data/
├── train/          # 2800 images (700 per class) - for training and internal validation
│   ├── baseball_field/
│   ├── basketball_court/
│   ├── football_field/
│   └── tennis_court/
└── val/            # 400 images (100 per class) - official test set (never used for tuning)
    ├── baseball_field/
    ├── basketball_court/
    ├── football_field/
    └── tennis_court/
```

**Important:** The official `data/val/` set is only used for final evaluation. During training, we use an 80/20 split from `data/train/` for internal validation to tune hyperparameters.

## Model Architectures

### 1. Custom CNN
- Built from scratch using PyTorch
- 4 convolutional blocks with BatchNorm and MaxPooling
- Fully connected head with Dropout
- Input size: 256×256
- Trained from scratch (no pretrained weights)

### 2. ResNet18
- Pretrained on ImageNet (transfer learning)
- Modified final FC layer for 4 classes
- Input size: 224×224
- Uses ImageNet normalization

### 3. MobileNetV3-Small
- Lightweight architecture optimized for mobile
- Pretrained on ImageNet
- Modified classifier head for 4 classes
- Input size: 224×224

### 4. Swin Transformer (Tiny)
- Vision Transformer architecture with hierarchical design
- Pretrained on ImageNet
- Modified head for 4 classes
- Input size: 224×224
- Uses shifted windowed attention for efficiency

### 5. Ensemble Model
- Combines ResNet18 + MobileNetV3 + Swin Transformer
- Stacking ensemble with trainable meta-learner
- Uses best checkpoints from individual models
- Frozen backbones with trainable meta-learner on concatenated softmax outputs

## Training Process Explained

### What happens during training?

1. **Data Loading:**
   - Images are loaded in batches (default: 32 images per batch)
   - Training set: 2240 images (80% of data/train)
   - Internal validation: 560 images (20% of data/train)
   - Each epoch processes 70 batches (2240 ÷ 32 = 70)

2. **Data Augmentation:**
   - Random resized crop (helps with scale invariance)
   - Random horizontal/vertical flip (helps with orientation)
   - Random rotation (±15 degrees)
   - Color jitter (brightness, contrast, saturation)
   - This makes the model robust to variations in the dataset

3. **Forward Pass:**
   - Batch of images passes through the network
   - Model outputs logits (raw scores) for each class
   - CrossEntropyLoss calculates error between predictions and true labels

4. **Backward Pass (Optimization):**
   - Gradients are computed via backpropagation
   - AdamW optimizer updates model weights
   - Learning rate decreases over time (cosine annealing)

5. **Validation:**
   - After each epoch, model is evaluated on internal validation set
   - Macro F1 score is calculated (averaged across all classes)
   - If F1 improves, checkpoint is saved

6. **Early Stopping:**
   - If validation F1 doesn't improve for 10 consecutive epochs
   - Training stops automatically to prevent overfitting
   - Best checkpoint is retained

### Why 50 epochs?
- Maximum allowed training time
- Early stopping will likely finish earlier
- Gives model enough time to converge
- Prevents wasting time if model stops improving

### Why 70 batches per epoch?
- Training set: 2240 images
- Batch size: 32 images
- Batches = 2240 ÷ 32 = 70

## Evaluation Metrics

After training, each model is evaluated on the official validation set:
- **Accuracy:** Overall correctness
- **Macro Precision:** Average precision across all classes
- **Macro Recall:** Average recall across all classes
- **Macro F1:** Harmonic mean of precision and recall (primary metric)
- **Confusion Matrix:** Shows which classes are confused with each other

## Project Structure
```
CSC3109_Project/
├── data/              # Dataset images
├── src/               # Source code
│   ├── dataset.py     # Data loading and splitting
│   ├── transforms.py  # Data augmentation
│   ├── models.py      # Model architectures
│   ├── train.py       # Training script
│   ├── evaluate.py    # Evaluation script
│   ├── predict.py     # Single image prediction
│   ├── utils.py       # Helper functions
│   └── check_dataset.py # Dataset verification
├── notebooks/         # Jupyter notebooks
│   └── 01_eda.ipynb   # Exploratory data analysis
├── model/             # Saved checkpoints
│   ├── classes.json   # Class labels
│   └── *_best.pt      # Best model weights
├── report/            # Report artifacts
│   ├── figures/       # Plots and visualizations
│   └── tables/        # Results tables
├── app/               # Streamlit deployment
│   └── app.py         # Web application
├── Dockerfile         # Container configuration
├── requirements.txt   # Python dependencies
└── README.md          # This file
```

## Setup

### Local Setup
```bash
# Create virtual environment
python3 -m venv .venv

# Activate (Mac/Linux)
source .venv/bin/activate
# Activate (Windows)
.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt

# Verify dataset
python src/check_dataset.py
```

### Google Colab Setup
```python
# Clone repository
!git clone https://github.com/Zaynereo/CSC3109_Project.git
%cd CSC3109_Project

# Install dependencies
!pip install -r requirements.txt

# Enable GPU (Runtime → Change runtime type → GPU)

# Verify dataset
!python src/check_dataset.py
```

## Training Commands

### Train individual models
```bash
# Custom CNN (from scratch)
python src/train.py --model custom_cnn --epochs 50 --batch_size 32

# Transfer learning models
python src/train.py --model resnet18 --epochs 50 --batch_size 32
python src/train.py --model mobilenetv3 --epochs 50 --batch_size 32
python src/train.py --model swin_t --epochs 50 --batch_size 32

# Ensemble (requires individual models trained first)
python src/train.py --model ensemble --epochs 50 --batch_size 32
```

### Training parameters
- `--model`: Model name (custom_cnn, resnet18, mobilenetv3, swin_t, ensemble)
- `--epochs`: Maximum epochs (default: 50)
- `--batch_size`: Batch size (default: 32)
- `--lr`: Learning rate (default: 0.001)
- `--num_workers`: Data loading workers (default: 4)

## Evaluation Commands

```bash
# Evaluate each model on official validation set
python src/evaluate.py --model custom_cnn
python src/evaluate.py --model resnet18
python src/evaluate.py --model mobilenetv3
python src/evaluate.py --model swin_t
python src/evaluate.py --model ensemble
```

Results are saved to `report/tables/results_table.csv` and confusion matrices to `report/figures/`.

## Prediction

```bash
# Predict on a single image
python src/predict.py --image path/to/image.jpg --model resnet18
```

## Deployment

### Using Streamlit
```bash
streamlit run app/app.py
```

### Using Docker
```bash
# Build image
docker build -t csc3109-aerial-classifier:1.0 .

# Run container
docker run -p 8501:8501 csc3109-aerial-classifier:1.0

# Access at http://localhost:8501
```

## Key Design Decisions

### Why PyTorch?
- Industry standard for research and production
- Flexible and debuggable
- Excellent GPU support (CUDA, MPS for Apple Silicon)

### Why transfer learning?
- Pretrained models have learned general features from ImageNet
- Faster convergence
- Better performance with limited data
- State-of-the-art results

### Why data augmentation?
- Aerial images have variations in lighting, rotation, scale
- Augmentation makes model robust to these variations
- Effectively increases dataset size
- Reduces overfitting

### Why macro F1 for early stopping?
- Balances precision and recall
- Treats all classes equally (important for balanced dataset)
- More robust than accuracy for imbalanced scenarios

## Troubleshooting

### MPS not available (Apple Silicon)
If training falls back to CPU:
```python
import torch
print(torch.backends.mps.is_available())  # Should be True
```
Ensure you're using PyTorch 2.0+ with MPS support.

### Out of memory errors
Reduce batch size:
```bash
python src/train.py --model resnet18 --batch_size 16
```

### Slow training
- Use GPU runtime in Colab
- Reduce num_workers if CPU-bound
- Check if MPS is being used on Apple Silicon

## Team Collaboration

This repository is on GitHub: https://github.com/Zaynereo/CSC3109_Project

To collaborate:
1. Clone the repository
2. Create a feature branch
3. Make changes
4. Push and create a pull request

## Submission Files

- **Report:** `report/report_draft.md` (convert to PDF)
- **Code:** Entire repository (zip excluding data/ and .venv/)
- **Model checkpoints:** `model/*.pt` files
