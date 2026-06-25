import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as T
import json
from pathlib import Path
import argparse

from models import CustomCNN, ResNet18Model, MobileNetV3Model, DenseNet121Model, EnsembleModel
from utils import get_device

CLASSES = ["baseball_field", "basketball_court", "football_field", "tennis_court"]
NUM_CLASSES = 4

def load_model(model_name, checkpoint_path, device):
    if model_name == 'custom_cnn':
        model = CustomCNN(num_classes=NUM_CLASSES)
    elif model_name == 'resnet18':
        model = ResNet18Model(num_classes=NUM_CLASSES)
    elif model_name == 'mobilenetv3':
        model = MobileNetV3Model(num_classes=NUM_CLASSES)
    elif model_name == 'densenet121':
        model = DenseNet121Model(num_classes=NUM_CLASSES)
    elif model_name == 'ensemble':
        model = EnsembleModel(num_classes=NUM_CLASSES)
        model.load_individual_checkpoints(
            'model/resnet18_best.pt',
            'model/mobilenetv3_best.pt',
            'model/densenet121_best.pt'
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")
    
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model = model.to(device)
    model.eval()
    return model

def predict(image_path, model_name, checkpoint_path):
    device = get_device()
    model = load_model(model_name, checkpoint_path, device)
    
    # Load and preprocess image
    if model_name == 'custom_cnn':
        transforms = T.Compose([
            T.Resize(256),
            T.CenterCrop(256),
            T.ToTensor(),
            T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
    else:
        transforms = T.Compose([
            T.Resize(256),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    image = Image.open(image_path).convert('RGB')
    tensor = transforms(image).unsqueeze(0).to(device)
    
    # Predict
    with torch.no_grad():
        logits = model(tensor)
        probs = F.softmax(logits, dim=1).squeeze().cpu().tolist()
    
    pred_idx = probs.index(max(probs))
    predicted_class = CLASSES[pred_idx]
    confidence = max(probs) * 100
    
    print(f"\nPrediction for {image_path}")
    print(f"{'='*50}")
    print(f"Predicted class: {predicted_class}")
    print(f"Confidence: {confidence:.2f}%")
    print(f"\nAll class probabilities:")
    for cls, prob in zip(CLASSES, probs):
        print(f"  {cls}: {prob*100:.2f}%")
    print(f"{'='*50}\n")
    
    return predicted_class, probs

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', type=str, required=True, help='Path to image file')
    parser.add_argument('--model', type=str, default='resnet18',
                        choices=['custom_cnn', 'resnet18', 'mobilenetv3', 'densenet121', 'ensemble'])
    parser.add_argument('--checkpoint', type=str, default=None, help='Path to checkpoint (default: model/<model>_best.pt)')
    args = parser.parse_args()
    
    if args.checkpoint is None:
        args.checkpoint = f"model/{args.model}_best.pt"
    
    predict(args.image, args.model, args.checkpoint)

if __name__ == "__main__":
    main()
