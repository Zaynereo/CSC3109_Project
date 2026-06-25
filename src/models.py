import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import ResNet18_Weights, MobileNet_V3_Small_Weights, DenseNet121_Weights

class CustomCNN(nn.Module):
    """Custom CNN from scratch with 3+ conv blocks, BatchNorm, MaxPool, Dropout, FC head"""
    def __init__(self, num_classes=4):
        super(CustomCNN, self).__init__()
        
        # Conv Block 1
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        
        # Conv Block 2
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        
        # Conv Block 3
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        
        # Conv Block 4
        self.conv4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        
        # Adaptive pooling to handle different input sizes
        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))
        
        # FC head with dropout
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.adaptive_pool(x)
        x = self.fc(x)
        return x

class ResNet18Model(nn.Module):
    """ResNet18 with pretrained weights"""
    def __init__(self, num_classes=4):
        super(ResNet18Model, self).__init__()
        self.backbone = models.resnet18(weights=ResNet18_Weights.DEFAULT)
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(num_features, num_classes)
    
    def forward(self, x):
        return self.backbone(x)

class MobileNetV3Model(nn.Module):
    """MobileNetV3-Small with pretrained weights"""
    def __init__(self, num_classes=4):
        super(MobileNetV3Model, self).__init__()
        self.backbone = models.mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
        num_features = self.backbone.classifier[0].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Linear(num_features, 1024),
            nn.Hardswish(),
            nn.Dropout(0.2),
            nn.Linear(1024, num_classes)
        )
    
    def forward(self, x):
        return self.backbone(x)

class DenseNet121Model(nn.Module):
    """DenseNet121 with pretrained weights"""
    def __init__(self, num_classes=4):
        super(DenseNet121Model, self).__init__()
        self.backbone = models.densenet121(weights=DenseNet121_Weights.DEFAULT)
        num_features = self.backbone.classifier.in_features
        self.backbone.classifier = nn.Linear(num_features, num_classes)
    
    def forward(self, x):
        return self.backbone(x)

class EnsembleModel(nn.Module):
    """Ensemble of ResNet18 + MobileNetV3 + DenseNet121 averaging softmax outputs"""
    def __init__(self, num_classes=4):
        super(EnsembleModel, self).__init__()
        self.resnet18 = ResNet18Model(num_classes)
        self.mobilenetv3 = MobileNetV3Model(num_classes)
        self.densenet121 = DenseNet121Model(num_classes)
        self.num_classes = num_classes
    
    def forward(self, x):
        with torch.no_grad():
            logits1 = self.resnet18(x)
            logits2 = self.mobilenetv3(x)
            logits3 = self.densenet121(x)
        
        # Average softmax outputs
        probs1 = torch.softmax(logits1, dim=1)
        probs2 = torch.softmax(logits2, dim=1)
        probs3 = torch.softmax(logits3, dim=1)
        
        avg_probs = (probs1 + probs2 + probs3) / 3.0
        return torch.log(avg_probs + 1e-8)  # Return log probs for consistency
    
    def load_individual_checkpoints(self, resnet_path, mobilenet_path, densenet_path):
        """Load pretrained checkpoints for individual models"""
        self.resnet18.load_state_dict(torch.load(resnet_path, map_location='cpu'))
        self.mobilenetv3.load_state_dict(torch.load(mobilenet_path, map_location='cpu'))
        self.densenet121.load_state_dict(torch.load(densenet_path, map_location='cpu'))
        # Freeze individual models
        for param in self.resnet18.parameters():
            param.requires_grad = False
        for param in self.mobilenetv3.parameters():
            param.requires_grad = False
        for param in self.densenet121.parameters():
            param.requires_grad = False
