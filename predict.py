"""
Predict flower name from an image along with the probability of that name

Example usage:
    python predict.py flowers/test/1/image_06743.jpg checkpoint.pth
    python predict.py flowers/test/1/image_06743.jpg checkpoint.pth --top_k 3
    python predict.py flowers/test/1/image_06743.jpg checkpoint.pth --category_names cat_to_name.json --gpu
"""

import argparse
import torch
from torch import nn
from torchvision import models
import numpy as np
from PIL import Image
import json


def get_input_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Predict flower name from an image')
    
    # Required arguments
    parser.add_argument('image_path', type=str,
                       help='Path to the input image')
    parser.add_argument('checkpoint', type=str,
                       help='Path to the model checkpoint')
    
    # Optional arguments
    parser.add_argument('--top_k', type=int, default=5,
                       help='Return top K most likely classes (default: 5)')
    parser.add_argument('--category_names', type=str, default=None,
                       help='Path to JSON file mapping categories to real names')
    parser.add_argument('--gpu', action='store_true',
                       help='Use GPU for inference if available')
    
    return parser.parse_args()


def load_checkpoint(filepath):
    """Load a checkpoint and rebuild the model"""
    checkpoint = torch.load(filepath, map_location='cpu')
    
    arch = checkpoint['arch']
    hidden_units = checkpoint['hidden_units']
    dropout = checkpoint.get('dropout', 0.3)
    
    # Build model architecture
    if arch == 'resnet50':
        model = models.resnet50(pretrained=True)
        input_size = model.fc.in_features
        
        model.fc = nn.Sequential(
            nn.Linear(input_size, hidden_units),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.BatchNorm1d(hidden_units),
            nn.Linear(hidden_units, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.BatchNorm1d(512),
            nn.Linear(512, 102),
            nn.LogSoftmax(dim=1)
        )
        
    elif arch == 'vgg16':
        model = models.vgg16(pretrained=True)
        input_size = 25088
        
        for param in model.parameters():
            param.requires_grad = False
        
        classifier = nn.Sequential(
            nn.Linear(input_size, hidden_units),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.BatchNorm1d(hidden_units),
            nn.Linear(hidden_units, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.BatchNorm1d(512),
            nn.Linear(512, 102),
            nn.LogSoftmax(dim=1)
        )
        
        model.classifier = classifier
    
    elif arch == 'vgg13':
        model = models.vgg13(pretrained=True)
        input_size = 25088
        
        for param in model.parameters():
            param.requires_grad = False
        
        classifier = nn.Sequential(
            nn.Linear(input_size, hidden_units),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.BatchNorm1d(hidden_units),
            nn.Linear(hidden_units, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.BatchNorm1d(512),
            nn.Linear(512, 102),
            nn.LogSoftmax(dim=1)
        )
        
        model.classifier = classifier
    
    # Load state dict
    model.load_state_dict(checkpoint['state_dict'])
    model.class_to_idx = checkpoint['class_to_idx']
    
    return model


def process_image(image_path):
    """
    Scales, crops, and normalizes a PIL image for a PyTorch model
    Returns a Numpy array
    """
    # Load image
    pil_image = Image.open(image_path)
    
    # Resize - thumbnail maintains aspect ratio
    if pil_image.size[0] > pil_image.size[1]:
        pil_image.thumbnail((10000, 256))
    else:
        pil_image.thumbnail((256, 10000))
    
    # Center crop to 224x224
    left = (pil_image.width - 224) / 2
    top = (pil_image.height - 224) / 2
    right = left + 224
    bottom = top + 224
    pil_image = pil_image.crop((left, top, right, bottom))
    
    # Convert to numpy array and normalize to [0, 1]
    np_image = np.array(pil_image) / 255.0
    
    # Normalize with ImageNet mean and std
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    np_image = (np_image - mean) / std
    
    # Reorder dimensions - PyTorch expects color channel first
    np_image = np_image.transpose((2, 0, 1))
    
    return np_image


def predict(image_path, model, topk=5, device='cuda'):
    """
    Predict the class (or classes) of an image using a trained deep learning model
    
    Returns:
        top_probs: Top K probabilities
        top_classes: Top K class labels
    """
    model.to(device)
    model.eval()
    
    # Process image
    image = process_image(image_path)
    image = torch.from_numpy(image).type(torch.FloatTensor)
    image = image.unsqueeze(0)  # Add batch dimension
    image = image.to(device)
    
    # Make prediction
    with torch.no_grad():
        output = model(image)
    
    # Calculate probabilities
    ps = torch.exp(output)
    top_p, top_idx = ps.topk(topk, dim=1)
    
    # Convert to lists
    top_p = top_p.cpu().numpy()[0]
    top_idx = top_idx.cpu().numpy()[0]
    
    # Convert indices to classes
    idx_to_class = {v: k for k, v in model.class_to_idx.items()}
    top_classes = [idx_to_class[idx] for idx in top_idx]
    
    return top_p, top_classes


def load_category_names(filepath):
    """Load category names from JSON file"""
    with open(filepath, 'r') as f:
        cat_to_name = json.load(f)
    return cat_to_name


def main():
    """Main function to make predictions"""
    # Get command line arguments
    args = get_input_args()
    
    # Set device
    if args.gpu and torch.cuda.is_available():
        device = 'cuda'
    else:
        device = 'cpu'
        if args.gpu and not torch.cuda.is_available():
            print("Warning: GPU requested but not available. Using CPU instead.")
    
    print(f"Using device: {device}")
    
    # Load model
    print(f"\nLoading model from {args.checkpoint}...")
    model = load_checkpoint(args.checkpoint)
    print("Model loaded successfully")
    
    # Make prediction
    print(f"\nAnalyzing image: {args.image_path}")
    print(f"Returning top {args.top_k} predictions...\n")
    
    probs, classes = predict(args.image_path, model, topk=args.top_k, device=device)
    
    # Load category names if provided
    if args.category_names:
        cat_to_name = load_category_names(args.category_names)
        class_names = [cat_to_name[c] for c in classes]
    else:
        class_names = classes
    
    # Print results
    print("Predictions:")
    print("-" * 60)
    for i, (prob, class_name, class_id) in enumerate(zip(probs, class_names, classes), 1):
        print(f"{i}. {class_name:25s} (Class: {class_id:3s})  Probability: {prob:.4f}")
    print("-" * 60)
    
    # Print most likely prediction
    print(f"\nMost likely class: {class_names[0]} with probability {probs[0]:.4f}")


if __name__ == '__main__':
    main()

