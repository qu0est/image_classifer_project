"""
Train a new network on a dataset and save the model as a checkpoint

Example usage:
    python train.py flowers --arch resnet50 --learning_rate 0.001 --hidden_units 1024 --epochs 15 --gpu
"""

import argparse
import torch
from torch import nn, optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import os


def get_input_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Train a neural network on an image dataset')
    
    # Required argument
    parser.add_argument('data_directory', type=str, 
                       help='Path to the data directory containing train/valid/test folders')
    
    # Optional arguments
    parser.add_argument('--save_dir', type=str, default='.',
                       help='Directory to save checkpoints (default: current directory)')
    parser.add_argument('--arch', type=str, default='resnet50',
                       choices=['resnet50', 'vgg13', 'vgg16'],
                       help='Model architecture: resnet50, vgg13, or vgg16 (default: resnet50)')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                       help='Learning rate (default: 0.001)')
    parser.add_argument('--hidden_units', type=int, default=1024,
                       help='Number of hidden units in classifier (default: 1024)')
    parser.add_argument('--epochs', type=int, default=10,
                       help='Number of training epochs (default: 10)')
    parser.add_argument('--dropout', type=float, default=0.3,
                       help='Dropout rate (default: 0.3)')
    parser.add_argument('--gpu', action='store_true',
                       help='Use GPU for training if available')
    
    return parser.parse_args()


def load_data(data_dir):
    """Load and transform the data"""
    train_dir = os.path.join(data_dir, 'train')
    valid_dir = os.path.join(data_dir, 'valid')
    test_dir = os.path.join(data_dir, 'test')
    
    # Define transforms
    data_transforms = {
        'train': transforms.Compose([
            transforms.RandomRotation(45),
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        'valid': transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        'test': transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    }
    
    # Load datasets
    image_datasets = {
        'train': datasets.ImageFolder(train_dir, transform=data_transforms['train']),
        'valid': datasets.ImageFolder(valid_dir, transform=data_transforms['valid']),
        'test': datasets.ImageFolder(test_dir, transform=data_transforms['test'])
    }
    
    # Create dataloaders
    dataloaders = {
        'train': DataLoader(image_datasets['train'], batch_size=32, shuffle=True, num_workers=4),
        'valid': DataLoader(image_datasets['valid'], batch_size=32, num_workers=4),
        'test': DataLoader(image_datasets['test'], batch_size=32, num_workers=4)
    }
    
    return dataloaders, image_datasets


def build_model(arch='resnet50', hidden_units=1024, dropout=0.3):
    """Build and return a pretrained model with custom classifier"""
    if arch == 'resnet50':
        model = models.resnet50(pretrained=True)
        input_size = model.fc.in_features
        
        # Replace the classifier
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
        
        # Freeze parameters
        for param in model.parameters():
            param.requires_grad = False
        
        # Define new classifier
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
        
        # Freeze parameters
        for param in model.parameters():
            param.requires_grad = False
        
        # Define new classifier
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
    
    return model


def train_model(model, dataloaders, epochs=10, learning_rate=0.001, device='cuda', arch='resnet50'):
    """Train the model with learning rate scheduling and early stopping"""
    criterion = nn.NLLLoss()
    
    # Get trainable parameters based on architecture
    if arch == 'resnet50':
        optimizer = optim.Adam(model.fc.parameters(), lr=learning_rate)
    else:
        optimizer = optim.Adam(model.classifier.parameters(), lr=learning_rate)
    
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)
    
    model.to(device)
    
    print(f"\nTraining on {device}...")
    print(f"Architecture: {arch}")
    print(f"Initial learning rate: {learning_rate}")
    print(f"Epochs: {epochs}\n")
    
    best_accuracy = 0
    patience_counter = 0
    early_stop_patience = 5
    
    for epoch in range(epochs):
        running_loss = 0
        model.train()
        
        # Training phase
        for inputs, labels in dataloaders['train']:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
        
        # Validation phase
        model.eval()
        valid_loss = 0
        accuracy = 0
        
        with torch.no_grad():
            for inputs, labels in dataloaders['valid']:
                inputs, labels = inputs.to(device), labels.to(device)
                
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                valid_loss += loss.item()
                
                ps = torch.exp(outputs)
                top_p, top_class = ps.topk(1, dim=1)
                equals = top_class == labels.view(*top_class.shape)
                accuracy += torch.mean(equals.type(torch.FloatTensor)).item()
        
        avg_train_loss = running_loss / len(dataloaders['train'])
        avg_valid_loss = valid_loss / len(dataloaders['valid'])
        avg_accuracy = accuracy / len(dataloaders['valid'])
        
        print(f"Epoch {epoch+1}/{epochs}.. "
              f"Train loss: {avg_train_loss:.3f}.. "
              f"Valid loss: {avg_valid_loss:.3f}.. "
              f"Valid accuracy: {avg_accuracy:.3f}")
        
        scheduler.step(avg_valid_loss)
        
        # Save best model
        if avg_accuracy > best_accuracy:
            best_accuracy = avg_accuracy
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= early_stop_patience:
                print(f"\nEarly stopping triggered after {epoch+1} epochs")
                break
    
    print(f"\nBest validation accuracy achieved: {best_accuracy:.3f}")
    
    return model, optimizer


def save_checkpoint(model, optimizer, image_datasets, save_dir, arch, hidden_units, dropout, learning_rate):
    """Save the model checkpoint"""
    model.class_to_idx = image_datasets['train'].class_to_idx
    
    checkpoint = {
        'arch': arch,
        'hidden_units': hidden_units,
        'dropout': dropout,
        'learning_rate': learning_rate,
        'state_dict': model.state_dict(),
        'class_to_idx': model.class_to_idx,
        'optimizer_state': optimizer.state_dict(),
    }
    
    # Create save directory if it doesn't exist
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    checkpoint_path = os.path.join(save_dir, 'checkpoint.pth')
    torch.save(checkpoint, checkpoint_path)
    print(f"\nCheckpoint saved to {checkpoint_path}")


def main():
    """Main function to train the model"""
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
    
    # Load data
    print(f"\nLoading data from {args.data_directory}...")
    dataloaders, image_datasets = load_data(args.data_directory)
    print(f"Training samples: {len(image_datasets['train'])}")
    print(f"Validation samples: {len(image_datasets['valid'])}")
    print(f"Test samples: {len(image_datasets['test'])}")
    
    # Build model
    print(f"\nBuilding {args.arch} model with {args.hidden_units} hidden units...")
    model = build_model(arch=args.arch, hidden_units=args.hidden_units, dropout=args.dropout)
    
    # Train model
    model, optimizer = train_model(
        model, 
        dataloaders, 
        epochs=args.epochs, 
        learning_rate=args.learning_rate, 
        device=device, 
        arch=args.arch
    )
    
    # Test model on test set
    print("\nTesting model on test set...")
    model.eval()
    test_accuracy = 0
    criterion = nn.NLLLoss()
    test_loss = 0
    
    with torch.no_grad():
        for inputs, labels in dataloaders['test']:
            inputs, labels = inputs.to(device), labels.to(device)
            
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            test_loss += loss.item()
            
            ps = torch.exp(outputs)
            top_p, top_class = ps.topk(1, dim=1)
            equals = top_class == labels.view(*top_class.shape)
            test_accuracy += torch.mean(equals.type(torch.FloatTensor)).item()
    
    print(f"Test Loss: {test_loss/len(dataloaders['test']):.3f}.. "
          f"Test Accuracy: {test_accuracy/len(dataloaders['test']):.3f}")
    
    # Save checkpoint
    save_checkpoint(
        model, 
        optimizer, 
        image_datasets, 
        args.save_dir, 
        args.arch, 
        args.hidden_units, 
        args.dropout,
        args.learning_rate
    )


if __name__ == '__main__':
    main()
