"""
Training script for the hybrid quantum-classical video labeling model
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from tqdm import tqdm
import os
import numpy as np

from quantum_video_labeler import HybridQuantumModel


class CustomImageDataset(Dataset):
    """
    Custom dataset wrapper for training
    """
    def __init__(self, dataset, transform=None):
        self.dataset = dataset
        self.transform = transform
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        image, label = self.dataset[idx]
        if self.transform:
            image = self.transform(image)
        return image, label


def train_model(model, train_loader, val_loader, num_epochs=10, device='cpu'):
    """
    Train the hybrid quantum-classical model
    """
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)
    
    best_val_acc = 0.0
    train_losses = []
    val_accuracies = []
    
    print(f"Training on device: {device}")
    print(f"Number of parameters: {sum(p.numel() for p in model.parameters())}")
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        train_pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Train]')
        for images, labels in train_pbar:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
            
            train_pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100*train_correct/train_total:.2f}%'
            })
        
        avg_train_loss = train_loss / len(train_loader)
        train_acc = 100 * train_correct / train_total
        train_losses.append(avg_train_loss)
        
        # Validation phase
        model.eval()
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            val_pbar = tqdm(val_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Val]')
            for images, labels in val_pbar:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
                
                val_pbar.set_postfix({
                    'acc': f'{100*val_correct/val_total:.2f}%'
                })
        
        val_acc = 100 * val_correct / val_total
        val_accuracies.append(val_acc)
        
        scheduler.step()
        
        print(f'\nEpoch {epoch+1}/{num_epochs}:')
        print(f'  Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.2f}%')
        print(f'  Val Acc: {val_acc:.2f}%')
        print('-' * 50)
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'train_loss': avg_train_loss,
            }, 'best_model.pth')
            print(f'Best model saved with validation accuracy: {best_val_acc:.2f}%')
    
    return train_losses, val_accuracies


def prepare_data(data_dir='./data', batch_size=32, num_workers=4):
    """
    Prepare data loaders for training
    """
    # Data augmentation for training
    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    # Standard transforms for validation
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])
    
    # Create datasets
    train_dataset = ImageFolder(root=os.path.join(data_dir, 'train'),
                               transform=train_transform)
    val_dataset = ImageFolder(root=os.path.join(data_dir, 'val'),
                             transform=val_transform)
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                             shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size,
                           shuffle=False, num_workers=num_workers)
    
    # Get class names from dataset
    class_names = train_dataset.classes
    n_classes = len(class_names)
    
    print(f"Found {n_classes} classes: {class_names}")
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    
    return train_loader, val_loader, n_classes, class_names


def main():
    """
    Main training function
    """
    import argparse
    
    parser = argparse.ArgumentParser(description='Train Hybrid Quantum-Classical Model')
    parser.add_argument('--data_dir', type=str, default='./data',
                       help='Path to dataset directory')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=20,
                       help='Number of training epochs')
    parser.add_argument('--device', type=str, default='cpu',
                       choices=['cpu', 'cuda'],
                       help='Device to use for training')
    parser.add_argument('--n_classes', type=int, default=None,
                       help='Number of classes (auto-detected if not specified)')
    
    args = parser.parse_args()
    
    # Set device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Prepare data
    if os.path.exists(args.data_dir):
        train_loader, val_loader, n_classes, class_names = prepare_data(
            data_dir=args.data_dir,
            batch_size=args.batch_size
        )
    else:
        print(f"Warning: Data directory {args.data_dir} not found!")
        print("Please organize your data as:")
        print("  data/")
        print("    train/")
        print("      class1/")
        print("      class2/")
        print("    val/")
        print("      class1/")
        print("      class2/")
        print("\nUsing dummy data for demonstration...")
        
        # For demonstration, we'll create a simple dummy dataset
        # In practice, you should use a real dataset
        n_classes = args.n_classes or 10
        class_names = [f'class_{i}' for i in range(n_classes)]
        
        # Create dummy loaders (empty for now)
        train_loader = None
        val_loader = None
        print("Note: Please prepare your dataset to train the model properly.")
        return
    
    # Initialize model
    model = HybridQuantumModel(
        n_classes=n_classes,
        feature_dim=512,
        quantum_dim=4,
        n_quantum_layers=2
    ).to(device)
    
    # Train model
    print("\nStarting training...")
    train_losses, val_accuracies = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=args.epochs,
        device=device
    )
    
    print("\nTraining completed!")
    print(f"Best validation accuracy: {max(val_accuracies):.2f}%")


if __name__ == "__main__":
    main()
