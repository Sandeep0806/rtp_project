"""
Simple example demonstrating the quantum video labeling system
"""

import torch
import numpy as np
from quantum_video_labeler import HybridQuantumModel, VideoLabeler


def example_model_forward():
    """
    Example: Forward pass through the hybrid model
    """
    print("=" * 60)
    print("Example: Hybrid Quantum-Classical Model Forward Pass")
    print("=" * 60)
    
    # Create model
    model = HybridQuantumModel(
        n_classes=10,
        feature_dim=512,
        quantum_dim=4,
        n_quantum_layers=2
    )
    
    model.eval()
    
    # Create dummy input (simulating a video frame)
    dummy_input = torch.randn(1, 3, 224, 224)
    
    print(f"\nInput shape: {dummy_input.shape}")
    print(f"Number of model parameters: {sum(p.numel() for p in model.parameters())}")
    
    # Forward pass
    with torch.no_grad():
        output = model(dummy_input)
        probabilities = torch.softmax(output, dim=1)
    
    print(f"\nOutput shape: {output.shape}")
    print(f"Output logits (first 5): {output[0][:5].numpy()}")
    print(f"Probabilities (first 5): {probabilities[0][:5].numpy()}")
    
    # Get predicted class
    predicted_class = torch.argmax(probabilities, dim=1).item()
    confidence = probabilities[0][predicted_class].item()
    
    class_names = ['cup', 'bottle', 'keyboard', 'mouse', 'laptop',
                   'phone', 'book', 'pen', 'chair', 'person']
    
    print(f"\nPredicted class: {class_names[predicted_class]} (confidence: {confidence:.2%})")
    print("\n" + "=" * 60)


def example_quantum_circuit():
    """
    Example: Direct quantum circuit usage
    """
    print("\n" + "=" * 60)
    print("Example: Quantum Circuit Execution")
    print("=" * 60)
    
    from quantum_video_labeler import QuantumLayer
    
    # Create quantum layer
    quantum_layer = QuantumLayer(n_qubits=4, n_layers=2)
    
    # Prepare inputs
    inputs = torch.randn(2, 4) * np.pi  # 2 samples, 4 qubits
    weights = torch.randn(2, 4, 3) * 0.1  # 2 layers, 4 qubits, 3 rotations each
    
    print(f"\nQuantum layer configuration:")
    print(f"  Number of qubits: {quantum_layer.n_qubits}")
    print(f"  Number of layers: {quantum_layer.n_layers}")
    print(f"\nInput shape: {inputs.shape}")
    print(f"Weights shape: {weights.shape}")
    
    # Execute quantum circuit
    output = quantum_layer.forward(inputs, weights)
    
    print(f"\nOutput shape: {output.shape}")
    print(f"Output values:")
    print(output.numpy())
    print("\n" + "=" * 60)


def example_feature_extraction():
    """
    Example: Classical feature extraction
    """
    print("\n" + "=" * 60)
    print("Example: Classical Feature Extraction")
    print("=" * 60)
    
    from quantum_video_labeler import ClassicalFeatureExtractor
    
    # Create feature extractor
    feature_extractor = ClassicalFeatureExtractor(feature_dim=512)
    feature_extractor.eval()
    
    # Create dummy image
    dummy_image = torch.randn(1, 3, 224, 224)
    
    print(f"\nInput image shape: {dummy_image.shape}")
    
    # Extract features
    with torch.no_grad():
        features = feature_extractor(dummy_image)
    
    print(f"Extracted features shape: {features.shape}")
    print(f"Feature vector (first 10 values): {features[0][:10].numpy()}")
    print(f"Feature statistics:")
    print(f"  Mean: {features.mean().item():.4f}")
    print(f"  Std: {features.std().item():.4f}")
    print(f"  Min: {features.min().item():.4f}")
    print(f"  Max: {features.max().item():.4f}")
    print("\n" + "=" * 60)


def main():
    """
    Run all examples
    """
    print("\n" + "=" * 60)
    print("Quantum Video Labeling System - Examples")
    print("=" * 60)
    
    # Example 1: Feature extraction
    example_feature_extraction()
    
    # Example 2: Quantum circuit
    example_quantum_circuit()
    
    # Example 3: Full model forward pass
    example_model_forward()
    
    print("\n" + "=" * 60)
    print("Examples completed!")
    print("=" * 60)
    print("\nTo run the video labeler with webcam:")
    print("  python quantum_video_labeler.py")
    print("\nTo train the model:")
    print("  python train.py --data_dir ./data --epochs 20")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
