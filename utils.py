"""
Utility functions for the quantum video labeling system
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple
import cv2


def visualize_quantum_circuit(n_qubits: int = 4, n_layers: int = 2):
    """
    Visualize the quantum circuit structure
    """
    import pennylane as qml
    
    dev = qml.device("default.qubit", wires=n_qubits)
    
    @qml.qnode(dev)
    def circuit(inputs, weights):
        # Encode
        for i in range(n_qubits):
            qml.RY(inputs[i], wires=i)
        
        # Variational layers
        for layer in range(n_layers):
            for i in range(n_qubits):
                qml.RY(weights[layer, i, 0], wires=i)
                qml.RZ(weights[layer, i, 1], wires=i)
                qml.RX(weights[layer, i, 2], wires=i)
            
            for i in range(n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
            if n_qubits > 2:
                qml.CNOT(wires=[n_qubits - 1, 0])
        
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]
    
    # Create dummy inputs
    inputs = np.random.randn(n_qubits)
    weights = np.random.randn(n_layers, n_qubits, 3) * 0.1
    
    # Draw circuit
    fig, ax = qml.draw_mpl(circuit)(inputs, weights)
    plt.title("Quantum Circuit Architecture")
    plt.savefig("quantum_circuit_diagram.png", dpi=300, bbox_inches='tight')
    print("Quantum circuit diagram saved to quantum_circuit_diagram.png")
    return fig


def test_quantum_layer(n_qubits: int = 4, n_layers: int = 2):
    """
    Test the quantum layer with sample inputs
    """
    from quantum_video_labeler import QuantumLayer
    
    print(f"Testing Quantum Layer with {n_qubits} qubits and {n_layers} layers...")
    
    # Create quantum layer
    quantum_layer = QuantumLayer(n_qubits=n_qubits, n_layers=n_layers)
    
    # Create sample inputs
    batch_size = 2
    inputs = torch.randn(batch_size, n_qubits) * np.pi
    weights = torch.randn(n_layers, n_qubits, 3) * 0.1
    
    # Test forward pass
    outputs = quantum_layer.forward(inputs, weights)
    
    print(f"Input shape: {inputs.shape}")
    print(f"Weights shape: {weights.shape}")
    print(f"Output shape: {outputs.shape}")
    print(f"Output values: {outputs}")
    
    return outputs


def benchmark_model(model, device='cpu', num_runs=100):
    """
    Benchmark model inference speed
    """
    model.eval()
    model = model.to(device)
    
    # Create dummy input
    dummy_input = torch.randn(1, 3, 224, 224).to(device)
    
    # Warmup
    with torch.no_grad():
        for _ in range(10):
            _ = model(dummy_input)
    
    # Benchmark
    import time
    times = []
    
    with torch.no_grad():
        for _ in range(num_runs):
            start = time.time()
            _ = model(dummy_input)
            times.append(time.time() - start)
    
    avg_time = np.mean(times)
    std_time = np.std(times)
    fps = 1.0 / avg_time
    
    print(f"Benchmark Results ({device}):")
    print(f"  Average inference time: {avg_time*1000:.2f} ms ± {std_time*1000:.2f} ms")
    print(f"  Theoretical FPS: {fps:.2f}")
    
    return avg_time, fps


def save_sample_predictions(model, images, labels, class_names, save_path='predictions.png'):
    """
    Save sample predictions visualization
    """
    model.eval()
    with torch.no_grad():
        outputs = model(images)
        probabilities = torch.softmax(outputs, dim=1)
        confidences, predicted = torch.max(probabilities, 1)
    
    # Create visualization
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()
    
    for i in range(min(len(images), 8)):
        ax = axes[i]
        
        # Denormalize image
        img = images[i].cpu().permute(1, 2, 0)
        img = img * torch.tensor([0.229, 0.224, 0.225]) + torch.tensor([0.485, 0.456, 0.406])
        img = torch.clamp(img, 0, 1)
        
        ax.imshow(img)
        pred_label = class_names[predicted[i]]
        true_label = class_names[labels[i]] if labels[i] < len(class_names) else "Unknown"
        conf = confidences[i].item()
        
        color = 'green' if pred_label == true_label else 'red'
        ax.set_title(f'True: {true_label}\nPred: {pred_label} ({conf:.2%})', 
                    color=color, fontsize=10)
        ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Sample predictions saved to {save_path}")
    plt.close()


def prepare_data_structure(base_dir='./data', class_names=None):
    """
    Create directory structure for dataset
    """
    import os
    
    if class_names is None:
        class_names = [
            'cup', 'bottle', 'keyboard', 'mouse', 'laptop',
            'phone', 'book', 'pen', 'chair', 'person'
        ]
    
    # Create directories
    for split in ['train', 'val']:
        for class_name in class_names:
            dir_path = os.path.join(base_dir, split, class_name)
            os.makedirs(dir_path, exist_ok=True)
    
    print(f"Created directory structure in {base_dir}")
    print(f"Please organize your images as:")
    print(f"  {base_dir}/")
    print(f"    train/")
    for class_name in class_names:
        print(f"      {class_name}/")
    print(f"    val/")
    for class_name in class_names:
        print(f"      {class_name}/")


if __name__ == "__main__":
    # Test utilities
    print("Testing quantum layer...")
    test_quantum_layer(n_qubits=4, n_layers=2)
    
    print("\nCreating data structure...")
    prepare_data_structure()
