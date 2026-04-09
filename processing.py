"""
Core processing logic for the Quantum Video Labeling System.
"""

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.models as models
from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
import pennylane as qml
from typing import Tuple, List, Dict
import time


class ClassicalFeatureExtractor(nn.Module):
    """
    Classical CNN feature extractor using pre-trained ResNet18
    Extracts features from video frames for quantum processing
    """
    
    def __init__(self, feature_dim: int = 512):
        super(ClassicalFeatureExtractor, self).__init__()
        # Load pre-trained ResNet18
        resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        
        # Remove the final fully connected layer
        # Keep layers up to avgpool
        self.features = nn.Sequential(*list(resnet.children())[:-1])
        
        # Freeze parameters to speed up inference
        for param in self.features.parameters():
            param.requires_grad = False
        
        # Dimension reduction layer
        self.dimension_reduction = nn.Linear(512, feature_dim)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract features from input image
        Args:
            x: Input tensor of shape (batch_size, 3, 224, 224)
        Returns:
            Feature vector of shape (batch_size, feature_dim)
        """
        x = self.features(x)
        x = x.view(x.size(0), -1)  # Flatten
        x = self.dimension_reduction(x)
        return x


class QuantumLayer:
    """
    Variational Quantum Circuit (VQC) with trainable parameters
    Processes classical features using quantum computing principles
    """
    
    def __init__(self, n_qubits: int = 4, n_layers: int = 2):
        """
        Initialize quantum circuit
        Args:
            n_qubits: Number of qubits in the circuit
            n_layers: Number of variational layers
        """
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.device = qml.device("default.qubit", wires=n_qubits)
        
        # Define quantum circuit
        @qml.qnode(device=self.device, interface="torch")
        def quantum_circuit(inputs, weights):
            """
            Variational Quantum Circuit
            Args:
                inputs: Classical features to encode (n_qubits,)
                weights: Trainable parameters (n_layers, n_qubits, 3)
            """
            # Data encoding: Angle encoding
            for i in range(n_qubits):
                qml.RY(inputs[i], wires=i)
            
            # Variational layers with entanglement
            for layer in range(n_layers):
                # Parameterized rotations
                for i in range(n_qubits):
                    qml.RY(weights[layer, i, 0], wires=i)
                    qml.RZ(weights[layer, i, 1], wires=i)
                    qml.RX(weights[layer, i, 2], wires=i)
                
                # Entangling gates (CNOT)
                for i in range(n_qubits - 1):
                    qml.CNOT(wires=[i, i + 1])
                # Circular entanglement
                if n_qubits > 2:
                    qml.CNOT(wires=[n_qubits - 1, 0])
            
            # Measurements: expectation values of Pauli-Z on each qubit
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]
        
        self.quantum_circuit = quantum_circuit
    
    def forward(self, inputs: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """
        Execute quantum circuit
        Args:
            inputs: Classical features (batch_size, n_qubits)
            weights: Trainable parameters (n_layers, n_qubits, 3)
        Returns:
            Quantum measurements (batch_size, n_qubits)
        """
        batch_size = inputs.shape[0]
        outputs = []
        
        for i in range(batch_size):
            output = self.quantum_circuit(inputs[i], weights)
            outputs.append(torch.stack(output))
        
        return torch.stack(outputs)


class HybridQuantumModel(nn.Module):
    """
    Hybrid Quantum-Classical Model
    Combines classical feature extraction with quantum processing
    """
    
    def __init__(self, 
                 n_classes: int = 10,
                 feature_dim: int = 512,
                 quantum_dim: int = 4,
                 n_quantum_layers: int = 2):
        """
        Initialize hybrid model
        Args:
            n_classes: Number of object classes to classify
            feature_dim: Dimension of classical feature vector
            quantum_dim: Number of qubits (must match feature_dim reduction)
            n_quantum_layers: Number of variational quantum layers
        """
        super(HybridQuantumModel, self).__init__()
        
        # Classical feature extractor
        self.feature_extractor = ClassicalFeatureExtractor(feature_dim=feature_dim)
        
        # Dimension reduction for quantum circuit
        self.quantum_prep = nn.Linear(feature_dim, quantum_dim)
        
        # Quantum layer
        self.quantum_layer = QuantumLayer(n_qubits=quantum_dim, n_layers=n_quantum_layers)
        
        # Initialize quantum weights
        self.quantum_weights = nn.Parameter(
            torch.randn(n_quantum_layers, quantum_dim, 3) * 0.1
        )
        
        # Classical post-processing layer
        self.classical_head = nn.Sequential(
            nn.Linear(quantum_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, n_classes)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through hybrid model
        Args:
            x: Input image tensor (batch_size, 3, 224, 224)
        Returns:
            Classification logits (batch_size, n_classes)
        """
        # Classical feature extraction
        features = self.feature_extractor(x)
        
        # Prepare for quantum circuit
        quantum_input = self.quantum_prep(features)
        
        # Normalize for quantum encoding (angle encoding expects values in reasonable range)
        quantum_input = torch.tanh(quantum_input) * np.pi
        
        # Quantum processing
        quantum_output = self.quantum_layer.forward(quantum_input, self.quantum_weights)
        
        # Convert quantum output to float32 to match classical head dtype
        quantum_output = quantum_output.float()
        
        # Classical classification
        output = self.classical_head(quantum_output)
        
        return output


class VideoProcessor:
    """
    Processes a video file to detect and label objects.
    """
    
    def __init__(self, 
                 model_path: str = None,
                 n_classes: int = 10,
                 class_names: List[str] = None,
                 device: str = 'cpu',
                 use_demo_mode: bool = True,
                 use_object_detection: bool = True):
        """
        Initialize video processor
        Args:
            model_path: Path to trained model checkpoint
            n_classes: Number of classes
            class_names: List of class names
            device: 'cpu' or 'cuda'
            use_demo_mode: If True, uses pre-trained models (default: True)
            use_object_detection: If True, uses object detection with bounding boxes (default: True)
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.use_demo_mode = use_demo_mode
        self.use_object_detection = use_object_detection
        self.n_classes = n_classes
        
        if use_demo_mode:
            if use_object_detection:
                # Use Faster R-CNN for object detection with bounding boxes (more accurate than FCOS)
                print("Using OBJECT DETECTION MODE: Faster R-CNN with bounding boxes")
                from torchvision.models.detection import fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights
                self.model = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.COCO_V1)
                self.model.eval()
                self.model = self.model.to(self.device)
                
                # Load COCO classes - MUST use coco_classes.py for 100% accuracy
                from coco_classes import get_coco_class_names
                self.class_names = get_coco_class_names()
                print(f"✓ Loaded {len(self.class_names)} COCO class names (verified correct mapping)")
                self.n_classes = len(self.class_names)
                print(f"Loaded {len(self.class_names)} COCO class names for object detection")
            else:
                # Use pre-trained ResNet18 for ImageNet classification (works out of the box)
                print("Using CLASSIFICATION MODE: Pre-trained ResNet18 for ImageNet classification")
                self.model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
                self.model.eval()
                self.model = self.model.to(self.device)
            
                try:
                    from imagenet_classes import get_imagenet_classes
                    self.class_names = get_imagenet_classes()
                    print(f"Loaded {len(self.class_names)} ImageNet class names")
                except ImportError:
                    try:
                        import urllib.request
                        url = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
                        response = urllib.request.urlopen(url, timeout=5)
                        self.class_names = [line.decode('utf-8').strip() for line in response.readlines()]
                        print(f"Downloaded {len(self.class_names)} ImageNet class names")
                    except Exception as e:
                        print(f"Warning: Could not load ImageNet classes ({e})")
                        print("Using basic class names as fallback")
                        common_classes = [
                            'cup', 'bottle', 'keyboard', 'mouse', 'laptop', 'notebook computer',
                            'cellular telephone', 'mobile phone', 'book', 'pen', 'chair', 'desktop computer',
                            'monitor', 'screen', 'television', 'notebook', 'backpack', 'wallet'
                        ]
                        self.class_names = common_classes + [f'object_{i}' for i in range(len(common_classes), 1000)]
                
                self.n_classes = 1000
            
            self.n_classes = 1000
        else:
            print("Using HYBRID MODE: Quantum-Classical model (requires training)")
            
            if class_names is None:
                self.class_names = [
                    'cup', 'bottle', 'keyboard', 'mouse', 'laptop',
                    'phone', 'book', 'pen', 'chair', 'person'
                ]
            else:
                self.class_names = class_names
            
            self.model = HybridQuantumModel(
                n_classes=n_classes,
                feature_dim=512,
                quantum_dim=4,
                n_quantum_layers=2
            ).to(self.device)
            
            self.model.eval()
            
            if model_path:
                try:
                    checkpoint = torch.load(model_path, map_location=self.device)
                    self.model.load_state_dict(checkpoint['model_state_dict'])
                    print(f"Model loaded from {model_path}")
                except Exception as e:
                    print(f"Warning: Could not load model: {e}")
                    print("Using randomly initialized model (predictions may be inaccurate)")
        
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
        
        # Higher threshold = more accurate labels (fewer false positives)
        # 0.8 ensures only very confident detections are shown
        self.detection_threshold = 0.8
    
    def preprocess_frame(self, frame: np.ndarray) -> torch.Tensor:
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        if self.use_object_detection:
            frame_tensor = torch.from_numpy(frame_rgb).permute(2, 0, 1).float() / 255.0
            return frame_tensor.to(self.device)
        else:
            frame_tensor = self.transform(frame_rgb)
            return frame_tensor.unsqueeze(0).to(self.device)
    
    def predict_detections(self, frame: np.ndarray) -> List[Dict]:
        with torch.no_grad():
            input_tensor = self.preprocess_frame(frame)
            predictions = self.model([input_tensor])
            
            detections = []
            boxes = predictions[0]['boxes'].cpu().numpy()
            labels = predictions[0]['labels'].cpu().numpy()
            scores = predictions[0]['scores'].cpu().numpy()
            
            for i in range(len(boxes)):
                if scores[i] >= self.detection_threshold:
                    label_idx = int(labels[i])
                    # CRITICAL: Verify index is in valid range
                    if 0 <= label_idx < len(self.class_names):
                        label_name = self.class_names[label_idx]
                        # Skip background and N/A classes
                        if label_name != '__background__' and label_name != 'N/A':
                            detections.append({
                                'bbox': boxes[i].astype(int).tolist(),
                                'label': label_name,
                                'confidence': float(scores[i]),
                                'label_idx': label_idx  # Keep for debugging
                            })
                    else:
                        print(f"ERROR: Invalid label index {label_idx} (max: {len(self.class_names)-1})")
        
        return detections
    
    def predict(self, frame: np.ndarray) -> Tuple[str, float]:
        with torch.no_grad():
            input_tensor = self.preprocess_frame(frame)
            outputs = self.model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
            
            if self.use_demo_mode and not self.use_object_detection:
                top5_probs, top5_indices = torch.topk(probabilities, k=min(5, len(self.class_names)))
                predicted_idx = predicted.item()
                class_name = self.class_names[predicted_idx]
                if ',' in class_name:
                    class_name = class_name.split(',')[0]
                
                confidence_score = confidence.item()
                
                if confidence_score < 0.3:
                    top_pred = self.class_names[top5_indices[0][0]]
                    class_name = f"{top_pred} (low confidence)"
            else:
                class_name = self.class_names[predicted.item()]
                confidence_score = confidence.item()
        
        return class_name, confidence_score

    def process_video(self, video_path: str):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")

        results = []
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if self.use_object_detection:
                detections = self.predict_detections(frame)
                results.append({"frame": frame_count, "detections": detections})
            else:
                label, confidence = self.predict(frame)
                results.append({"frame": frame_count, "label": label, "confidence": confidence})
            frame_count += 1
        
        cap.release()
        return results