"""
Quantum Video Labeling System
A hybrid quantum-classical ML system for real-time object classification from webcam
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


class VideoLabeler:
    """
    Real-time video labeling system using hybrid quantum-classical model
    """
    
    def __init__(self, 
                 model_path: str = None,
                 n_classes: int = 10,
                 class_names: List[str] = None,
                 device: str = 'cpu',
                 use_demo_mode: bool = True,
                 use_object_detection: bool = True):
        """
        Initialize video labeler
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
                # Use Faster R-CNN for object detection with bounding boxes
                print("Using OBJECT DETECTION MODE: Faster R-CNN with bounding boxes")
                self.model = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.COCO_V1)
                self.model.eval()
                self.model = self.model.to(self.device)
                
                # Load COCO class names - Official COCO categories (80 classes + background)
                # This is the EXACT mapping used by torchvision Faster R-CNN
                # Background is index 0, classes 1-91 (some indices are unused/N/A)
                try:
                    from coco_classes import get_coco_class_names
                    self.class_names = get_coco_class_names()
                    print(f"Loaded COCO classes from coco_classes.py")
                except ImportError:
                    # Fallback to hardcoded list
                    self.class_names = [
                    '__background__',  # 0
                    'person',          # 1 - ✓ Works
                    'bicycle',         # 2
                    'car',             # 3
                    'motorcycle',        # 4
                    'airplane',         # 5
                    'bus',             # 6
                    'train',           # 7
                    'truck',           # 8
                    'boat',            # 9
                    'traffic light',   # 10
                    'fire hydrant',    # 11
                    'N/A',             # 12 - unused
                    'stop sign',       # 13
                    'parking meter',   # 14
                    'bench',           # 15
                    'bird',            # 16
                    'cat',             # 17
                    'dog',             # 18
                    'horse',           # 19
                    'sheep',           # 20
                    'cow',             # 21
                    'elephant',        # 22
                    'bear',            # 23
                    'zebra',           # 24
                    'giraffe',         # 25
                    'N/A',             # 26 - unused
                    'backpack',        # 27
                    'umbrella',        # 28
                    'N/A',             # 29 - unused
                    'N/A',             # 30 - unused
                    'handbag',         # 31
                    'tie',             # 32
                    'suitcase',        # 33
                    'frisbee',         # 34
                    'skis',            # 35
                    'snowboard',       # 36
                    'sports ball',     # 37
                    'kite',            # 38
                    'baseball bat',    # 39
                    'baseball glove',  # 40
                    'skateboard',      # 41
                    'surfboard',       # 42
                    'tennis racket',   # 43
                    'bottle',          # 44
                    'N/A',             # 45 - unused
                    'wine glass',      # 46
                    'cup',             # 47
                    'fork',            # 48
                    'knife',           # 49
                    'spoon',           # 50
                    'bowl',            # 51
                    'banana',          # 52
                    'apple',           # 53
                    'sandwich',        # 54
                    'orange',          # 55
                    'broccoli',        # 56
                    'carrot',          # 57
                    'hot dog',         # 58
                    'pizza',           # 59
                    'donut',           # 60
                    'cake',            # 61
                    'chair',           # 62
                    'couch',           # 63
                    'potted plant',    # 64
                    'bed',             # 65
                    'N/A',             # 66 - unused
                    'dining table',    # 67
                    'N/A',             # 68 - unused
                    'N/A',             # 69 - unused
                    'toilet',          # 70
                    'N/A',             # 71 - unused
                    'tv',              # 72
                    'laptop',          # 73
                    'mouse',           # 74
                    'remote',          # 75
                    'keyboard',        # 76
                    'cell phone',      # 77
                    'microwave',       # 78
                    'oven',            # 79
                    'toaster',         # 80
                    'sink',            # 81
                    'refrigerator',    # 82
                    'N/A',             # 83 - unused
                    'book',            # 84
                    'clock',           # 85
                    'vase',            # 86
                    'scissors',        # 87
                    'teddy bear',      # 88
                    'hair drier',      # 89
                    'toothbrush'       # 90
                    ]
                    print(f"Using hardcoded COCO classes")
                self.n_classes = len(self.class_names)
                print(f"Loaded {len(self.class_names)} COCO class names for object detection")
                print(f"Note: Debug mode enabled - will print label indices for first detections")
            else:
                # Use pre-trained ResNet18 for ImageNet classification (works out of the box)
                print("Using CLASSIFICATION MODE: Pre-trained ResNet18 for ImageNet classification")
                self.model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
                self.model.eval()
                self.model = self.model.to(self.device)
            
                # Load ImageNet class names
                try:
                    from imagenet_classes import get_imagenet_classes
                    self.class_names = get_imagenet_classes()
                    print(f"Loaded {len(self.class_names)} ImageNet class names")
                except ImportError:
                    # Fallback: Try to download from URL
                    try:
                        import urllib.request
                        url = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
                        response = urllib.request.urlopen(url, timeout=5)
                        self.class_names = [line.decode('utf-8').strip() for line in response.readlines()]
                        print(f"Downloaded {len(self.class_names)} ImageNet class names")
                    except Exception as e:
                        print(f"Warning: Could not load ImageNet classes ({e})")
                        print("Using basic class names as fallback")
                        # Create a basic 1000-class list
                        common_classes = [
                            'cup', 'bottle', 'keyboard', 'mouse', 'laptop', 'notebook computer',
                            'cellular telephone', 'mobile phone', 'book', 'pen', 'chair', 'desktop computer',
                            'monitor', 'screen', 'television', 'notebook', 'backpack', 'wallet'
                        ]
                        self.class_names = common_classes + [f'object_{i}' for i in range(len(common_classes), 1000)]
                
                self.n_classes = 1000  # ImageNet has 1000 classes
            
            self.n_classes = 1000  # ImageNet has 1000 classes
        else:
            # Use hybrid quantum-classical model
            print("Using HYBRID MODE: Quantum-Classical model (requires training)")
            
            # Default class names (ImageNet subset)
            if class_names is None:
                self.class_names = [
                    'cup', 'bottle', 'keyboard', 'mouse', 'laptop',
                    'phone', 'book', 'pen', 'chair', 'person'
                ]
            else:
                self.class_names = class_names
            
            # Initialize model
            self.model = HybridQuantumModel(
                n_classes=n_classes,
                feature_dim=512,
                quantum_dim=4,
                n_quantum_layers=2
            ).to(self.device)
            
            self.model.eval()
            
            # Load trained weights if available
            if model_path:
                try:
                    checkpoint = torch.load(model_path, map_location=self.device)
                    self.model.load_state_dict(checkpoint['model_state_dict'])
                    print(f"Model loaded from {model_path}")
                except Exception as e:
                    print(f"Warning: Could not load model: {e}")
                    print("Using randomly initialized model (predictions may be inaccurate)")
                    print("To train the model, run: python3 train.py --data_dir ./data")
        
        # Image preprocessing (for classification mode)
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
        
        # Detection threshold (increase for better accuracy, decrease for more detections)
        self.detection_threshold = 0.7
    
    def preprocess_frame(self, frame: np.ndarray) -> torch.Tensor:
        """
        Preprocess video frame for model input
        Args:
            frame: BGR frame from OpenCV
        Returns:
            Preprocessed tensor
        """
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # For object detection, convert to tensor directly (model handles normalization)
        if self.use_object_detection:
            # Convert to CHW format and normalize to [0, 1]
            frame_tensor = torch.from_numpy(frame_rgb).permute(2, 0, 1).float() / 255.0
            return frame_tensor.to(self.device)
        else:
            # For classification, use transforms
            frame_tensor = self.transform(frame_rgb)
            return frame_tensor.unsqueeze(0).to(self.device)
    
    def predict_detections(self, frame: np.ndarray) -> List[Dict]:
        """
        Detect objects in frame with bounding boxes
        Args:
            frame: Video frame from webcam
        Returns:
            List of detections with 'bbox', 'label', 'confidence'
        """
        with torch.no_grad():
            # Preprocess
            input_tensor = self.preprocess_frame(frame)
            
            # Forward pass
            predictions = self.model([input_tensor])
            
            detections = []
            boxes = predictions[0]['boxes'].cpu().numpy()
            labels = predictions[0]['labels'].cpu().numpy()
            scores = predictions[0]['scores'].cpu().numpy()
            
            for i in range(len(boxes)):
                if scores[i] >= self.detection_threshold:
                    label_idx = int(labels[i])
                    # Debug: print first few detections to verify indices
                    if i < 3:
                        print(f"DEBUG: Detection {i}: label_idx={label_idx}, score={scores[i]:.2f}, total_classes={len(self.class_names)}")
                    
                    # Ensure label index is within valid range
                    if 0 <= label_idx < len(self.class_names):
                        label_name = self.class_names[label_idx]
                        # Skip background class and N/A classes
                        if label_name != '__background__' and label_name != 'N/A':
                            detections.append({
                                'bbox': boxes[i].astype(int),
                                'label': label_name,
                                'confidence': float(scores[i]),
                                'label_idx': label_idx
                            })
                        elif label_name == 'N/A' and i < 3:
                            print(f"DEBUG: Skipping N/A class at index {label_idx}")
                    else:
                        # This shouldn't happen - print warning
                        print(f"WARNING: Label index {label_idx} out of range (0-{len(self.class_names)-1})")
        
        return detections
    
    def predict(self, frame: np.ndarray) -> Tuple[str, float]:
        """
        Predict object label from frame (for classification mode)
        Args:
            frame: Video frame from webcam
        Returns:
            Predicted class name and confidence
        """
        with torch.no_grad():
            # Preprocess
            input_tensor = self.preprocess_frame(frame)
            
            # Forward pass
            outputs = self.model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
            
            if self.use_demo_mode and not self.use_object_detection:
                # For ImageNet, get top-5 predictions for better accuracy
                top5_probs, top5_indices = torch.topk(probabilities, k=min(5, len(self.class_names)))
                predicted_idx = predicted.item()
                
                # Try to get a more readable class name
                class_name = self.class_names[predicted_idx]
                
                # Clean up class name (remove numbers if present)
                if ',' in class_name:
                    class_name = class_name.split(',')[0]
                
                confidence_score = confidence.item()
                
                # If confidence is low, show top prediction with alternatives
                if confidence_score < 0.3:
                    top_pred = self.class_names[top5_indices[0][0]]
                    class_name = f"{top_pred} (low confidence)"
            else:
                class_name = self.class_names[predicted.item()]
                confidence_score = confidence.item()
        
        return class_name, confidence_score
    
    def run(self, video_source: int = 0):
        """
        Run real-time video labeling
        Args:
            video_source: Camera index (0 for default webcam)
        """
        # Open webcam
        cap = cv2.VideoCapture(video_source)
        
        if not cap.isOpened():
            print(f"Error: Could not open video source {video_source}")
            return
        
        print("Starting video labeling...")
        print("Press 'q' to quit")
        
        fps_counter = 0
        fps_start_time = time.time()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Predict
            if self.use_object_detection:
                # Object detection mode: detect multiple objects with bounding boxes
                detections = self.predict_detections(frame)
                
                # Draw bounding boxes and labels
                # Sort by confidence (highest first) to show most confident detections
                sorted_detections = sorted(detections, key=lambda x: x['confidence'], reverse=True)
                
                for det in sorted_detections:
                    bbox = det['bbox']
                    label = det['label']
                    conf = det['confidence']
                    
                    # Skip background class (shouldn't happen but check anyway)
                    if label == '__background__':
                        continue
                    
                    # Draw bounding box (green, thicker for high confidence)
                    x1, y1, x2, y2 = bbox
                    thickness = 3 if conf > 0.8 else 2
                    color = (0, 255, 0) if conf > 0.8 else (0, 200, 100)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
                    
                    # Draw label with background for readability
                    text = f"{label}: {conf:.1%}"
                    font_scale = 0.65
                    font_thickness = 2
                    (text_width, text_height), baseline = cv2.getTextSize(
                        text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness
                    )
                    
                    # Background rectangle for text
                    cv2.rectangle(frame, 
                                (x1, y1 - text_height - baseline - 8),
                                (x1 + text_width + 4, y1),
                                color, -1)
                    
                    # Text in black for contrast
                    cv2.putText(frame, text, (x1 + 2, y1 - 5),
                              cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), font_thickness)
                
                # Show detection count
                cv2.putText(frame, f"Objects detected: {len(detections)}", (10, 30),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            else:
                # Classification mode: single prediction for entire frame
                label, confidence = self.predict(frame)
                
                # Draw results on frame
                text = f"{label}: {confidence:.2%}"
                cv2.putText(frame, text, (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # Calculate FPS
            fps_counter += 1
            if fps_counter % 30 == 0:
                elapsed = time.time() - fps_start_time
                fps = 30 / elapsed
                fps_start_time = time.time()
            else:
                fps = 0
            
            if fps > 0:
                cv2.putText(frame, f"FPS: {fps:.1f}", (10, 70),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Display frame
            cv2.imshow('Quantum Video Labeler', frame)
            
            # Exit on 'q' key
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        print("Video labeling stopped")


def main():
    """Main function to run the video labeler"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Quantum Video Labeler')
    parser.add_argument('--demo', action='store_true', default=True,
                       help='Use demo mode with pre-trained ResNet18 (default: True)')
    parser.add_argument('--hybrid', action='store_true', default=False,
                       help='Use hybrid quantum-classical model (requires training)')
    parser.add_argument('--model_path', type=str, default=None,
                       help='Path to trained model checkpoint')
    parser.add_argument('--device', type=str, default='cpu',
                       choices=['cpu', 'cuda'],
                       help='Device to use')
    parser.add_argument('--detection', action='store_true', default=True,
                       help='Use object detection with bounding boxes (default: True)')
    parser.add_argument('--classification', action='store_true', default=False,
                       help='Use classification mode (whole frame)')
    
    args = parser.parse_args()
    
    # Use hybrid mode if explicitly requested, otherwise use demo mode
    use_demo = not args.hybrid
    
    # Use detection mode unless classification is explicitly requested
    use_detection = not args.classification
    
    # Initialize labeler
    labeler = VideoLabeler(
        model_path=args.model_path,
        n_classes=10,
        device=args.device,
        use_demo_mode=use_demo,
        use_object_detection=use_detection
    )
    
    # Run video labeling
    labeler.run(video_source=0)


if __name__ == "__main__":
    main()
