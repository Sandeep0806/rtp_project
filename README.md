# Quantum Video Labeling System

A hybrid quantum-classical machine learning system for real-time object classification from webcam input. This project combines classical deep learning (CNN) feature extraction with variational quantum circuits (VQC) for object recognition.

## Features

- **Real-time webcam video processing** using OpenCV
- **Classical feature extraction** with pre-trained ResNet18
- **Quantum processing** using variational quantum circuits (VQC) with trainable parameters
- **Hybrid architecture** combining classical and quantum computing
- **Real-time inference** with live visualization

## Architecture

The system consists of three main components:

1. **Classical Feature Extractor**: Pre-trained ResNet18 extracts features from video frames
2. **Quantum Circuit**: Variational Quantum Circuit (VQC) with trainable parameters processes classical features
3. **Classical Classifier**: Final layer maps quantum outputs to object labels

```
Video Frame → ResNet18 → Feature Vector → Quantum Circuit → Classical Head → Label
```

### Quantum Circuit Details

- **Encoding**: Angle encoding of classical features
- **Variational Layers**: Trainable rotation gates (RY, RZ, RX)
- **Entanglement**: CNOT gates for quantum correlations
- **Measurement**: Expectation values of Pauli-Z operators

## Installation

### Prerequisites

- Python 3.8 or higher
- Webcam (for real-time inference)

### Setup

1. Clone or download this repository

2. Install dependencies:
```bash
pip install -r requirements.txt
```

The main dependencies are:
- PyTorch (for classical ML)
- PennyLane (for quantum computing)
- OpenCV (for webcam access)
- torchvision (for pre-trained models)

## Usage

### Real-time Video Labeling

Run the video labeler with your webcam:

```bash
python quantum_video_labeler.py
```

Controls:
- Press `q` to quit
- Make sure your webcam is connected and accessible

### Training the Model

To train the model on your own dataset:

1. **Prepare your dataset**:
```
data/
  train/
    class1/
      image1.jpg
      image2.jpg
      ...
    class2/
      ...
  val/
    class1/
      ...
    class2/
      ...
```

2. **Run training**:
```bash
python train.py --data_dir ./data --epochs 20 --batch_size 32 --device cpu
```

Options:
- `--data_dir`: Path to your dataset directory
- `--epochs`: Number of training epochs
- `--batch_size`: Batch size for training
- `--device`: `cpu` or `cuda` (if GPU available)

3. **Use trained model**:
After training, update the `model_path` in `quantum_video_labeler.py` to use your trained model.

### Using Utilities

Create dataset directory structure:
```bash
python utils.py
```

This will create the folder structure for organizing your training data.

## Project Structure

```
.
├── quantum_video_labeler.py  # Main application with hybrid model
├── train.py                  # Training script
├── utils.py                  # Utility functions
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

## How It Works

### 1. Classical Feature Extraction
- Input video frames (224x224 RGB images) are processed through a pre-trained ResNet18
- The final classification layer is removed, keeping only feature extraction layers
- Outputs a 512-dimensional feature vector

### 2. Quantum Data Encoding
- Feature vector is reduced to match qubit count (e.g., 4 qubits)
- Values are normalized and encoded as rotation angles using angle encoding
- Each feature value becomes a rotation parameter for quantum gates

### 3. Variational Quantum Circuit
- Multiple layers of trainable rotation gates (RY, RZ, RX)
- CNOT gates create entanglement between qubits
- Parameters are optimized during training

### 4. Measurement and Classification
- Expectation values of Pauli-Z operators are measured
- These quantum measurements are passed to a classical neural network
- Final layer outputs class probabilities

## Model Configuration

Default configuration:
- **Feature dimension**: 512
- **Qubits**: 4
- **Quantum layers**: 2
- **Classes**: 10 (configurable)

You can modify these in the `HybridQuantumModel` class.

## Performance Notes

- **CPU vs GPU**: The quantum circuit simulation runs on CPU (PennyLane default.qubit). Classical parts benefit from GPU acceleration.
- **Speed**: Inference speed depends on your hardware. Expect ~1-5 FPS on CPU.
- **Accuracy**: For best results, train on a dataset relevant to your use case.

## Customization

### Adding New Classes

1. Update `class_names` in `VideoLabeler` class
2. Retrain the model with new number of classes:
```python
model = HybridQuantumModel(n_classes=YOUR_NUMBER_OF_CLASSES)
```

### Adjusting Quantum Circuit

Modify the `QuantumLayer` class to:
- Change number of qubits
- Add/remove variational layers
- Use different encoding schemes
- Experiment with different entanglement patterns

## Troubleshooting

**Webcam not working:**
- Check if webcam is accessible: `cv2.VideoCapture(0)`
- Try different video source indices (0, 1, 2, ...)

**Out of memory:**
- Reduce batch size: `--batch_size 16`
- Use CPU: `--device cpu`

**Slow inference:**
- Reduce number of qubits or quantum layers
- Use GPU for classical parts if available

## References

This project implements concepts from:
- Quantum Transfer Learning
- Variational Quantum Classifiers (VQC)
- Hybrid Quantum-Classical Neural Networks

## License

This project is provided as-is for educational and research purposes.

## Backend Service

This project includes a FastAPI backend with a web interface to process videos.

### Running the Backend

1. **Install dependencies**:
```bash
pip install -r requirements.txt
```

2. **Run the FastAPI server**:
```bash
uvicorn main:app --reload
```

3. **Access the web interface**:
Open your browser and navigate to `http://127.0.0.1:8000`. You will see a web page where you can upload a video for processing. The interface will show the upload progress and display the detection results once processing is complete.

### API Endpoints

- `GET /`: Serves the HTML web interface.
- `POST /label-video/`: Upload a video for processing. This starts a background task and returns a `result_id`.
- `GET /results/{result_id}`: Retrieve the processing status and results for a given `result_id`.

## Future Improvements

- [ ] Support for more qubits and quantum layers
- [ ] Different quantum encoding schemes (amplitude, basis)
- [ ] GPU acceleration for quantum simulation
- [ ] Real quantum hardware integration
- [ ] Advanced data augmentation
- [ ] Model quantization for faster inference

# rtp_project
