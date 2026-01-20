# Quick Start Guide

## Installation

1. **Install Python dependencies:**
```bash
pip install -r requirements.txt
```

2. **Verify installation:**
```bash
python example.py
```

This will run some examples to verify everything works.

## Running the Video Labeler

### Basic Usage

Run the video labeler with your webcam:

```bash
python quantum_video_labeler.py
```

- Your webcam will open
- Objects in view will be labeled in real-time
- Press `q` to quit

### With a Trained Model

If you have a trained model:

1. Update `quantum_video_labeler.py` line ~280:
```python
labeler = VideoLabeler(
    model_path='best_model.pth',  # Path to your trained model
    n_classes=10,
    device='cpu'
)
```

2. Run as before:
```bash
python quantum_video_labeler.py
```

## Training Your Own Model

### Step 1: Prepare Data

Organize your dataset like this:
```
data/
  train/
    class1/
      image1.jpg
      image2.jpg
    class2/
      image1.jpg
  val/
    class1/
      image1.jpg
    class2/
      image1.jpg
```

Or use the utility to create the structure:
```bash
python -c "from utils import prepare_data_structure; prepare_data_structure()"
```

### Step 2: Train

```bash
python train.py --data_dir ./data --epochs 20 --batch_size 32
```

The model will be saved as `best_model.pth` when training completes.

### Step 3: Use Trained Model

Update the model path in `quantum_video_labeler.py` and run it.

## Understanding the System

### Architecture Overview

1. **Classical Feature Extraction**
   - Uses pre-trained ResNet18
   - Extracts 512-dimensional features from video frames

2. **Quantum Processing**
   - 4-qubit variational quantum circuit
   - Trainable parameters optimized during training
   - Processes classical features quantumly

3. **Classical Classification**
   - Maps quantum outputs to class labels
   - Final decision layer

### Key Components

- `quantum_video_labeler.py`: Main application with all components
- `train.py`: Training script
- `utils.py`: Utility functions
- `example.py`: Example demonstrations

## Troubleshooting

**Problem: Webcam not opening**
- Check permissions
- Try different camera index: `VideoLabeler().run(video_source=1)`

**Problem: Slow performance**
- This is normal - quantum simulation is computationally intensive
- Expect 1-5 FPS on CPU
- Reduce qubits/layers for faster inference

**Problem: Import errors**
- Make sure all dependencies are installed: `pip install -r requirements.txt`
- Check Python version (3.8+ required)

**Problem: Model accuracy is low**
- Train on a dataset relevant to your use case
- Increase training epochs
- Adjust hyperparameters

## Next Steps

1. Experiment with different numbers of qubits
2. Try different quantum circuit architectures
3. Collect your own dataset for specific objects
4. Fine-tune hyperparameters for better accuracy

For more details, see `README.md`.
