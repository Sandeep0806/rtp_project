# Next Steps - Installation & Usage Guide

## Step 1: Install Dependencies

Open your terminal and run:

```bash
cd /Users/sandeeepkokkonda/sandeep_contum
pip3 install -r requirements.txt
```

**If you get permission errors**, try one of these:

### Option A: Install with --user flag
```bash
pip3 install --user -r requirements.txt
```

### Option B: Use a virtual environment (Recommended)
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

**Note:** With virtual environment, remember to activate it each time:
```bash
source venv/bin/activate
```

---

## Step 2: Test the Installation

Verify everything works:

```bash
python3 example.py
```

You should see:
- ✓ Feature extraction example
- ✓ Quantum circuit example  
- ✓ Full model forward pass example

---

## Step 3: Run the Video Labeler

Start the real-time video labeling:

```bash
python3 quantum_video_labeler.py
```

**What happens:**
- Your webcam opens automatically
- Objects in view will be classified in real-time
- Labels appear on screen with confidence scores
- Press `q` to quit

**Note:** The model starts with random weights, so predictions may not be accurate. For better results, see Step 4.

---

## Step 4: Train Your Own Model (Optional)

### 4a. Prepare Your Dataset

Organize images like this:

```
data/
  train/
    cup/
      image1.jpg
      image2.jpg
    bottle/
      image1.jpg
    keyboard/
      ...
  val/
    cup/
      image1.jpg
    bottle/
      ...
```

You can create the structure automatically:
```bash
python3 -c "from utils import prepare_data_structure; prepare_data_structure()"
```

### 4b. Train the Model

```bash
python3 train.py --data_dir ./data --epochs 20 --batch_size 32
```

**Training options:**
- `--data_dir`: Path to your dataset (default: `./data`)
- `--epochs`: Number of training epochs (default: 20)
- `--batch_size`: Batch size (default: 32)
- `--device`: `cpu` or `cuda` (default: `cpu`)

The best model will be saved as `best_model.pth`.

### 4c. Use Your Trained Model

Edit `quantum_video_labeler.py` around line 280:

```python
labeler = VideoLabeler(
    model_path='best_model.pth',  # Add this
    n_classes=10,
    device='cpu'
)
```

Then run the video labeler again.

---

## Troubleshooting

### Issue: "pip: command not found"
**Solution:** Use `pip3` or `python3 -m pip`

### Issue: Permission errors
**Solution:** Use `--user` flag or virtual environment

### Issue: Webcam not working
**Solution:** 
- Check camera permissions in System Preferences
- Try different camera index: Change `video_source=0` to `video_source=1` in the code

### Issue: Slow performance
**Solution:** 
- This is normal - quantum simulation is computationally intensive
- Expect 1-5 FPS on CPU
- For faster inference, reduce qubits/layers in the model

---

## Quick Reference

| Task | Command |
|------|---------|
| Install dependencies | `pip3 install -r requirements.txt` |
| Test installation | `python3 example.py` |
| Run video labeler | `python3 quantum_video_labeler.py` |
| Train model | `python3 train.py --data_dir ./data --epochs 20` |
| Create data structure | `python3 -c "from utils import prepare_data_structure; prepare_data_structure()"` |

---

## What's Next?

Once you have everything running:
1. ✅ Experiment with different numbers of qubits
2. ✅ Try different quantum circuit architectures
3. ✅ Collect your own dataset for specific objects
4. ✅ Fine-tune hyperparameters for better accuracy
5. ✅ Explore quantum circuit visualization with `utils.py`

---

## Need Help?

- Check `README.md` for detailed documentation
- Check `QUICKSTART.md` for quick reference
- Review code comments in the Python files

Happy quantum computing! 🚀
