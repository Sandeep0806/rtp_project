#!/bin/bash

# Installation script for Quantum Video Labeling System
# Run this in your terminal: bash install.sh

echo "Installing dependencies for Quantum Video Labeling System..."
echo ""

# Try pip3 first
if command -v pip3 &> /dev/null; then
    echo "Using pip3 to install packages..."
    pip3 install -r requirements.txt
elif command -v python3 -m pip &> /dev/null; then
    echo "Using python3 -m pip to install packages..."
    python3 -m pip install -r requirements.txt
else
    echo "Error: pip3 or python3 -m pip not found"
    echo "Please install pip first: python3 -m ensurepip --upgrade"
    exit 1
fi

echo ""
echo "Installation complete!"
echo ""
echo "To test the installation, run:"
echo "  python3 example.py"
echo ""
echo "To run the video labeler:"
echo "  python3 quantum_video_labeler.py"
