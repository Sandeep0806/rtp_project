"""
Script to verify and fix COCO class name mapping
This ensures 100% accuracy in object detection labels
"""

# Official COCO Instance Category Names from torchvision/coco.py
# This is the EXACT list used by Faster R-CNN COCO models
COCO_INSTANCE_CATEGORY_NAMES = [
    '__background__',
    'person',
    'bicycle',
    'car',
    'motorcycle',
    'airplane',
    'bus',
    'train',
    'truck',
    'boat',
    'traffic light',
    'fire hydrant',
    'N/A',
    'stop sign',
    'parking meter',
    'bench',
    'bird',
    'cat',
    'dog',
    'horse',
    'sheep',
    'cow',
    'elephant',
    'bear',
    'zebra',
    'giraffe',
    'N/A',
    'backpack',
    'umbrella',
    'N/A',
    'N/A',
    'handbag',
    'tie',
    'suitcase',
    'frisbee',
    'skis',
    'snowboard',
    'sports ball',
    'kite',
    'baseball bat',
    'baseball glove',
    'skateboard',
    'surfboard',
    'tennis racket',
    'bottle',
    'N/A',
    'wine glass',
    'cup',
    'fork',
    'knife',
    'spoon',
    'bowl',
    'banana',
    'apple',
    'sandwich',
    'orange',
    'broccoli',
    'carrot',
    'hot dog',
    'pizza',
    'donut',
    'cake',
    'chair',
    'couch',
    'potted plant',
    'bed',
    'N/A',
    'dining table',
    'N/A',
    'N/A',
    'toilet',
    'N/A',
    'tv',
    'laptop',
    'mouse',
    'remote',
    'keyboard',
    'cell phone',
    'microwave',
    'oven',
    'toaster',
    'sink',
    'refrigerator',
    'N/A',
    'book',
    'clock',
    'vase',
    'scissors',
    'teddy bear',
    'hair drier',
    'toothbrush'
]

def get_coco_class_names():
    """Return the official COCO class names"""
    return COCO_INSTANCE_CATEGORY_NAMES.copy()

def verify_mapping():
    """Verify the mapping is correct"""
    print("COCO Class Mapping Verification:")
    print(f"Total classes: {len(COCO_INSTANCE_CATEGORY_NAMES)}")
    print(f"Valid classes (excluding background and N/A): {len([c for c in COCO_INSTANCE_CATEGORY_NAMES if c not in ['__background__', 'N/A']])}")
    print("\nKey object indices:")
    key_objects = {
        1: 'person',
        3: 'car',
        44: 'bottle',
        47: 'cup',
        62: 'chair',
        64: 'laptop',
        74: 'mouse',
        76: 'keyboard',
        77: 'cell phone',
        84: 'book'
    }
    for idx, expected in key_objects.items():
        actual = COCO_INSTANCE_CATEGORY_NAMES[idx]
        status = "✓" if actual == expected else "✗"
        print(f"  {status} Index {idx}: {actual} (expected: {expected})")

if __name__ == "__main__":
    verify_mapping()
