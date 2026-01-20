"""
COCO class names for object detection
Official COCO dataset categories (80 classes)
"""

# Official COCO class names - indices match torchvision Faster R-CNN output
# Background is 0, classes 1-91 (some indices unused)
COCO_INSTANCE_CATEGORY_NAMES = [
    '__background__',  # 0
    'person',          # 1
    'bicycle',        # 2
    'car',            # 3
    'motorcycle',     # 4
    'airplane',       # 5
    'bus',            # 6
    'train',          # 7
    'truck',          # 8
    'boat',           # 9
    'traffic light',  # 10
    'fire hydrant',   # 11
    'N/A',            # 12 - unused
    'stop sign',      # 13
    'parking meter',  # 14
    'bench',          # 15
    'bird',           # 16
    'cat',            # 17
    'dog',            # 18
    'horse',          # 19
    'sheep',          # 20
    'cow',            # 21
    'elephant',       # 22
    'bear',           # 23
    'zebra',          # 24
    'giraffe',        # 25
    'N/A',            # 26 - unused
    'backpack',       # 27
    'umbrella',       # 28
    'N/A',            # 29 - unused
    'N/A',            # 30 - unused
    'handbag',        # 31
    'tie',            # 32
    'suitcase',       # 33
    'frisbee',        # 34
    'skis',           # 35
    'snowboard',      # 36
    'sports ball',    # 37
    'kite',           # 38
    'baseball bat',   # 39
    'baseball glove', # 40
    'skateboard',     # 41
    'surfboard',      # 42
    'tennis racket',  # 43
    'bottle',         # 44
    'N/A',            # 45 - unused
    'wine glass',     # 46
    'cup',            # 47
    'fork',           # 48
    'knife',          # 49
    'spoon',          # 50
    'bowl',           # 51
    'banana',         # 52
    'apple',          # 53
    'sandwich',       # 54
    'orange',         # 55
    'broccoli',       # 56
    'carrot',         # 57
    'hot dog',        # 58
    'pizza',          # 59
    'donut',          # 60
    'cake',           # 61
    'chair',          # 62
    'couch',          # 63
    'potted plant',   # 64
    'bed',            # 65
    'N/A',            # 66 - unused
    'dining table',   # 67
    'N/A',            # 68 - unused
    'N/A',            # 69 - unused
    'toilet',         # 70
    'N/A',            # 71 - unused
    'tv',             # 72
    'laptop',         # 73
    'mouse',          # 74
    'remote',         # 75
    'keyboard',       # 76
    'cell phone',     # 77
    'microwave',      # 78
    'oven',           # 79
    'toaster',        # 80
    'sink',           # 81
    'refrigerator',   # 82
    'N/A',            # 83 - unused
    'book',           # 84
    'clock',          # 85
    'vase',           # 86
    'scissors',       # 87
    'teddy bear',     # 88
    'hair drier',     # 89
    'toothbrush'      # 90
]


def get_coco_class_names():
    """Return COCO class names list"""
    return COCO_INSTANCE_CATEGORY_NAMES.copy()


def get_class_name(label_idx):
    """Get class name by index, returns 'unknown' if index invalid"""
    if 0 <= label_idx < len(COCO_INSTANCE_CATEGORY_NAMES):
        name = COCO_INSTANCE_CATEGORY_NAMES[label_idx]
        if name == 'N/A' or name == '__background__':
            return None
        return name
    return None


# Create a mapping for quick lookup (excluding background and N/A)
VALID_CLASS_NAMES = {i: name for i, name in enumerate(COCO_INSTANCE_CATEGORY_NAMES) 
                     if name != '__background__' and name != 'N/A'}
