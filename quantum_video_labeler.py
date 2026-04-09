"""
Quantum Video Labeling System
A hybrid quantum-classical ML system for real-time object classification from webcam
"""

import cv2
import time
import argparse
from processing import VideoProcessor
import torch


def run(video_source: int = 0, model_path: str = None, device: str = 'cpu', use_demo: bool = True, use_detection: bool = True):
    """
    Run real-time video labeling
    Args:
        video_source: Camera index (0 for default webcam)
    """
    
    labeler = VideoProcessor(
        model_path=model_path,
        n_classes=10,
        device=device,
        use_demo_mode=use_demo,
        use_object_detection=use_detection
    )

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
        if labeler.use_object_detection:
            # Object detection mode: detect multiple objects with bounding boxes
            detections = labeler.predict_detections(frame)
            
            # Draw bounding boxes and labels
            # Sort by confidence (highest first) to show most confident detections
            sorted_detections = sorted(detections, key=lambda x: x['confidence'], reverse=True)
            
            for det in sorted_detections:
                bbox = det['bbox']
                label = det['label']
                conf = det['confidence']
                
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
            label, confidence = labeler.predict(frame)
            
            # Draw results on frame
            text = f"{label}: {confidence:.2%}"
            cv2.putText(frame, text, (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        # Calculate FPS
        fps_counter += 1
        if time.time() - fps_start_time > 1:
            fps = fps_counter / (time.time() - fps_start_time)
            cv2.putText(frame, f"FPS: {fps:.1f}", (10, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            fps_counter = 0
            fps_start_time = time.time()
        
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
    
    default_device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    parser = argparse.ArgumentParser(description='Quantum Video Labeler')
    parser.add_argument('--demo', action='store_true', default=True,
                       help='Use demo mode with pre-trained ResNet18 (default: True)')
    parser.add_argument('--hybrid', action='store_true', default=False,
                       help='Use hybrid quantum-classical model (requires training)')
    parser.add_argument('--model_path', type=str, default=None,
                       help='Path to trained model checkpoint')
    parser.add_argument('--device', type=str, default=default_device,
                       choices=['cpu', 'cuda'],
                       help=f'Device to use (default: {default_device})')
    parser.add_argument('--detection', action='store_true', default=True,
                       help='Use object detection with bounding boxes (default: True)')
    parser.add_argument('--classification', action='store_true', default=False,
                       help='Use classification mode (whole frame)')
    
    args = parser.parse_args()
    
    # Use hybrid mode if explicitly requested, otherwise use demo mode
    use_demo = not args.hybrid
    
    # Use detection mode unless classification is explicitly requested
    use_detection = not args.classification
    
    # Run video labeling
    run(video_source=0, model_path=args.model_path, device=args.device, use_demo=use_demo, use_detection=use_detection)


if __name__ == "__main__":
    main()
