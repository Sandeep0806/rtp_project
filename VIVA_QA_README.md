# Viva Questions and Answers - Quantum Video Labeling System

This file contains likely viva questions with concise, project-specific answers based on your implementation.

## 1) What is the main objective of this project?
**Answer:**  
The objective is to build a hybrid quantum-classical video labeling system that can process video frames and return semantic outputs (labels and/or detections). It combines deep learning for visual feature extraction and a variational quantum circuit for hybrid inference experiments, while also providing a practical FastAPI web interface for video upload and asynchronous result retrieval.

## 2) Why is this called a hybrid quantum-classical system?
**Answer:**  
It is hybrid because classical neural components and quantum components are used together in one inference pipeline. In hybrid mode, a classical CNN extracts image features, a quantum layer processes reduced features through a variational circuit, and a classical head maps quantum outputs to final class logits.

## 3) What are the major modules in your architecture?
**Answer:**  
The architecture has four layers:  
1. **Client Layer**: Browser UI for upload and result polling.  
2. **API Layer**: FastAPI endpoints for upload and status/result retrieval.  
3. **Processing Layer**: `VideoProcessor` for frame-wise prediction logic.  
4. **Model Layer**: Classical feature extractor, quantum layer, and classifier head (or TorchVision demo models).

## 4) Explain the end-to-end workflow after a user uploads a video.
**Answer:**  
When a video is uploaded to `POST /label-video/`, the backend stores it temporarily and creates a unique `result_id`. A background async task starts video processing. The frontend repeatedly calls `GET /results/{result_id}`. Once processing completes, status changes to `completed`, and per-frame outputs are returned to the UI.

## 5) Why did you use asynchronous background processing?
**Answer:**  
Video processing can take time and would block request handling if done synchronously. Using `asyncio.create_task(...)` keeps the API responsive, returns `result_id` immediately, and supports a better user experience through non-blocking polling.

## 6) What does the `VideoProcessor` class do?
**Answer:**  
`VideoProcessor` handles frame preprocessing, model inference, and frame-by-frame aggregation of results. It supports two operation styles: object detection mode (bounding boxes + class labels + confidences) and classification mode (single label + confidence per frame).

## 7) Which deep learning models are used in demo mode?
**Answer:**  
For object detection, it uses `fasterrcnn_resnet50_fpn` with COCO weights. For image classification, it uses pre-trained `resnet18` with ImageNet classes. This enables immediate usable predictions without requiring custom training.

## 8) What is the purpose of `ClassicalFeatureExtractor`?
**Answer:**  
It uses a pre-trained ResNet18 backbone (final FC layer removed) to extract high-level visual features from input frames. Those features are then dimension-adjusted for the quantum layer or downstream classification.

## 9) How is data passed from classical to quantum part?
**Answer:**  
Feature vectors are projected to `quantum_dim` using a linear layer (`quantum_prep`). The projected values are normalized with `tanh` and scaled by `pi` to fit angle-encoding-friendly ranges before being sent as circuit rotation inputs.

## 10) Describe your variational quantum circuit design.
**Answer:**  
The circuit uses angle encoding (`RY`) for input features, followed by trainable rotations (`RY`, `RZ`, `RX`) across multiple layers, and CNOT-based entanglement (including circular entanglement for more than two qubits). The outputs are expectation values of Pauli-Z measurements from each qubit.

## 11) Why are expectation values used as quantum outputs?
**Answer:**  
Expectation values are stable, differentiable scalar measurements suitable for hybrid training with PyTorch. They provide continuous outputs that are easy to feed into classical layers.

## 12) What are the default model hyperparameters?
**Answer:**  
Typical defaults are feature dimension 512, 4 qubits (`quantum_dim=4`), and 2 variational quantum layers. The classical head maps from quantum outputs to class logits through hidden layers.

## 13) Why do you freeze some classical parameters?
**Answer:**  
Freezing pre-trained feature extractor parameters reduces computation, memory usage, and overfitting risk on small datasets. It also stabilizes training so the hybrid head can learn faster.

## 14) How are detections filtered in object detection mode?
**Answer:**  
A confidence threshold (`detection_threshold = 0.8`) removes low-confidence predictions. The code also validates class indices and excludes background/invalid labels to avoid noisy outputs.

## 15) What are the API endpoints and their purposes?
**Answer:**  
- `GET /` returns the web interface.  
- `POST /label-video/` uploads a video and starts background processing.  
- `GET /results/{result_id}` returns status (`processing/completed/failed`) and results or error details.

## 16) How is temporary file management handled?
**Answer:**  
Uploaded videos are saved to a temp path, processed, and removed in a `finally` block. This ensures cleanup even when exceptions occur.

## 17) How do you handle failures during processing?
**Answer:**  
Exceptions are caught in the background task, status is marked `failed`, and an error message is stored in the results structure. This lets clients detect and display processing errors gracefully.

## 18) Why use in-memory dictionaries (`results_db`, `status_db`)?
**Answer:**  
They offer a simple prototype-friendly state store for fast development. For production, this should be replaced with persistent storage such as Redis/PostgreSQL for durability and scalability.

## 19) What are limitations of the current implementation?
**Answer:**  
Main limitations include in-memory state loss on restart, CPU-bound quantum simulation overhead, no authentication/rate limits, and potential scaling limits for concurrent large video uploads.

## 20) How can this be improved for production use?
**Answer:**  
Use a task queue (Celery/RQ), persistent DB, object storage for videos, structured logging/monitoring, authentication, and horizontal worker scaling. Also add model versioning and robust test coverage.

## 21) Why is quantum simulation slower than standard deep models?
**Answer:**  
State-vector simulation complexity grows rapidly with qubit count, and each frame may require multiple circuit evaluations. This makes CPU simulation expensive compared to pure classical inference.

## 22) How would you evaluate this project experimentally?
**Answer:**  
I would measure per-frame latency, end-to-end processing time, throughput, accuracy metrics (top-1/top-5 for classification, mAP for detection), and compare hybrid vs classical baselines under identical datasets and hardware.

## 23) What is your contribution in system design terms?
**Answer:**  
The key contribution is integrating a complete practical stack: UML-driven architecture design, asynchronous FastAPI serving, frame-level inference pipeline, and a hybrid quantum-classical model path in one deployable project.

## 24) If asked “Why quantum here?”, what is your best academic answer?
**Answer:**  
This project investigates whether parameterized quantum feature transformations can provide useful representations when combined with classical vision encoders. It is an exploratory hybrid ML study, not a claim of universal speedup over classical methods.

## 25) What viva defense points should you remember?
**Answer:**  
1. Clearly separate **demo classical mode** and **hybrid mode**.  
2. Explain why async processing is essential for UX.  
3. Be honest about prototype constraints (in-memory state, scaling).  
4. Emphasize architecture clarity and modularity (`VideoProcessor`, model layers, API endpoints).  
5. Present future roadmap: persistence, queue workers, stronger evaluation, and optional real quantum hardware backends.

---

## Quick 60-Second Pitch (for viva opening)
This project is a hybrid quantum-classical video labeling system with a web interface and FastAPI backend. Users upload videos, and background tasks process them frame by frame. In demo mode, the system uses pre-trained TorchVision models for robust object detection/classification. In hybrid mode, it uses a ResNet-based feature extractor, a variational quantum circuit for feature transformation, and a classical classifier head. The system returns structured per-frame results through polling endpoints. Architecturally, it is modular, asynchronous, and well documented with UML diagrams, making it easy to explain, extend, and evaluate. The current version is a research-oriented prototype, with clear production upgrade paths such as persistent storage, distributed workers, and stronger benchmarking.
