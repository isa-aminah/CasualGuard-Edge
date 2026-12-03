# CAUSALGUARD-EDGE
## Experiment 01: Auto-rickshaw Detection using YOLO26n

### 1. Objective
Develop a custom YOLO-based detector to identify Indian auto-rickshaws, addressing their misclassification as buses or trucks by a standard pretrained detector.

### 2. Dataset
- Source: Roboflow
- Manually annotated images: 102
- Training images: 71
- Validation images: 20
- Testing images: 11
- Classes: Auto-rickshaw (single class)
- Annotation format: YOLO
- Image size: 640 x 640

### 3. Model and Environment
- Architecture: YOLO26n
- Initial weights: yolo26n.pt
- Framework: Ultralytics 8.4.198
- Python: 3.11.0
- PyTorch: 2.14.1+cu126
- GPU: NVIDIA GeForce RTX 2050 (4 GB)
- Batch size: 4
- Maximum epochs: 50
- Early stopping patience: 12

### 4. Training Results
- Epochs completed: 41
- Best epoch: 29
- Training completed successfully.
- Best checkpoint: weights/best.pt

### 5. Validation Results
- Precision: 0.875
- Recall: 0.747
- mAP50: 0.856
- mAP50-95: 0.571
- Validation images: 20
- Ground-truth instances: 24

### 6. Independent Test Results
- Test images: 11
- Ground-truth instances: 14
- Precision: 0.913
- Recall: 0.857
- mAP50: 0.856
- mAP50-95: 0.617

### 7. Inference
- Test images processed: 11
- Average inference time: approximately 15 ms/image
- Predicted detections: 14
- Images with at least one prediction: 10

### 8. Limitations
- The dataset is relatively small.
- The test set contains only 11 images and 14 objects.
- Results require evaluation on a larger and more diverse dataset.
- The image-level split may allow visually similar frames from the same source video to occur across splits.
- Real-world generalisation has not yet been established.

### 9. Next Work
1. Generate candidate predictions on additional images.
2. Manually verify and correct predicted annotations.
3. Expand the dataset with diverse auto-rickshaw examples.
4. Evaluate using a source-video-separated test set.
5. Integrate the auto-rickshaw class into the final six-class detector.

### 10. Reproducibility
Training command and original training outputs are preserved in this evidence directory.
