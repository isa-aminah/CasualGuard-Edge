# Auto-rickshaw Detection — Video-Level Experiment V2

## Objective
Train and evaluate a one-class YOLO26n auto-rickshaw detector using a video-level dataset split.

## Dataset
- Total images: 102
- Total annotated objects: 133
- Training: 26 images, 31 objects, 6 videos
- Validation: 9 images, 20 objects, 3 videos
- Held-out test: 67 images, 82 objects, 7 videos
- Video overlap between splits: None
- Class: Auto-rickshaw

## Training configuration
- Initial weights: yolo26n.pt
- Image size: 640
- Batch size: 4
- Maximum epochs: 100
- Early stopping patience: 20
- Device: NVIDIA GeForce RTX 2050, 4 GB
- Python: 3.11.0
- PyTorch: 2.14.1+cu126
- Ultralytics: 8.4.198

## Training outcome
- Completed epochs: 54
- Best epoch: 34
- Early stopping: Yes
- Best checkpoint: weights/best.pt

## Validation metrics
- Images: 9
- Ground-truth objects: 20
- Precision: 0.782
- Recall: 0.538
- mAP50: 0.570
- mAP50-95: 0.269

## Limitations
- Very small training set: 26 images and 31 objects.
- Validation set contains only 9 images and 20 objects.
- Results are preliminary and may vary substantially with additional data.
- Test set has not yet been evaluated in this experiment.
- Video-level separation prevents source-video overlap across splits.

## Next step
Evaluate the selected best checkpoint once on the held-out test set.

## Held-out test evaluation

- Test images: 67
- Ground-truth objects: 82
- Source videos: 7
- Precision: 0.750
- Recall: 0.623
- mAP50: 0.749
- mAP50-95: 0.417
- Preprocessing: 1.5 ms/image
- Inference: 6.0 ms/image
- Postprocessing: 1.0 ms/image
- Test source videos were excluded from training and validation.

## Interpretation
The video-separated evaluation provides a more realistic preliminary
assessment than the original image-level random split. The small
training dataset limits generalisation, and further annotation and
evaluation on additional independent videos are required.

The held-out test set must not be used for model tuning or training.
