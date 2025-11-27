import os
import json
import cv2
from detectron2.config import get_cfg
from detectron2.engine import DefaultPredictor
from detectron2 import model_zoo
from detectron2.utils.visualizer import Visualizer
from detectron2.data import MetadataCatalog

# Paths and settings
image_dir = "arbustos-to-add"  # Path to your new, unlabeled images
output_json = f"{image_dir}/new_dataset_annotations.json"
model_weights = "model-scrum/model_final_6.pth"
max_bboxes_per_image = 4  # Maximum number of bounding boxes per image
iou_threshold = 0.7  # Overlap threshold to suppress lower confidence boxes

# Load model configuration
cfg = get_cfg()
cfg.merge_from_file(model_zoo.get_config_file("COCO-Detection/faster_rcnn_R_50_FPN_3x.yaml"))
cfg.MODEL.WEIGHTS = model_weights
cfg.MODEL.ROI_HEADS.NUM_CLASSES = 4
cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.5

# Initialize predictor
predictor = DefaultPredictor(cfg)

# Metadata
MetadataCatalog.get("train_dataset").thing_classes = ["arbustos", "gramineas", "leguminosas", "outras"]
metadata = MetadataCatalog.get("train_dataset")

# COCO dataset structure
coco_output = {
    "images": [],
    "annotations": [],
    "categories": [
        {"id": 1, "name": "arbustos"},
        {"id": 2, "name": "gramineas"},
        {"id": 3, "name": "leguminosas"},
        {"id": 4, "name": "outras"}
    ]
}

annotation_id = 0

def calculate_iou(boxA, boxB):
    """
    Calculate Intersection over Union (IoU) between two bounding boxes.
    Each box is in [x_min, y_min, x_max, y_max] format.
    """
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    # Compute the intersection area
    inter_area = max(0, xB - xA) * max(0, yB - yA)

    # Compute the area of both bounding boxes
    boxA_area = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxB_area = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    # Compute the IoU
    iou = inter_area / float(boxA_area + boxB_area - inter_area)
    return iou

def suppress_overlapping_boxes(predictions, iou_threshold):
    """
    Perform non-maximum suppression (NMS) to filter overlapping boxes.
    Keeps only the highest confidence box for each overlap group.
    """
    keep = []
    for i, (boxA, scoreA, classA) in enumerate(predictions):
        discard = False
        for j, (boxB, scoreB, classB) in enumerate(predictions):
            if i == j:
                continue
            # Calculate IoU and suppress the lower-confidence box
            if calculate_iou(boxA, boxB) > iou_threshold:
                if scoreA < scoreB:
                    discard = True
                    break
        if not discard:
            keep.append((boxA, scoreA, classA))
    return keep

# Process each image
for image_id, image_name in enumerate(sorted(os.listdir(image_dir))):
    image_path = os.path.join(image_dir, image_name)
    image = cv2.imread(image_path)
    if image is None:
        print(f"Could not read image: {image_path}")
        continue

    # Inference
    outputs = predictor(image)
    instances = outputs["instances"].to("cpu")

    # Add image info
    coco_output["images"].append({
        "id": image_id,
        "file_name": image_name,
        "width": image.shape[1],
        "height": image.shape[0]
    })

    # Sort predictions by confidence score (descending order)
    predictions = sorted(zip(instances.pred_boxes, instances.scores, instances.pred_classes),
                         key=lambda x: x[1], reverse=True)

    # Apply Non-Maximum Suppression (NMS) to remove overlapping boxes
    filtered_predictions = suppress_overlapping_boxes(predictions, iou_threshold)

    for box, score, pred_class in filtered_predictions[:max_bboxes_per_image]:
        if score < 0.5:  # Confidence threshold
            continue

        x_min, y_min, x_max, y_max = box.numpy()
        width = x_max - x_min
        height = y_max - y_min

        # Debug: Print bounding box information
        print(f"Bounding box for image {image_id}, annotation {annotation_id}")
        print(f"  Class: {MetadataCatalog.get('train_dataset').thing_classes[pred_class]}")
        print(f"  Score: {score:.4f}")
        print(f"  BBox: [{x_min}, {y_min}, {width}, {height}]")

        # Add annotation to COCO output
        coco_output["annotations"].append({
            "id": annotation_id,
            "image_id": image_id,
            "category_id": int(pred_class) + 1,  # Shift category_id to start from 1
            "bbox": [float(x_min), float(y_min), float(width), float(height)],
            "score": float(score),
            "area": float(width * height),
            "iscrowd": 0
        })
        annotation_id += 1

# Save generated annotations
with open(output_json, "w") as f:
    json.dump(coco_output, f, indent=4)

print(f"COCO dataset saved to {output_json}")

cv2.destroyAllWindows()
