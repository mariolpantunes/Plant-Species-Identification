import os
import json

def filter_coco_dataset(input_json_path, output_json_path, image_dir):
    # Load JSON
    with open(input_json_path, 'r') as f:
        data = json.load(f)
    
    images = data["images"]
    annotations = data["annotations"]

    # IDs of images that have at least one annotation
    annotated_image_ids = {ann["image_id"] for ann in annotations}

    # Keep only images that have annotations
    filtered_images = [img for img in images if img["id"] in annotated_image_ids]

    # Map old image IDs to new ones
    id_mapping = {img["id"]: new_id for new_id, img in enumerate(filtered_images)}
    
    # Update image IDs
    for new_id, img in enumerate(filtered_images):
        img["id"] = new_id
    
    # Update annotations to match new image IDs
    filtered_annotations = []
    for ann in annotations:
        if ann["image_id"] in id_mapping:
            ann["image_id"] = id_mapping[ann["image_id"]]
            filtered_annotations.append(ann)

    # Keep track of used image filenames
    used_filenames = {img["file_name"] for img in filtered_images}

    # Remove files in directory that are NOT used in filtered COCO
    for fname in os.listdir(image_dir):
        if fname.lower().endswith(('.jpg', '.jpeg', '.png')) and fname not in used_filenames:
            file_path = os.path.join(image_dir, fname)
            try:
                os.remove(file_path)
                print(f"Deleted: {file_path}")
            except Exception as e:
                print(f"Error deleting {file_path}: {e}")

    # Save new JSON
    filtered_data = {
        "images": filtered_images,
        "annotations": filtered_annotations,
        "categories": data.get("categories", [])
    }

    with open(output_json_path, 'w') as f:
        json.dump(filtered_data, f, indent=4)
    
    print(f"\n✅ Filtered dataset saved to: {output_json_path}")

# Example usage
filter_coco_dataset("arbustos-to-add/dataset_final.json", "arbustos-to-add/dataset.json", "arbustos-to-add")
