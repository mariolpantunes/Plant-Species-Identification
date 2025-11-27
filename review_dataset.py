import os
import json
import cv2
from detectron2.utils.visualizer import Visualizer
from detectron2.data import MetadataCatalog
import copy

# Paths
image_dir = "dataset-v1/dataset-images"
input_json = f"{image_dir}/new_dataset_annotations.json"
output_json = f"{image_dir}/corrected_annotations.json"
progress_file = f"{image_dir}/review_progress.json"

# Metadata
categories = ["arbustos", "gramineas", "leguminosas", "outras"]
MetadataCatalog.get("train_dataset").thing_classes = categories
metadata = MetadataCatalog.get("train_dataset")

# Function to load annotations (prioritize corrected version)
if os.path.exists(output_json):
    print(f"Loading existing corrections from: {output_json}")
    with open(output_json, "r") as f:
        coco_data = json.load(f)
else:
    print(f"Loading original annotations from: {input_json}")
    with open(input_json, "r") as f:
        coco_data = json.load(f)

# Create a copy of the annotations to modify
corrected_annotations = copy.deepcopy(coco_data)

# Map image_id to image info for easy lookup
image_lookup = {img["id"]: img for img in coco_data["images"]}

# Resize parameters
display_width = 1000
display_height = 800

print("Controls: ")
print("   1-4 -> change category")
print("   d   -> delete current bounding box")
print("   n   -> move to the next bounding box")
print("   q   -> quit and save")

# Load progress (if exists)
if os.path.exists(progress_file):
    with open(progress_file, "r") as f:
        progress_data = json.load(f)
    last_reviewed_image_id = progress_data.get("last_reviewed_image_id", -1)
    print(f"Resuming from image ID: {last_reviewed_image_id + 1}")
else:
    last_reviewed_image_id = -1

def reassign_annotation_ids():
    """ Ensure annotation IDs are continuous and unique. """
    for idx, ann in enumerate(corrected_annotations["annotations"]):
        ann["id"] = idx


#
images_to_review = ["IMG_0003.JPG","IMG_0002.JPG","IMG_20250224_100328.jpg", "IMG_20250224_100329.jpg"]

# Process each image starting from the last reviewed point
for image_id, image_info in image_lookup.items():
    if image_id < last_reviewed_image_id:
        continue  # Skip already reviewed images

    print(image_info["file_name"])
    if image_info["file_name"] not in images_to_review:
        continue

    image_path = os.path.join(image_dir, image_info["file_name"])
    image = cv2.imread(image_path)

    # Display category options once per image
    print("\nCategory Options:")
    for i, category in enumerate(categories, start=1):
        print(f"  {i}: {category}")

    if image is None:
        print(f"Image not found: {image_path}")
        continue

    # Find annotations for this image (from corrected_annotations!)
    image_annotations = [ann for ann in corrected_annotations["annotations"] if ann["image_id"] == image_id]

    print(f"\nShowing image ({image_id}): {image_info['file_name']} ({len(image_annotations)} annotations)")

    for ann in image_annotations[:]:  # Iterate over a copy for safe deletion
        # Draw bounding boxes with current class
        v = Visualizer(image[:, :, ::-1], metadata=metadata, scale=1.0)
        bbox = ann["bbox"]
        x, y, w, h = bbox
        class_id = ann["category_id"] - 1  # Convert to zero-indexed
        v.draw_box([x, y, x + w, y + h], edge_color="red", line_style="solid")
        v.draw_text(f"{categories[class_id]}", (x, y), color="red")

        print(f"Current category: {categories[class_id]} (1-4 to change, 'd' to delete)")

        # Get the image and resize it for display
        display_image = v.get_output().get_image()[:, :, ::-1]
        display_image = cv2.resize(display_image, (display_width, display_height))

        cv2.imshow("Correcting Bounding Boxes", display_image)

        while True:
            key = cv2.waitKey(0) & 0xFF

            # Update class based on key press (1-4)
            if key in [ord('1'), ord('2'), ord('3'), ord('4')]:
                new_class_id = int(chr(key)) - 1
                ann["category_id"] = new_class_id + 1  # Back to COCO 1-based indexing
                print(f"Changed category to: {categories[new_class_id]}")
                break

            # Delete current bounding box
            elif key == ord('d'):
                corrected_annotations["annotations"].remove(ann)
                print("Bounding box deleted.")
                break

            # Move to next bounding box
            elif key == ord('n'):
                break

            # Quit early and save progress
            elif key == ord('q'):
                print("Exiting and saving corrections...")

                # Reassign IDs to maintain continuity
                reassign_annotation_ids()

                # Save updated annotations
                with open(output_json, "w") as f:
                    json.dump(corrected_annotations, f, indent=4)

                # Save progress
                with open(progress_file, "w") as f:
                    json.dump({"last_reviewed_image_id": image_id}, f)

                cv2.destroyAllWindows()
                exit(0)

    # Update progress after completing an image
    with open(progress_file, "w") as f:
        json.dump({"last_reviewed_image_id": image_id}, f)

cv2.destroyAllWindows()

# Reassign IDs to maintain continuity
reassign_annotation_ids()

# Save the corrected annotations
with open(output_json, "w") as f:
    json.dump(corrected_annotations, f, indent=4)

# Reset progress once review is complete
if os.path.exists(progress_file):
    os.remove(progress_file)

print(f"Corrected annotations saved to: {output_json}")
print("Review process completed. Progress reset.")