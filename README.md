# Plant Species Detection Scripts

## Overview

This repository contains Python scripts used for creating, reviewing, and training an object detection model focused on classifying plant species. The scripts handle annotation generation (using a pre-trained Detectron2 model), manual review, and dataset cleanup.

**Note:** This repository contains the code scripts only. The full dataset must be obtained separately (e.g., from the associated [Zenodo repository](https://doi.org/10.5281/zenodo.17741074)).

## Citation and DOI

If you use this code or the associated dataset in your research or application, please cite the dataset using the following DOI:

**[https://doi.org/10.5281/zenodo.17741074](https://doi.org/10.5281/zenodo.17741074)**

---

## Licensing

The code scripts in this repository are licensed under the **MIT License**. The full text is available in the `LICENSE` file.

The **Dataset Content** (images and annotations, located externally) is published under the **Creative Commons Attribution 4.0 International (CC BY 4.0) License** via Zenodo for open re-use.

---

## Authors and Contributors

* **Primary Contact:** Rafael Curado
* **Contributor 3:** [Pedro Gonçalves](mailto:Gonçalves) [0000-0002-7696-4231](https://orcid.org/0000-0002-7696-4231)
* **Contributor 3:** [Mário Antunes](mailto:Gonçalves) [0000-0002-6504-9441](https://orcid.org/0000-0002-6504-9441)

## Funding and Acknowledgements

* **Acknowledgements:** This work is funded by national funds through FCT – Fundação para a Ciência e a Tecnologia, I.P., and, when eligible, co-funded by EU funds under project/support UID/50008/2025 – Instituto de Telecomunicações, with DOI identifier - https://doi.org/10.54499/UID/50008/2025

---

## Script Descriptions and Execution Sequence

To prepare and refine a new set of images for the dataset, follow the steps below. The paths referenced are assumed to exist in your local environment.

| Script Name | Purpose |
| :--- | :--- |
| `train_detectron2.py` | **Model Training & Eval:** Trains a Detectron2 model (Faster R-CNN R50 FPN) on the prepared dataset split into `_train.json` and `_test.json`. |
| `create_dataset.py` | **Annotation Generation:** Uses a pre-trained model (`model-scrum/model_final_6.pth`) to automatically generate initial COCO annotations for images in the `arbustos-to-add/` directory. |
| `review_dataset.py` | **Manual Review Tool:** Provides a simple interface to manually review the generated annotations (change class, delete box, or skip). Saves corrected JSON. |
| `remove_unannotated.py` | **Cleanup Utility:** Removes unannotated images from the source directory (`arbustos-to-add/`) and creates a final, filtered COCO JSON file. |

### Sample Execution Workflow

1.  **Automated Annotation:** Generates initial bounding boxes and classes for new images.

    ```bash
    python create_dataset.py
    ```

2.  **Manual Review (Correction):** Check predictions and correct/delete annotations.

    ```bash
    python review_dataset.py
    ```

3.  **Cleanup:** Filter the final JSON and remove unused images from the staging folder.

    ```bash
    python remove_unannotated.py
    ```
---

## Repository Structure

```text
.
├── LICENSE                       # MIT License for the scripts
├── README.md                     # This documentation file
├── requirements.txt              # Python dependencies
├── CITATION.cff                  # Citation metadata file
├── create_dataset.py             # Script to generate annotations
├── remove_unannotated.py         # Script to clean up unannotated images
├── review_dataset.py             # Script for manual annotation review
└── train_detectron2.py           # Script for model training/evaluation
```