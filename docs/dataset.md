# Dataset and sample-image provenance

## Selected dataset

Seynnes, O.; Cronin, N. (2019). *Data for: Simple Muscle Architecture Analysis (SMA): an ImageJ macro tool to automate measurements in B-mode ultrasound scans*. Mendeley Data, Version 2. DOI: https://doi.org/10.17632/dpmf9bz8pt.2

Official page: https://data.mendeley.com/datasets/dpmf9bz8pt/2

The dataset page describes anonymized B-mode scans of gastrocnemius medialis (sample sets A and B) and tibialis anterior (sample set C). The listed licence is Creative Commons Attribution 4.0 International (CC BY 4.0).

## Local sample procedure

1. Download the archive from the official dataset page.
2. Extract locally; do not commit the full archive.
3. Select one representative B-mode image.
4. Confirm that it contains no names, dates of birth, accession numbers, burned-in identifiers, or other identifying overlays.
5. Record the exact archive and filename selected.
6. Place the image under `data/sample/` only if redistribution with CC BY 4.0 attribution is appropriate.
7. Include the dataset citation and licence attribution in this file and the README.

## Attribution

Dataset: Seynnes, O., & Cronin, N. (2019), Mendeley Data, Version 2, DOI 10.17632/dpmf9bz8pt.2, CC BY 4.0.

Licence text: https://creativecommons.org/licenses/by/4.0/

## Important distinction

The current YOLO11n model is COCO-pretrained. Running it on this image only tests image ingestion, preprocessing, TensorRT execution, and output handling. It does not validate ultrasound detection, segmentation, or diagnosis.
