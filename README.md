# Person/Car/Dog/Bicycle Detector

This project runs a Flask web app that serves YOLO predictions from `models/best.pt`.
The browser page is `App/static/index.html`.

## Training Result

The trained model used by the app is:

```text
models/best.pt
```

Training output is stored in:

```text
runs/voc_ft
```

Final validation metrics from `runs/voc_ft/results.csv` at epoch 100:

| Metric | Value |
| --- | ---: |
| Precision | 0.93675 |
| Recall | 0.91203 |
| mAP@50 | 0.94969 |
| mAP@50-95 | 0.83199 |

Useful result images are also saved in `runs/voc_ft`, including `results.png`, `confusion_matrix.png`, `BoxPR_curve.png`, `BoxF1_curve.png`, and validation prediction samples.

## Workflow

```mermaid
flowchart TD
  dataset["VOC YOLO dataset"] --> train["Train YOLO model"]
  train --> model["models/best.pt"]
  model --> app["Flask web app"]
  image["Upload image"] --> app
  app --> result["Detection result"]
```

## Dataset

The model was trained on a YOLO-format VOC subset with four classes:

- `person`
- `car`
- `dog`
- `bicycle`

Dataset quantity:

| Split | Images |
| --- | ---: |
| Train | 21,601 |
| Validation | 3,571 |
| Test | 8,118 |
| **Total** | **33,290** |

[Download VOC YOLO subset from Google Drive](https://drive.google.com/file/d/1tWkzPXwTdR99vWJtogd4KDImGZihme4S/view?usp=sharing)

After downloading, place the files inside:

```text
voc_yolo_subset/images/
voc_yolo_subset/labels/
```

## Run with Docker

Build and start the container:

```bash
docker compose up --build
```

Open the app at:

```text
http://localhost:8000
```

Stop the app:

```bash
docker compose down
```

Uploaded images and prediction results are stored on your machine in:

```text
App/static/uploads
App/static/results
```

## Run without Docker

Install the Python packages:

```bash
pip install -r requirements.txt
```

Then run:

```bash
python App/App.py
```
