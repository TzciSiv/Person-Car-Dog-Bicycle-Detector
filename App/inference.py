from pathlib import Path
from typing import Dict, List, Tuple
from ultralytics import YOLO


class YoloPredictor:
    def __init__(self, model_path: str, device: str = "cpu", conf: float = 0.25, iou: float = 0.7):
        self.model = YOLO(model_path)
        self.device = device
        self.conf = conf
        self.iou = iou

    def class_names(self) -> Dict[int, str]:
        return self.model.names

    def predict_image(
        self,
        image_path: Path,
        out_dir: Path,
        conf: float | None = None,
        iou: float | None = None,
        imgsz: int = 640,
    ) -> Tuple[Path, List[Dict]]:
       
        out_dir.mkdir(parents=True, exist_ok=True)

        conf = self.conf if conf is None else conf
        iou = self.iou if iou is None else iou

        results = self.model(
            source=str(image_path),
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            device=self.device,
            save=True,
            project=str(out_dir),
            name=".",
            exist_ok=True,
            verbose=False,
        )

        r = results[0]

        annotated = Path(r.save_dir) / Path(r.path).name

        dets: List[Dict] = []
        if r.boxes is not None and len(r.boxes) > 0:
            xyxy = r.boxes.xyxy.cpu().tolist()
            confs = r.boxes.conf.cpu().tolist()
            clses = r.boxes.cls.cpu().tolist()

            for (xmin, ymin, xmax, ymax), c, cid in zip(xyxy, confs, clses):
                cid = int(cid)
                dets.append(
                    {
                        "xmin": round(xmin, 2),
                        "ymin": round(ymin, 2),
                        "xmax": round(xmax, 2),
                        "ymax": round(ymax, 2),
                        "confidence": round(float(c), 4),
                        "class_id": cid,
                        "class_name": self.model.names.get(cid, str(cid)),
                    }
                )

        return annotated, dets
