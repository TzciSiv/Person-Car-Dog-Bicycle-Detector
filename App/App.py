from pathlib import Path
import math
import os
from flask import Flask, jsonify, request, send_from_directory, url_for
from werkzeug.utils import secure_filename
from inference import YoloPredictor


BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "static" / "uploads"
RESULT_DIR = BASE_DIR / "static" / "results"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = os.getenv("YOLO_MODEL", str(BASE_DIR.parent / "models" / "best.pt"))
DEVICE = os.getenv("DEVICE", "cpu")   # "cpu" or "0" for CUDA
CONF = float(os.getenv("CONF", "0.25"))
IOU = float(os.getenv("IOU", "0.7"))

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "bmp"}


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def form_float(name: str, default: float, minimum: float, maximum: float) -> float:
    try:
        value = float(request.form.get(name, default))
    except (TypeError, ValueError):
        return default
    if not math.isfinite(value):
        return default
    return min(max(value, minimum), maximum)


def create_app() -> Flask:
    app = Flask(
        __name__,
        static_folder="static",
    )

    predictor = YoloPredictor(
        model_path=MODEL_PATH,
        device=DEVICE,
        conf=CONF,
        iou=IOU,
    )

    @app.route("/", methods=["GET"])
    def index():
        # Serve the browser-facing app from App/static.
        return send_from_directory(app.static_folder, "index.html")

    @app.route("/predict", methods=["POST"])
    def predict():
        if "image" not in request.files:
            return jsonify({"error": "No image uploaded"}), 400

        file = request.files["image"]
        if file.filename == "":
            return jsonify({"error": "Empty filename"}), 400

        if not allowed_file(file.filename):
            return jsonify({"error": "Unsupported file type"}), 400

        filename = secure_filename(file.filename)
        in_path = UPLOAD_DIR / filename
        file.save(in_path)

        conf = form_float("conf", predictor.conf, 0.01, 1.0)
        iou = form_float("iou", predictor.iou, 0.0, 0.95)

        out_img, dets = predictor.predict_image(in_path, RESULT_DIR, conf=conf, iou=iou)

        rel = out_img.relative_to(BASE_DIR / "static")   
        annotated_url = url_for("static", filename=str(rel).replace("\\", "/"))

        return jsonify(
            {
                "annotated_image_url": annotated_url,
                "detections": dets,
            }
        )

    return app


if __name__ == "__main__":
    app = create_app()
    app.run(
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
        debug=os.getenv("FLASK_DEBUG", "0") == "1",
    )
