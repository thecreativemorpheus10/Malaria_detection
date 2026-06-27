import json
import os
from datetime import datetime
from io import BytesIO
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from flask import Flask, jsonify, request, send_file, send_from_directory
from fpdf import FPDF
from PIL import Image
from torchvision import models, transforms
from werkzeug.utils import secure_filename

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_model.pth"
LOG_FILE = BASE_DIR / "prediction_log.json"
IMAGE_LOG_DIR = BASE_DIR / "detected_images"
DATASET_DIR = BASE_DIR / "data" / "cell_images"

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}
CLASSES = ["Parasitized", "Uninfected"]

IMAGE_LOG_DIR.mkdir(exist_ok=True)

app = Flask(__name__, static_folder=str(BASE_DIR), static_url_path="")

transform = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def load_log():
    if not LOG_FILE.exists():
        return []

    with LOG_FILE.open("r", encoding="utf-8") as f:
        try:
            data = json.load(f)
            return data if isinstance(data, list) else []
        except json.JSONDecodeError:
            return []


def save_log(log):
    with LOG_FILE.open("w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)


def build_model():
    model = models.resnet50(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(0.4),
        nn.Linear(256, 2),
    )
    state_dict = torch.load(MODEL_PATH, map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()
    return model


MODEL = build_model()


def predict_image(image: Image.Image):
    tensor = transform(image).unsqueeze(0)
    with torch.no_grad():
        outputs = MODEL(tensor)
        probs = torch.softmax(outputs, dim=1)[0]

    idx = probs.argmax().item()
    return {
        "result": CLASSES[idx],
        "confidence": float(probs[idx].item()),
        "parasitized_prob": float(probs[0].item()),
        "uninfected_prob": float(probs[1].item()),
    }


def summarize(log):
    total = len(log)
    parasitized = sum(1 for r in log if r.get("result") == "Parasitized")
    uninfected = total - parasitized
    avg_confidence = sum(float(r.get("confidence", 0)) for r in log) / total if total else 0

    return {
        "total": total,
        "parasitized": parasitized,
        "uninfected": uninfected,
        "avg_confidence": avg_confidence,
    }


def dataset_details():
    infected_dir = DATASET_DIR / "Parasitized"
    uninfected_dir = DATASET_DIR / "Uninfected"

    infected = len(list(infected_dir.glob("*"))) if infected_dir.exists() else 0
    uninfected = len(list(uninfected_dir.glob("*"))) if uninfected_dir.exists() else 0
    total = infected + uninfected

    model_updated_at = (
        datetime.fromtimestamp(MODEL_PATH.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
        if MODEL_PATH.exists()
        else "N/A"
    )

    return {
        "architecture": "ResNet50",
        "dataset_total": total,
        "dataset_parasitized": infected,
        "dataset_uninfected": uninfected,
        "model_path": str(MODEL_PATH.name),
        "model_last_updated": model_updated_at,
    }


def export_csv_bytes(log):
    df = pd.DataFrame(log)
    return df.to_csv(index=False).encode("utf-8")


def export_pdf_bytes(log):
    pdf = FPDF()
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 15)
    pdf.cell(0, 10, "Malaria Detection Diagnostic Report", ln=True, align="C")
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 8, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True, align="C")
    pdf.ln(5)

    stats = summarize(log)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Summary", ln=True)
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(0, 7, f"Total Samples: {stats['total']}", ln=True)
    pdf.cell(0, 7, f"Parasitized: {stats['parasitized']}", ln=True)
    pdf.cell(0, 7, f"Uninfected: {stats['uninfected']}", ln=True)
    pdf.cell(0, 7, f"Average Confidence: {stats['avg_confidence'] * 100:.2f}%", ln=True)
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(12, 8, "#", border=1)
    pdf.cell(45, 8, "File", border=1)
    pdf.cell(32, 8, "Result", border=1)
    pdf.cell(30, 8, "Confidence", border=1)
    pdf.cell(71, 8, "Timestamp", border=1)
    pdf.ln()

    pdf.set_font("Helvetica", "", 9)
    for idx, row in enumerate(log, 1):
        pdf.cell(12, 7, str(idx), border=1)
        pdf.cell(45, 7, str(row.get("filename", ""))[:24], border=1)
        pdf.cell(32, 7, str(row.get("result", "")), border=1)
        pdf.cell(30, 7, f"{float(row.get('confidence', 0)) * 100:.1f}%", border=1)
        pdf.cell(71, 7, str(row.get("timestamp", ""))[:32], border=1)
        pdf.ln()

    pdf_blob = pdf.output(dest="S")
    if isinstance(pdf_blob, (bytes, bytearray)):
        return bytes(pdf_blob)
    return str(pdf_blob).encode("latin1")


@app.get("/")
def index():
    return send_from_directory(BASE_DIR, "index.html")


@app.get("/api/health")
def health():
    return jsonify({"status": "ok"})


@app.get("/api/system")
def system_info():
    return jsonify(dataset_details())


@app.get("/api/history")
def get_history():
    log = load_log()
    log_sorted = sorted(log, key=lambda x: x.get("timestamp", ""), reverse=True)
    return jsonify({"history": log_sorted, "stats": summarize(log_sorted)})


@app.post("/api/predict")
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image file provided"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": "Only JPG, JPEG, PNG are allowed"}), 400

    filename = secure_filename(file.filename)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    stored_filename = f"{timestamp}_{filename}"
    stored_path = IMAGE_LOG_DIR / stored_filename

    image = Image.open(file.stream).convert("RGB")
    image.save(stored_path)

    pred = predict_image(image)

    record = {
        "filename": filename,
        "stored_image": stored_filename,
        "result": pred["result"],
        "confidence": round(pred["confidence"], 6),
        "parasitized_prob": round(pred["parasitized_prob"], 6),
        "uninfected_prob": round(pred["uninfected_prob"], 6),
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    log = load_log()
    log.append(record)
    save_log(log)

    return jsonify({"prediction": record, "stats": summarize(log)})


@app.get("/api/images/<path:filename>")
def get_logged_image(filename):
    return send_from_directory(IMAGE_LOG_DIR, filename)


@app.delete("/api/history")
def clear_history():
    log = load_log()
    for item in log:
        stored_image = item.get("stored_image")
        if stored_image:
            image_path = IMAGE_LOG_DIR / stored_image
            if image_path.exists():
                image_path.unlink()

    save_log([])
    return jsonify({"message": "History cleared"})


@app.get("/api/export/csv")
def export_csv():
    log = load_log()
    csv_data = export_csv_bytes(log)
    filename = f"malaria_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    return send_file(
        BytesIO(csv_data),
        mimetype="text/csv",
        as_attachment=True,
        download_name=filename,
    )


@app.get("/api/export/pdf")
def export_pdf():
    log = load_log()
    pdf_data = export_pdf_bytes(log)
    filename = f"malaria_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
    return send_file(
        BytesIO(pdf_data),
        mimetype="application/pdf",
        as_attachment=True,
        download_name=filename,
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
