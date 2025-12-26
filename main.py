from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from typing import List, Optional
import io
import os
import time
import requests
from pypdf import PdfReader
import threading

app = FastAPI(title="Medical Analysis Service")

SPECIALIST_LABELS = [
    "Cardiologists (heart)",
    "Neurologists (brain/nerves)",
    "Dermatologists (skin)",
    "Oncologists (cancer)",
    "Pediatricians (children)",
    "Gastroenterologists (digestive system)",
    "Orthopedic Surgeons (bones/joints)",
    "Psychiatrists (mental health)",
]

SPECIALIST_KEYWORDS = [
    ("Cardiologists (heart)", ["heart", "cardiac", "chest", "ecg", "echo", "arrhythmia", "hypertension"]),
    ("Neurologists (brain/nerves)", ["brain", "neuro", "seizure", "stroke", "migraine", "nerve"]),
    ("Dermatologists (skin)", ["skin", "rash", "dermat", "eczema", "psoriasis", "lesion", "acne"]),
    ("Oncologists (cancer)", ["cancer", "tumor", "mass", "malignant", "metastasis", "oncology"]),
    ("Pediatricians (children)", ["child", "pediatric", "infant", "newborn", "teen"]),
    ("Gastroenterologists (digestive system)", ["stomach", "abdomen", "liver", "gastro", "digestive", "bowel", "colon", "ulcer"]),
    ("Orthopedic Surgeons (bones/joints)", ["bone", "joint", "fracture", "knee", "hip", "spine", "orthopedic", "x-ray", "xray"]),
    ("Psychiatrists (mental health)", ["mental", "anxiety", "depression", "psychiatric", "bipolar", "stress"]),
]

XRAY_FINDING_LABELS = {
    "Atelectasis": "Atelectasis",
    "Cardiomegaly": "Enlarged heart silhouette (cardiomegaly)",
    "Consolidation": "Lung consolidation",
    "Edema": "Pulmonary edema",
    "Effusion": "Pleural effusion",
    "Emphysema": "Emphysema",
    "Fibrosis": "Fibrosis",
    "Hernia": "Hiatal hernia",
    "Infiltration": "Pulmonary infiltration",
    "Mass": "Pulmonary mass",
    "Nodule": "Pulmonary nodule",
    "Pleural_Thickening": "Pleural thickening",
    "Pneumonia": "Pneumonia pattern",
    "Pneumothorax": "Pneumothorax",
    "Lung Opacity": "Lung opacity",
    "Enlarged Cardiomediastinum": "Enlarged cardiomediastinum",
    "Fracture": "Possible fracture",
    "Support Devices": "Support devices visible",
}

XRAY_SPECIALIST_MAP = {
    "Cardiologists (heart)": {"Cardiomegaly", "Enlarged Cardiomediastinum", "Edema"},
    "Oncologists (cancer)": {"Mass", "Nodule"},
    "Orthopedic Surgeons (bones/joints)": {"Fracture"},
}

ISSUE_RULES = [
    ("Possible fracture or bone injury", ["fracture", "break", "dislocation"]),
    ("Possible infection or inflammation", ["infection", "inflammation", "fever", "pneumonia"]),
    ("Possible mass or malignancy", ["tumor", "mass", "malignant", "metastasis", "cancer"]),
    ("Possible bleeding or stroke-related finding", ["bleed", "hemorrhage", "stroke"]),
    ("Abnormal values mentioned", ["abnormal", "elevated", "low", "high", "critical"]),
    ("Skin-related concern", ["rash", "eczema", "psoriasis", "skin lesion"]),
    ("Mental health-related concern", ["anxiety", "depression", "psych", "suicidal"]),
]

TEXT_EXTENSIONS = {".txt", ".md", ".csv", ".json"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff"}

HF_API_BASE = "https://api-inference.huggingface.co/models"


def load_env_file(path: str) -> None:
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_env_file(os.path.join(BASE_DIR, ".env"))

HF_API_TOKEN = os.getenv("HF_API_TOKEN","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")
HF_SUMMARY_MODEL = os.getenv("HF_SUMMARY_MODEL", "sshleifer/distilbart-cnn-12-6")
HF_ZERO_SHOT_MODEL = os.getenv("HF_ZERO_SHOT_MODEL", "facebook/bart-large-mnli")
HF_CAPTION_MODEL = os.getenv("HF_CAPTION_MODEL")
XRAY_MODEL_WEIGHTS = os.getenv("XRAY_MODEL_WEIGHTS", "densenet121-res224-all")
DEFAULT_CAPTION_MODELS = [
    "Salesforce/blip-image-captioning-large",
    "ydshieh/vit-gpt2-coco-en",
    "nlpconnect/vit-gpt2-image-captioning",
]
HF_CAPTION_MODELS = [HF_CAPTION_MODEL] if HF_CAPTION_MODEL else DEFAULT_CAPTION_MODELS

XRAY_MODEL = None
XRAY_DEVICE = None
XRAY_LOCK = threading.Lock()


def is_image(filename: str, content_type: Optional[str]) -> bool:
    if content_type and content_type.startswith("image/"):
        return True
    ext = os.path.splitext(filename or "")[1].lower()
    return ext in IMAGE_EXTENSIONS


def should_parse_text(filename: str, content_type: Optional[str]) -> bool:
    if content_type and content_type.startswith("text/"):
        return True
    ext = os.path.splitext(filename or "")[1].lower()
    return ext in TEXT_EXTENSIONS


def is_pdf(filename: str, content_type: Optional[str]) -> bool:
    if content_type == "application/pdf":
        return True
    ext = os.path.splitext(filename or "")[1].lower()
    return ext == ".pdf"


def collect_hits(text: str, rules: List[tuple]) -> List[str]:
    hits: List[str] = []
    for label, keywords in rules:
        for keyword in keywords:
            if keyword in text:
                hits.append(label)
                break
    return hits


def match_specialists(text: str) -> List[str]:
    matches: List[str] = []
    for label, keywords in SPECIALIST_KEYWORDS:
        for keyword in keywords:
            if keyword in text:
                matches.append(label)
                break
    return matches


def clean_specialist_label(label: str) -> str:
    if " (" in label:
        return label.split(" (", 1)[0].strip()
    return label.strip()


def unique_list(items: List[str]) -> List[str]:
    seen = set()
    result: List[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        result.append(item)
    return result


def load_xray_model():
    global XRAY_MODEL, XRAY_DEVICE
    with XRAY_LOCK:
        if XRAY_MODEL is not None:
            return XRAY_MODEL, XRAY_DEVICE
        try:
            import torch
            import torchxrayvision as xrv
        except ImportError as exc:
            raise HTTPException(
                status_code=500,
                detail="X-ray model dependencies not installed. Install torch and torchxrayvision.",
            ) from exc

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if hasattr(torch, "serialization"):
            try:
                torch.serialization.add_safe_globals([xrv.models.DenseNet])
            except Exception:
                pass

        if hasattr(torch, "load"):
            try:
                original_torch_load = torch.load

                def unsafe_load(*args, **kwargs):
                    kwargs.setdefault("weights_only", False)
                    return original_torch_load(*args, **kwargs)

                torch.load = unsafe_load
                model = xrv.models.DenseNet(weights=XRAY_MODEL_WEIGHTS)
            finally:
                torch.load = original_torch_load
        else:
            model = xrv.models.DenseNet(weights=XRAY_MODEL_WEIGHTS)
        model.to(device)
        model.eval()
        XRAY_MODEL = model
        XRAY_DEVICE = device
        return model, device


def analyze_chest_xray(image_bytes: bytes) -> List[tuple]:
    model, device = load_xray_model()
    import numpy as np
    import torch
    import torchxrayvision as xrv
    from PIL import Image

    image = Image.open(io.BytesIO(image_bytes)).convert("L")
    image_array = np.array(image)
    image_array = xrv.datasets.normalize(image_array, 255)
    if len(image_array.shape) == 2:
        image_array = image_array[None, :, :]
    image_array = xrv.datasets.XRayCenterCrop()(image_array)
    image_array = xrv.datasets.XRayResizer(224)(image_array)

    tensor = torch.from_numpy(image_array).unsqueeze(0).float().to(device)
    with torch.no_grad():
        preds = model(tensor)
        probs = torch.sigmoid(preds).cpu().numpy()[0]

    findings = list(zip(model.pathologies, probs))
    findings.sort(key=lambda item: item[1], reverse=True)
    return findings


def call_hf_json(model: str, payload: dict) -> dict:
    if not HF_API_TOKEN:
        raise HTTPException(status_code=500, detail="HF_API_TOKEN is not configured")

    url = f"{HF_API_BASE}/{model}"
    headers = {
        "Authorization": f"Bearer {HF_API_TOKEN}",
        "Content-Type": "application/json",
    }

    for _ in range(2):
        response = requests.post(url, headers=headers, json=payload, timeout=60)
        if response.status_code == 503:
            info = response.json()
            wait_time = min(float(info.get("estimated_time", 5)), 10)
            time.sleep(wait_time)
            continue
        if response.status_code in (401, 403):
            raise HTTPException(status_code=502, detail="Hugging Face authentication failed")
        if response.status_code in (404, 410):
            return {}
        response.raise_for_status()
        return response.json()

    raise HTTPException(status_code=502, detail="Hugging Face inference service unavailable")


def call_hf_image_caption(image_bytes: bytes) -> str:
    if not HF_API_TOKEN:
        raise HTTPException(status_code=500, detail="HF_API_TOKEN is not configured")

    headers = {
        "Authorization": f"Bearer {HF_API_TOKEN}",
        "Content-Type": "application/octet-stream",
    }

    for model in HF_CAPTION_MODELS:
        url = f"{HF_API_BASE}/{model}"
        for _ in range(2):
            response = requests.post(url, headers=headers, data=image_bytes, timeout=90)
            if response.status_code == 503:
                info = response.json()
                wait_time = min(float(info.get("estimated_time", 5)), 10)
                time.sleep(wait_time)
                continue
            if response.status_code in (401, 403):
                raise HTTPException(status_code=502, detail="Hugging Face authentication failed")
            if response.status_code in (404, 410):
                break
            response.raise_for_status()
            data = response.json()
            if isinstance(data, list) and data:
                return data[0].get("generated_text", "")
            return ""

    return ""


def summarize_text(text: str) -> str:
    if not text.strip():
        return ""
    payload = {
        "inputs": text,
        "parameters": {"max_length": 140, "min_length": 40, "do_sample": False},
    }
    try:
        data = call_hf_json(HF_SUMMARY_MODEL, payload)
        if isinstance(data, list) and data:
            return data[0].get("summary_text", "")
    except HTTPException:
        return ""
    return ""


def classify_specialists(text: str) -> List[str]:
    if not text.strip():
        return []
    payload = {
        "inputs": text,
        "parameters": {
            "candidate_labels": SPECIALIST_LABELS,
            "multi_label": True,
        },
    }
    try:
        data = call_hf_json(HF_ZERO_SHOT_MODEL, payload)
        labels = data.get("labels", [])
        scores = data.get("scores", [])
        ranked = [label for label, score in zip(labels, scores) if score >= 0.2]
        return ranked[:3]
    except HTTPException:
        return []


@app.post("/analyze")
async def analyze_report(
    file: UploadFile = File(...),
    reportType: Optional[str] = Form(None),
    notes: Optional[str] = Form(None),
    bodyPart: Optional[str] = Form(None),
):
    filename = file.filename or "uploaded-file"
    content_type = file.content_type

    raw_bytes = await file.read()
    extracted_text = ""
    if should_parse_text(filename, content_type):
        extracted_text = raw_bytes.decode("utf-8", errors="ignore")
    elif is_pdf(filename, content_type):
        try:
            reader = PdfReader(io.BytesIO(raw_bytes))
            extracted_text = "\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception:
            extracted_text = ""

    caption_text = ""
    if is_image(filename, content_type):
        caption_text = call_hf_image_caption(raw_bytes)

    combined_text = " ".join(
        [
            filename,
            reportType or "",
            bodyPart or "",
            notes or "",
            caption_text,
            extracted_text,
        ]
    ).strip()

    trimmed_text = combined_text[:4000].lower()
    issues = collect_hits(trimmed_text, ISSUE_RULES)

    summary_source = combined_text[:3000]
    summary_text = summarize_text(summary_source)
    if not summary_text:
        summary_text = "Automated summary based on provided notes and extracted details."

    if is_image(filename, content_type) and not caption_text and not notes and not bodyPart and not extracted_text:
        summary_text = f"{summary_text} Image detail was not available, add notes or a focus area for better results."

    specialists = classify_specialists(combined_text[:2500])
    if not specialists:
        specialists = match_specialists(trimmed_text)

    xray_findings = []
    if reportType and reportType.lower() == "xray" and is_image(filename, content_type):
        try:
            xray_findings = analyze_chest_xray(raw_bytes)
        except HTTPException as exc:
            summary_text = f"{summary_text} Chest X-ray model was unavailable: {exc.detail}."

    if xray_findings:
        top_findings = [
            (name, score)
            for name, score in xray_findings
            if score >= 0.35 and name in XRAY_FINDING_LABELS
        ]
        if top_findings:
            findings_text = ", ".join(
                f"{XRAY_FINDING_LABELS[name]} ({score:.0%})" for name, score in top_findings[:4]
            )
            summary_text = f"Chest X-ray AI findings: {findings_text}. {summary_text}"
            issues.extend([XRAY_FINDING_LABELS[name] for name, _ in top_findings[:4]])
            for specialist, labels in XRAY_SPECIALIST_MAP.items():
                if any(name in labels for name, _ in top_findings):
                    specialists.append(specialist)
        else:
            summary_text = f"Chest X-ray AI did not detect strong abnormalities. {summary_text}"

    if not specialists and is_image(filename, content_type):
        specialists = ["Orthopedic Surgeons (bones/joints)"]

    specialists = unique_list([clean_specialist_label(label) for label in specialists])
    issues = unique_list(issues)

    if specialists:
        summary_text = f"{summary_text} Recommended specialist focus: {', '.join(specialists)}."
    else:
        summary_text = f"{summary_text} No specialist recommendation matched the available text."

    confidence = "low"
    if summary_text and specialists:
        confidence = "medium"
    if len(issues) > 2:
        confidence = "high"

    response = {
        "summary": summary_text,
        "issues": issues,
        "recommendedSpecialists": specialists,
        "confidence": confidence,
        "fileType": content_type or "unknown",
        "reportType": reportType or "unspecified",
    }

    return JSONResponse(content=response)


@app.get("/health")
async def health_check():
    return {"status": "ok"}
