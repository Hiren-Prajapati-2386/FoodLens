import base64
import io

import requests as http_requests
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from PIL import Image

from backend.detect import detect_and_crop, detect_food
from backend.classify import classify
from backend.nutrition_lookup import fetch_nutrition
from backend.genai_pipeline import get_suggestions

# ── App setup ──────────────────────────────────────────────────────────────────
app = FastAPI(
    title="FoodLens API",
    description="Upload a food photo → get nutrition info + AI dietary suggestions",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Supported food classes (from ViT model config) ─────────────────────────────
SUPPORTED_FOODS = [
    "Aloo_matar_sabzi", "Gulab_jamun", "Poha", "Roti", "Vada_pav",
    "biryani", "butter_naan", "chai", "chole_bhature", "dal_makhani",
    "dhokla", "dosa", "idli", "jalebi", "kadai_subzi",
    "paani_puri", "pakode", "pav_bhaji", "pizza", "pulao", "samosa",
]


NUTRIENT_KEYS = ["calories_kcal", "protein_g", "carbs_g", "fat_g",
                 "fiber_g", "sugar_g", "sodium_mg"]


# ── Pydantic schemas ───────────────────────────────────────────────────────────

class FoodQuantity(BaseModel):
    food_name: str
    quantity: float          # number of servings or grams — passed to fetch_nutrition()


class NutritionRequest(BaseModel):
    """Input to /nutrition — list of food+quantity pairs."""
    items: list[FoodQuantity]


class ImageUrlRequest(BaseModel):
    """Input to /detect_classify_url — image URL to download server-side."""
    url: str


class SuggestionsRequest(BaseModel):
    """Input to /suggestions — nutrition data to generate AI advice from."""
    items: list[dict]
    total: dict


# ── Helpers ────────────────────────────────────────────────────────────────────

from PIL import ImageDraw, ImageFont

def pil_to_base64(img: Image.Image) -> str:
    """Convert a PIL image to a base64-encoded PNG string."""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def draw_custom_boxes_on_image(image: Image.Image, classifications: list[dict]) -> Image.Image:
    """Draw custom neon bounding boxes with food labels & confidences on the image."""
    drawn_img = image.copy()
    draw = ImageDraw.Draw(drawn_img)
    
    # Try to load Arial font for clear text, fallback to default
    try:
        font = ImageFont.truetype("arial.ttf", 14)
    except IOError:
        font = ImageFont.load_default()
        
    for item in classifications:
        bbox = item["bbox"]
        food_name = item["food_name"].replace("_", " ").title()
        conf = f"{int(item['confidence'] * 100)}%"
        
        x1, y1, x2, y2 = bbox
        
        # Premium neon blue color scheme
        box_color = "#0047FF"
        text_bg_color = "#0047FF"
        text_color = "#FFFFFF"
        
        # 1. Draw bounding box rectangle
        draw.rectangle([x1, y1, x2, y2], outline=box_color, width=4)
        
        # 2. Draw tag block at top left
        label_text = f"{food_name}\n{conf}"
        try:
            l, t, r, b = draw.textbbox((x1 + 6, y1 + 6), label_text, font=font)
            banner_coords = [x1, y1, r + 8, b + 8]
        except AttributeError:
            banner_coords = [x1, y1, x1 + 100, y1 + 35]
            
        draw.rectangle(banner_coords, fill=text_bg_color)
        draw.text((x1 + 6, y1 + 4), label_text, fill=text_color, font=font)
        
    return drawn_img


def read_upload(file: UploadFile) -> Image.Image:
    """Read an uploaded file and return a PIL RGB image."""
    contents = file.file.read()
    try:
        return Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {e}")


def compute_totals(nutrition_list: list[dict]) -> dict:
    """Sum macro values across all food items."""
    totals = {k: 0.0 for k in NUTRIENT_KEYS}
    for item in nutrition_list:
        for key in NUTRIENT_KEYS:
            totals[key] = round(totals[key] + item.get(key, 0.0), 1)
    return totals


# ── Core endpoints ─────────────────────────────────────────────────────────────

@app.get("/")
def home():
    return {"message": "FoodLens API is running!", "version": "1.0.0"}


@app.get("/foods")
def list_foods():
    """Return all 21 food classes the ViT model supports."""
    return {"supported_foods": SUPPORTED_FOODS, "count": len(SUPPORTED_FOODS)}


@app.post("/detect_classify")
async def detect_classify(file: UploadFile = File(...)):
    """
    MAIN STEP 1 endpoint — called when user uploads a photo and clicks 'Analyse Food'.

    Pipeline:
      image  →  YOLO (detect_and_crop)  →  ViT (classify)

    Returns:
      - detections : list of { image_id, food_name, confidence, bbox }
      - annotated_image : base64 PNG with YOLO bounding boxes drawn
    """
    image = read_upload(file)

    # Step 1 — YOLO
    try:
        _, crop_list = detect_and_crop(image)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Detection failed: {e}")

    if not crop_list:
        raise HTTPException(
            status_code=422,
            detail="No food items detected. Try a clearer or closer photo."
        )

    # Step 2 — ViT
    try:
        classifications = classify(crop_list)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Classification failed: {e}")

    # Step 3 — Draw custom boxes with actual food name labels
    annotated_image = draw_custom_boxes_on_image(image, classifications)

    return {
        "detections": classifications,
        "annotated_image": pil_to_base64(annotated_image),
        "total_items": len(classifications),
    }


@app.post("/detect_classify_url")
def detect_classify_url(req: ImageUrlRequest):
    """
    Same as /detect_classify but accepts a JSON {"url": "..."} body.
    The image is downloaded server-side so browser CORS is never an issue.
    """
    try:
        resp = http_requests.get(req.url, timeout=15)
        resp.raise_for_status()
        image = Image.open(io.BytesIO(resp.content)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not fetch image from URL: {e}")

    try:
        _, crop_list = detect_and_crop(image)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Detection failed: {e}")

    if not crop_list:
        raise HTTPException(status_code=422, detail="No food items detected. Try a clearer photo.")

    try:
        classifications = classify(crop_list)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Classification failed: {e}")

    annotated_image = draw_custom_boxes_on_image(image, classifications)

    return {
        "detections": classifications,
        "annotated_image": pil_to_base64(annotated_image),
        "total_items": len(classifications),
    }


@app.post("/nutrition")
def nutrition(request: NutritionRequest):
    """
    MAIN STEP 2 endpoint — called when user sets quantity sliders and clicks 'See Nutrition'.

    Input:
      { "items": [{"food_name": "samosa", "quantity": 1}, ...] }

    Pipeline:
      (food_name + quantity)  →  fetch_nutrition()  →  aggregate  →  Gemini suggestions

    Returns:
      - items         : per-food nutrition scaled to the user's quantity
      - total         : sum of all macros across the plate
      - suggestions   : AI dietary advice from Gemini
    """
    nutrition_list = []

    for fq in request.items:
        result = fetch_nutrition(fq.food_name, fq.quantity)

        # Gracefully handle food not found in DB
        if "error" in result:
            result = {
                "food_name": fq.food_name,
                "serving": f"{fq.quantity} serving(s)",
                **{k: 0.0 for k in NUTRIENT_KEYS},
                "source": "N/A",
                "note": result["error"],
            }

        nutrition_list.append(result)

    total = compute_totals(nutrition_list)

    return {
        "items": nutrition_list,
        "total": total,
    }


@app.post("/suggestions")
def suggestions(req: SuggestionsRequest):
    """
    Separate AI suggestions endpoint — call this AFTER /nutrition returns.
    This may take a few seconds (HuggingFace inference), so the frontend
    calls it independently and updates the UI when it responds.
    """
    try:
        text = get_suggestions(req.items, req.total)
        return {"suggestions": text}
    except Exception as e:
        return {"suggestions": f"AI suggestions unavailable: {e}"}


# ── Utility / test endpoints ───────────────────────────────────────────────────

@app.post("/detect")
async def detect_only(file: UploadFile = File(...)):
    """
    Utility: run YOLO detection only.
    Returns annotated image (base64) — useful for testing detection independently.
    """
    image = read_upload(file)
    try:
        annotated_image, results = detect_food(image)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Detection failed: {e}")

    boxes = []
    for box in results[0].boxes.xyxy:
        boxes.append([int(v) for v in box])

    return {
        "annotated_image": pil_to_base64(annotated_image),
        "boxes_detected": len(boxes),
        "bboxes": boxes,
    }


@app.post("/classify")
async def classify_only(file: UploadFile = File(...)):
    """
    Utility: run YOLO + ViT together but return only classification results (no nutrition).
    Same as /detect_classify but without the annotated image — lightweight for testing.
    """
    image = read_upload(file)

    annotated_image, crop_list = detect_and_crop(image)
    if not crop_list:
        raise HTTPException(status_code=422, detail="No food items detected.")

    classifications = classify(crop_list)
    return {"classifications": classifications}
