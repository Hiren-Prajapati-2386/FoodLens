import base64
import io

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


# ── Helpers ────────────────────────────────────────────────────────────────────

def pil_to_base64(img: Image.Image) -> str:
    """Convert a PIL image to a base64-encoded PNG string."""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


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
        annotated_image, crop_list = detect_and_crop(image)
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

    return {
        "detections": classifications,          # [{image_id, food_name, confidence, bbox}]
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

    # Gemini dietary suggestions
    try:
        suggestions = get_suggestions(nutrition_list, total)
    except Exception as e:
        suggestions = f"AI suggestions temporarily unavailable. ({e})"

    return {
        "items": nutrition_list,
        "total": total,
        "suggestions": suggestions,
    }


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
