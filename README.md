<div align="center">

<img src="https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
<img src="https://img.shields.io/badge/FastAPI-0.111-009688?style=for-the-badge&logo=fastapi&logoColor=white"/>
<img src="https://img.shields.io/badge/YOLOv8-Ultralytics-FF6F00?style=for-the-badge&logo=opencv&logoColor=white"/>
<img src="https://img.shields.io/badge/ViT-HuggingFace-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black"/>
<img src="https://img.shields.io/badge/PostgreSQL-16-4169E1?style=for-the-badge&logo=postgresql&logoColor=white"/>
<img src="https://img.shields.io/badge/LangChain-Qwen2.5-00A67E?style=for-the-badge"/>

# 🍽️ FoodLens — AI-Powered Indian Food Nutrition Analyser

> Upload a photo of your Indian thali or plate → FoodLens detects every food item, classifies it, and instantly returns detailed nutrition facts with personalised AI dietary advice.

</div>

---

## 📸 Live App Screenshots

| Upload & Preview | Detected Foods + Serving Sliders |
|:---:|:---:|
| ![Upload screen](Images/001.png) | ![Detected foods with sliders](Images/002.png) |

| Annotated Plate + Macro Chart | Nutrition Table + AI Suggestions |
|:---:|:---:|
| ![Annotated image and donut chart](Images/003.png) | ![Nutrition details and AI advice](Images/004.png) |

---

## 🧠 Pre-trained Models on Hugging Face

| Model | Architecture | Task | Link |
|-------|-------------|------|------|
| Indian Food ViT | `google/vit-base-patch16-224` fine-tuned | 21-class food classification | [![HF](https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-ViT%20Model-FFD21E)](https://huggingface.co/Hiren2386/Indian_Food_ViT_model) |
| Indian Food YOLOv8 | YOLOv8n fine-tuned | Food region detection on plates | [![HF](https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-YOLOv8%20Model-FF6F00)](https://huggingface.co/Hiren2386/yolov8-Indian-food-detection) |

---

## 🔑 Key Features

- 📷 **Upload any photo** — drag-and-drop, file picker, or paste an image URL
- 🔍 **YOLOv8 Object Detection** — locates every food region on the plate and draws labelled bounding boxes
- 🧠 **ViT Classification** — classifies each cropped region into 1 of 21 Indian food classes with confidence score
- ⚖️ **Serving-size aware** — interactive sliders let you set exact quantity before fetching nutrition
- 🗄️ **PostgreSQL Nutrition DB** — accurate per-100g macros (calories, protein, carbs, fats, fiber, sodium) stored per food
- 🤖 **AI Dietary Suggestions** — LangChain + Qwen2.5-7B generates personalised advice asynchronously (non-blocking)
- 📊 **Macro Distribution Chart** — interactive donut chart shows carbs / protein / fat / fiber breakdown

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        User Uploads Photo                        │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│  POST /detect_classify   (FastAPI)                               │
│                                                                  │
│   ┌──────────────┐    crop_list    ┌──────────────────────────┐ │
│   │  YOLOv8n     │ ─────────────► │  ViT (vit-base-patch16)  │ │
│   │  (detect &   │                │  (classify each crop →   │ │
│   │   crop)      │                │   food_name + confidence) │ │
│   └──────────────┘                └──────────────────────────┘ │
│                                                                  │
│   Returns: detections [{food_name, confidence, bbox}]            │
│          + annotated_image (base64 PNG with labelled boxes)      │
└─────────────────────────────────────────────────────────────────┘
                             │
               User sets serving sliders
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│  POST /nutrition   (FastAPI)                                     │
│   food_name + quantity → PostgreSQL lookup → scale macros        │
│   Returns: per-item nutrition + totals   [instant response]      │
└─────────────────────────────────────────────────────────────────┘
                             │
                    Fired independently (non-blocking)
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│  POST /suggestions   (FastAPI)                                   │
│   nutrition data → LangChain → Qwen2.5-7B (HuggingFace)         │
│   Returns: bullet-point dietary advice + meal rating             │
└─────────────────────────────────────────────────────────────────┘
```

---

## 📊 Model Training

### Model 1 — ViT Food Classifier

**Goal**: Classify a single cropped food region into one of 21 Indian food classes.

#### Dataset
| Property | Value |
|----------|-------|
| Total images | **5,000+** |
| Number of classes | **21** |
| Collection method | Web scraping + manual curation |
| Split | 80% train / 10% val / 10% test |

#### 21 Supported Food Classes
```
Aloo Matar Sabzi  •  Biryani       •  Butter Naan   •  Chai
Chole Bhature     •  Dal Makhani   •  Dhokla         •  Dosa
Gulab Jamun       •  Idli          •  Jalebi         •  Kadai Subzi
Paani Puri        •  Pakode        •  Pav Bhaji      •  Pizza
Poha              •  Pulao         •  Roti            •  Samosa
Vada Pav
```

#### Model Architecture
| Component | Value |
|-----------|-------|
| Base model | `google/vit-base-patch16-224` |
| Patch size | 16 × 16 px |
| Input resolution | 224 × 224 px |
| Parameters | ~86 M |
| Fine-tuning strategy | Full model fine-tune |
| Framework | HuggingFace `transformers` + `Trainer` API |

#### Data Augmentation (Training)
```python
transforms = [
    RandomHorizontalFlip(p=0.5),
    RandomRotation(degrees=15),
    ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
    RandomResizedCrop(size=224, scale=(0.8, 1.0)),
    Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
]
```

#### Training Configuration
| Hyperparameter | Value |
|---------------|-------|
| Epochs | 15 |
| Batch size | 32 |
| Optimizer | AdamW |
| Learning rate | 2e-5 |
| LR scheduler | Linear warmup |
| Hardware | Google Colab (GPU) |

#### Training Metrics (per epoch)
| Epoch | Train Loss | Val Loss | Accuracy | Precision | Recall | F1 |
|-------|-----------|---------|----------|-----------|--------|-----|
| 1 | 0.1874 | 0.1970 | 96.62% | 96.77% | 96.62% | 96.53% |
| 2 | 0.0592 | 0.1336 | 96.89% | 96.85% | 96.89% | 96.81% |
| 3 | 0.0224 | 0.1174 | 97.57% | 97.51% | 97.57% | 97.48% |
| 4 | 0.0140 | 0.1132 | 97.57% | 97.51% | 97.57% | 97.48% |
| 5 | 0.0120 | 0.1133 | 97.57% | 97.51% | 97.57% | 97.48% |

#### ✅ Final Test Set Results
| Metric | Score |
|--------|-------|
| **Test Accuracy** | **98.05%** |
| **Test Precision** | **98.08%** |
| **Test Recall** | **98.05%** |
| **Test F1 Score** | **98.03%** |
| Test Loss | 0.0917 |

> 🏆 **98% accuracy on unseen test data** — achieved with only 15 epochs of fine-tuning on a pretrained ViT backbone.

---

### Model 2 — YOLOv8 Food Region Detector

**Goal**: Given a full plate photo, detect and draw bounding boxes around every individual food item so each region can be cropped and passed to the ViT classifier.

#### Dataset
| Property | Value |
|----------|-------|
| Total plate images | **1,000+** |
| Annotation format | YOLO `.txt` (normalised xyxy) |
| Classes | 1 (`food`) — class-agnostic detection |
| Split | 80% train / 20% val |

#### Model Architecture
| Component | Value |
|-----------|-------|
| Base model | YOLOv8n (nano) |
| Layers | 73 |
| Parameters | 3,085,843 |
| GFLOPs | 8.1 |
| Input size | 640 × 640 px |
| Hardware | Google Colab (Tesla T4, 14 913 MiB) |

#### Data Augmentation (YOLOv8 defaults)
- Mosaic augmentation (4-image composite)
- Random HSV colour shift (hue, saturation, value)
- Random horizontal flip
- Scale, translate, and rotation jitter
- Copy-paste augmentation

#### Training Configuration
| Hyperparameter | Value |
|---------------|-------|
| Epochs | 30 |
| Batch size | 16 |
| Optimizer | SGD (momentum 0.937) |
| Image size | 640 px |
| Training time | **0.470 hours** on Tesla T4 |

#### Training Progress (final epochs)
| Epoch | box_loss | cls_loss | dfl_loss | Precision | Recall | mAP@50 | mAP@50-95 |
|-------|---------|---------|---------|-----------|--------|--------|---------|
| 28/30 | 0.7252 | 0.5747 | 1.134 | 0.836 | 0.777 | 0.856 | 0.645 |
| 29/30 | 0.7189 | 0.5632 | 1.130 | 0.818 | 0.792 | 0.858 | 0.644 |
| 30/30 | 0.7220 | 0.5577 | 1.132 | 0.832 | 0.784 | 0.857 | 0.646 |

#### ✅ Final Validation Results
| Metric | Score |
|--------|-------|
| **mAP@50** | **90.77%** |
| **mAP@50-95** | **69.79%** |
| **Precision** | **84.42%** |
| **Recall** | **84.34%** |
| Validation images | 362 |
| Validation instances | 1,219 |

> 🏆 **90.77% mAP@50** on food region detection — trained in under 30 minutes on a free Colab T4 GPU.

---

## 🌐 Web Application

### Tech Stack
| Layer | Technology |
|-------|-----------|
| Frontend | Pure HTML5 · Vanilla CSS · Vanilla JS |
| Charting | Chart.js (donut macro chart) |
| Backend API | FastAPI (Python 3.11) |
| ML Inference | HuggingFace `transformers` (ViT) · Ultralytics (YOLO) |
| Database | PostgreSQL 16 via SQLAlchemy |
| AI Pipeline | LangChain + Qwen/Qwen2.5-7B-Instruct (HuggingFace Inference API) |
| Fonts | Google Fonts — Inter |

### User Flow
```
1. Upload photo  (drag-drop / file picker / paste URL)
        ↓
2. Preview image → click "Predict Food"
        ↓
3. POST /detect_classify
   → YOLOv8 crops each food from the plate
   → ViT classifies each crop into one of 21 food classes
   ← Returns: food list + confidence + annotated bounding-box image
        ↓
4. Adjust quantity sliders (+/−) per detected food item
        ↓
5. Click "Predict Nutrition"
        ↓
6. POST /nutrition → PostgreSQL lookup → scaled macros returned INSTANTLY
   ← Shows: full nutrition table + macro donut chart
        ↓
7. POST /suggestions fires INDEPENDENTLY in background (non-blocking)
   ← AI section shows live spinner → updates when Qwen2.5 responds
      with bullet-point suggestions + meal rating (🟢 Balanced / 🟡 Moderate / 🔴 Heavy)
```

---

## 🗂️ Project Structure

```
FoodLens/
│
├── backend/                        # FastAPI application
│   ├── app.py                      # API entrypoint — all endpoints
│   ├── detect.py                   # YOLOv8 detection + crop pipeline
│   ├── classify.py                 # ViT classification pipeline
│   ├── nutrition_lookup.py         # PostgreSQL nutrition query + quantity scaling
│   ├── genai_pipeline.py           # LangChain + Qwen2.5 AI dietary suggestions
│   └── db/
│       ├── database.py             # SQLAlchemy engine setup
│       ├── schema.sql              # PostgreSQL table definition
│       ├── nutrition_db.csv        # Seed data (21 foods × 7 macros)
│       └── seed_nutrition.py       # DB seeder script
│
├── frontend/
│   └── index.html                  # Single-file HTML/CSS/JS app (no framework)
│
├── models/
│   ├── Indian_Food_ViT_Model/      # Fine-tuned ViT weights (local copy)
│   └── yolo-object-detect/
│       └── best.pt                 # Best YOLOv8 checkpoint
│
├── notebooks/
│   ├── 01_vit_model_train.ipynb    # ViT training (Google Colab)
│   ├── test_vit_model.ipynb        # ViT evaluation & confusion matrix
│   ├── yolo_model_train.ipynb      # YOLOv8 training (Google Colab)
│   └── dataset_spliting.ipynb      # Train/val/test split utility
│
├── Images/                         # App screenshots for README
├── .env                            # API keys (HF_TOKEN, DB credentials)
├── .gitignore
└── README.md
```

---

## 🗄️ Database Schema (PostgreSQL)

```sql
CREATE TABLE IF NOT EXISTS nutrition (
    id            SERIAL PRIMARY KEY,
    food_name     VARCHAR(100) UNIQUE NOT NULL,
    serving_size  TEXT NOT NULL,           -- e.g. "1 piece (~50 g)" or "100 g"
    calories_kcal FLOAT,
    protein_g     FLOAT,
    carbs_g       FLOAT,
    fat_g         FLOAT,
    fiber_g       FLOAT,
    sugar_g       FLOAT,
    sodium_mg     FLOAT,
    source_website TEXT                    -- original data source URL
);
```

**Serving-size scaling logic**: The backend parses `serving_size` (e.g. `1 piece (~40 g)`) to extract the base amount, then multiplies every macro by `user_quantity / base_amount`. If a user sets the slider to **3 rotis**, all macros scale by ×3 automatically.

---

## ⚡ FastAPI Endpoints

### Main Endpoints

| Method | Endpoint | Input | Output |
|--------|----------|-------|--------|
| `GET` | `/` | — | Health check JSON |
| `GET` | `/foods` | — | List of 21 food class names |
| `POST` | `/detect_classify` | Multipart image file | detections + annotated image (base64) |
| `POST` | `/detect_classify_url` | `{"url": "https://..."}` | Same — image downloaded server-side (no CORS) |
| `POST` | `/nutrition` | `{"items": [{food_name, quantity}]}` | Per-item macros + plate totals |
| `POST` | `/suggestions` | `{"items": [...], "total": {...}}` | AI dietary advice string |
| `POST` | `/detect` | Multipart image | Annotated image + raw bboxes (utility) |
| `POST` | `/classify` | Multipart image | Classifications only (utility) |

### Example `/detect_classify` Response
```json
{
  "detections": [
    { "image_id": 0, "food_name": "dal_makhani", "confidence": 0.9934, "bbox": [100, 80, 310, 280] },
    { "image_id": 1, "food_name": "roti",         "confidence": 0.9901, "bbox": [340, 150, 560, 380] },
    { "image_id": 2, "food_name": "butter_naan",  "confidence": 0.9876, "bbox": [580, 90,  820, 350] }
  ],
  "annotated_image": "<base64 PNG string>",
  "total_items": 3
}
```

### Example `/nutrition` Response
```json
{
  "items": [
    {
      "food_name": "roti",
      "serving": "3.0 x 1 piece (~40 g)",
      "calories_kcal": 300.0,
      "protein_g": 9.0,
      "carbs_g": 54.0,
      "fat_g": 6.0,
      "fiber_g": 9.0,
      "sugar_g": 1.5,
      "sodium_mg": 450.0
    }
  ],
  "total": {
    "calories_kcal": 865.8,
    "protein_g": 23.2,
    "carbs_g": 134.7,
    "fat_g": 24.3,
    "fiber_g": 12.1,
    "sodium_mg": 1382.2
  }
}
```

---

## 🤖 GenAI Pipeline

Built with **LangChain** + **Qwen/Qwen2.5-7B-Instruct** via HuggingFace Inference API.

```python
# Simplified pipeline — genai_pipeline.py

SYSTEM_PROMPT = """
You are FoodLens AI — an expert Indian food nutritionist and certified diet advisor
with 15 years of experience. Analyse the plate and give 3–4 short, actionable,
friendly suggestions in simple English.

Rules:
  1. NEVER invent nutrition numbers — use only the provided data.
  2. Identify macro imbalances (low protein, high fat, excess carbs, high sodium).
  3. Suggest specific Indian foods to counter imbalances (e.g. "add a bowl of dal").
  4. If two or more fried foods are detected, flag it clearly.
  5. End with: "Balanced Meal 🟢" | "Moderate Meal 🟡" | "Heavy Meal 🔴"
"""

llm = ChatHuggingFace(
    llm=HuggingFaceEndpoint(
        repo_id="Qwen/Qwen2.5-7B-Instruct",
        temperature=0.7,
        max_new_tokens=256
    )
)

def get_suggestions(nutrition_list, total):
    user_msg = _build_user_message(nutrition_list, total)
    response = llm.invoke([SystemMessage(SYSTEM_PROMPT), HumanMessage(user_msg)])
    return response.content
```

**Design decision**: `/suggestions` is a **completely separate endpoint** from `/nutrition`. The frontend fires it independently after the nutrition table is already visible, so users see results instantly while AI advice loads in the background — no blocking wait.

---

## 🚀 Getting Started

### Prerequisites
- Python 3.11+
- PostgreSQL 16
- HuggingFace account + `HF_TOKEN`

### Installation

```bash
# 1. Clone repository
git clone https://github.com/Hiren2386/FoodLens.git
cd FoodLens

# 2. Create virtual environment
python -m venv .venv
.venv\Scripts\activate       # Windows
# source .venv/bin/activate  # Linux / Mac

# 3. Install dependencies
pip install fastapi uvicorn ultralytics transformers torch torchvision \
    sqlalchemy psycopg2-binary pandas langchain langchain-huggingface \
    python-multipart requests pillow python-dotenv
```

### Environment Variables

Create `.env` in the project root:
```env
HF_TOKEN=hf_your_token_here

DB_HOST=localhost
DB_PORT=5432
DB_NAME=foodlens
DB_USER=postgres
DB_PASSWORD=your_password
```

### Download Models

```bash
python -c "
from huggingface_hub import snapshot_download
snapshot_download('Hiren2386/Indian_Food_ViT_model',        local_dir='models/Indian_Food_ViT_Model')
snapshot_download('Hiren2386/yolov8-Indian-food-detection', local_dir='models/yolo-object-detect')
"
```

Direct links:
- 🤗 [Indian_Food_ViT_model](https://huggingface.co/Hiren2386/Indian_Food_ViT_model)
- 🤗 [yolov8-Indian-food-detection](https://huggingface.co/Hiren2386/yolov8-Indian-food-detection)

### Database Setup

```bash
psql -U postgres -c "CREATE DATABASE foodlens;"
psql -U postgres -d foodlens -f backend/db/schema.sql
python backend/db/seed_nutrition.py
```

### Run the App

```bash
# Terminal 1 — Backend
uvicorn backend.app:app --reload --port 8000

# Terminal 2 — Frontend (serve locally)
python -m http.server 5500
# Open: http://127.0.0.1:5500/frontend/index.html
```

---

## 📈 Results Summary

| Component | Metric | Score |
|-----------|--------|-------|
| ViT Classifier | Test Accuracy | **98.05%** |
| ViT Classifier | Test F1 Score | **98.03%** |
| ViT Classifier | Test Precision | **98.08%** |
| YOLOv8 Detector | mAP@50 | **90.77%** |
| YOLOv8 Detector | mAP@50-95 | **69.79%** |
| YOLOv8 Detector | Precision | **84.42%** |
| YOLOv8 Detector | Recall | **84.34%** |

---

## 🔮 Future Work

- [ ] Expand dataset to 100+ Indian food classes
- [ ] Mobile app (React Native) with real-time camera detection
- [ ] Meal history tracking with PostgreSQL user sessions
- [ ] Daily calorie goal tracking and nutrition dashboard
- [ ] Export nutrition report as PDF

---

## 👨‍💻 Author

**Hiren Prajapati**

[![HuggingFace](https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-Hiren2386-FFD21E?style=flat-square)](https://huggingface.co/Hiren2386)
[![GitHub](https://img.shields.io/badge/GitHub-Hiren2386-181717?style=flat-square&logo=github)](https://github.com/Hiren2386)

---

<div align="center">

*Built with ❤️ for Indian food lovers and health enthusiasts*

**⭐ Star this repo if you found it useful!**

</div>
