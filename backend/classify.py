from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image
from backend.detect import detect_and_crop
import torch

MODEL_PATH = "models/Indian_Food_ViT_Model"

processor = AutoImageProcessor.from_pretrained(MODEL_PATH)

model = AutoModelForImageClassification.from_pretrained(MODEL_PATH)

model.eval()


def classify(crop_list):
    """
    Args:
        "image": Image.fromarray(crop),
        "bbox": [x1, y1, x2, y2]

    Returns:
        [
            {
                "image_id": 0,
                "food_name": "biryani",
                "confidence": 0.98
            },
            ...
        ]
    """

    results = []

    with torch.no_grad():

        for idx, item in enumerate(crop_list):

            image = item["image"]
            bbox = item["bbox"]

            if image.mode != "RGB":
                image = image.convert("RGB")

            inputs = processor(
                images=image,
                return_tensors="pt"
            )

            outputs = model(**inputs)

            probs = torch.softmax(outputs.logits, dim=1)

            confidence, pred = torch.max(probs, dim=1)

            food_name = model.config.id2label[pred.item()]

            results.append({

                "image_id": idx,

                "food_name": food_name,

                "confidence": round(confidence.item(), 4),

                "bbox": bbox

            })

    return results


image = Image.open("sampleData/test.jpeg").convert("RGB")

_, crop_list = detect_and_crop(image)

predictions = classify(crop_list)

print(predictions)