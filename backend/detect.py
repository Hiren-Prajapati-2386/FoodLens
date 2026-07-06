from ultralytics import YOLO
from PIL import Image
import cv2
import numpy as np


model = YOLO("models/yolo-object-detect/best.pt")

def detect_food(image):
    """
    Args:
        image: PIL.Image

    Returns:
        annotated_image : PIL.Image
        results         : YOLO Results object
    """

    results = model(image, conf=0.3)

    plotted = results[0].plot()

    plotted = cv2.cvtColor(plotted, cv2.COLOR_BGR2RGB)

    annotated_image = Image.fromarray(plotted)

    return annotated_image, results

def crop_image(image, results):
    """
    Args:
        image: PIL.Image
        results: YOLO Results

    Returns:
        [
            {
                "image": PIL.Image,
                "bbox": [x1,y1,x2,y2]
            },
        ]
    """

    img = np.array(image)
    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    crops = []

    for box in results[0].boxes.xyxy:

        x1, y1, x2, y2 = map(int, box)

        crop = img[y1:y2, x1:x2]
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

        crops.append({
            "image": Image.fromarray(crop),
            "bbox": [x1, y1, x2, y2]
        })

    return crops

def detect_and_crop(image):

    annotated_image, results = detect_food(image)

    crop_list = crop_image(image, results)

    return annotated_image, crop_list

 
