
import cv2
import numpy as np
from ultralytics import YOLO


class VisionDetector:
    """
    Computer Vision detection engine.
    Uses YOLO for object detection and OpenCV
    for image processing.
    """

    def __init__(self, model_path="yolo11n.pt"):
        self.model = YOLO(model_path)

    def detect_image(self, image_bytes, confidence=0.35):

        # Convert uploaded bytes into an image
        image_array = np.frombuffer(
            image_bytes,
            dtype=np.uint8
        )

        image = cv2.imdecode(
            image_array,
            cv2.IMREAD_COLOR
        )

        if image is None:
            raise ValueError("Unable to read uploaded image.")

        # Run YOLO object detection
        results = self.model.predict(
            source=image,
            conf=confidence,
            verbose=False
        )

        result = results[0]

        # Draw bounding boxes
        annotated_image = result.plot()

        detections = []

        if result.boxes is not None:

            for box in result.boxes:

                class_id = int(box.cls[0])
                class_name = self.model.names[class_id]
                score = float(box.conf[0])

                coordinates = box.xyxy[0].tolist()

                detections.append({
                    "class": class_name,
                    "confidence": round(score, 4),
                    "coordinates": [
                        round(value, 2)
                        for value in coordinates
                    ]
                })

        return {
            "annotated_image": annotated_image,
            "detections": detections,
            "total_objects": len(detections)
        }
