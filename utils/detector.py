from ultralytics import YOLO
import cv2

model = YOLO("yolov8l.pt")

ALLOWED_CLASSES = {"person", "laptop", "cell phone", "chair", "book"}

def detect_objects(frame, conf_threshold=0.6):
    results = model(frame, verbose=False, conf=conf_threshold)
    result = results[0]

    detected_classes = []
    detected_details = []
    annotated_frame = frame.copy()

    if result.boxes is not None:
        names = result.names

        for box in result.boxes:
            cls_id = int(box.cls[0].item())
            class_name = names[cls_id]
            confidence = float(box.conf[0].item())

            if class_name not in ALLOWED_CLASSES:
                continue

            detected_classes.append(class_name)
            detected_details.append({
                "class": class_name,
                "confidence": confidence
            })

            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            label = f"{class_name} {confidence:.2f}"

            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                annotated_frame,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

    detected_classes = list(set(detected_classes))
    return annotated_frame, detected_classes, detected_details