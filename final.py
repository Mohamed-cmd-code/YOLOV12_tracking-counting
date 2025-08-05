from ultralytics import YOLO
import cv2
import os
from collections import defaultdict
# === Path setup ===
model_path = '/content/drive/MyDrive/defect_detection/yolov12/data/project6/last.pt'  # Change if needed
video_path = '/content/drive/MyDrive/defect_detection/yolov12/data/project6/video.wmv'  # Change if needed
output_path = '/content/drive/MyDrive/defect_detection/yolov12/data/project6/outputvideo.mp4'
# === Load model and video ===
model = YOLO(model_path)
cap = cv2.VideoCapture(video_path)

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))

out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

# === Vertical line parameters ===
line_x = width // 2
offset = 5  # tolerance in pixels

# === Tracking ===
counted_ids = set()
visible_boxes = set()

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model.track(frame, persist=True, conf=0.4, iou=0.5)

    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        track_ids = results[0].boxes.id.int().cpu().numpy()

        for box, track_id in zip(boxes, track_ids):
            x1, y1, x2, y2 = map(int, box)

            # Check if object intersects the line
            if x1 <= line_x <= x2:
                visible_boxes.add(track_id)

                if track_id not in counted_ids:
                    counted_ids.add(track_id)

            # If object has fully passed the line, stop showing its box
            if track_id in visible_boxes and x1 > line_x + offset:
                visible_boxes.remove(track_id)

        # Draw active boxes
        for box, track_id in zip(boxes, track_ids):
            if track_id in visible_boxes:
                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)

    # Draw the vertical counting line
    cv2.line(frame, (line_x, 0), (line_x, height), (0, 255, 0), 2)

    # Display count
    cv2.putText(frame, f'Count: {len(counted_ids)}', (40, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

    out.write(frame)

cap.release()
out.release()

print(f"✅ Done! Counted {len(counted_ids)} objects.")
print(f"🎬 Output saved to: {output_path}")