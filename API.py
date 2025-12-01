from flask import Flask, request, jsonify
from flask_cors import CORS
import cv2
import numpy as np
import os
from ultralytics import YOLO

app = Flask(__name__)
CORS(app)

print("[INFO] Loading Models...")
POSE_MODEL_PATH = "yolo11n-pose.pt"
CLS_MODEL_PATH = "runs/classify/train/weights/best.pt"

if not os.path.exists(CLS_MODEL_PATH):
    print(f"Model not found{CLS_MODEL_PATH}")

finder = YOLO(POSE_MODEL_PATH)
classifier = YOLO(CLS_MODEL_PATH)

emoji_map = {
    "like": "👍", "dislike": "👎", "stop": "✋", "Stop": "✋",
    "ok": "✌️", "fist": "✊", "miniheart": "🫰"
}

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file part"}), 400
    
    file = request.files["file"]
    try:
        file_bytes = np.frombuffer(file.read(), np.uint8)
        frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    except Exception as e:
        return jsonify({"error": str(e)}), 400

    results = finder(frame, verbose=False)
    
    prediction_result = {
        "found": False, "gesture": "...", "emoji": "",
        "confidence": 0.0, "box": []
    }

    for r in results:
        if r.keypoints is not None:
            kpts = r.keypoints.xy.cpu().numpy()[0]
            if kpts.shape[0] > 10:
                wrist_idx = 10 if kpts[10][0] > 0 else 9                
                if kpts[wrist_idx][0] > 0:                    
                    cx, cy = int(kpts[wrist_idx][0]), int(kpts[wrist_idx][1])
                    
                    box_size = 200
                    h, w, _ = frame.shape
                    x1 = max(0, cx - box_size)
                    y1 = max(0, cy - box_size)
                    x2 = min(w, cx + box_size)
                    y2 = min(h, cy + box_size)
                    
                    hand_crop = frame[y1:y2, x1:x2]
                    
                    if hand_crop.size > 0:
                        cls_results = classifier(hand_crop, verbose=False)
                        top_idx = cls_results[0].probs.top1
                        conf = float(cls_results[0].probs.top1conf.item())
                        label_name = cls_results[0].names[top_idx]
                        
                        if conf > 0.6:
                            prediction_result = {
                                "found": True,
                                "gesture": label_name,
                                "emoji": emoji_map.get(label_name, ""),
                                "confidence": round(conf, 4),
                                "box": [x1, y1, x2, y2]
                            }
                        else:
                            
                            prediction_result = {
                                "found": True,
                                "gesture": "...",
                                "emoji": "",
                                "confidence": round(conf, 4),
                                "box": [x1, y1, x2, y2]
                            }
                    break

    return jsonify(prediction_result)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)