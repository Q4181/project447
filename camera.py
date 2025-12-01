import cv2
import requests
import numpy as np
import threading
import time
from PIL import Image, ImageDraw, ImageFont


API_URL = "http://localhost:5000/predict"
FONT_PATH = "C:/Windows/Fonts/seguiemj.ttf" 

SEND_INTERVAL = 0.04  


current_result = {
    "found": False, "gesture": "...", "emoji": "",
    "confidence": 0.0, "box": []
}
lock = threading.Lock()

def put_text_pil(img, text, position, font_size=80, color=(255, 255, 255)):
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    try:
        font = ImageFont.truetype(FONT_PATH, font_size)
    except:
        font = ImageFont.load_default()
    draw.text(position, text, font=font, fill=color)
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

def send_frame_to_api(frame_img):
    global current_result
    try:
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 80]
        _, img_encoded = cv2.imencode('.jpg', frame_img, encode_param)
        
        files = {'file': ('image.jpg', img_encoded.tobytes(), 'image/jpeg')}
        response = requests.post(API_URL, files=files, timeout=0.5)
        
        if response.status_code == 200:
            data = response.json()
            with lock:
                current_result["found"] = data.get("found", False)
                current_result["gesture"] = data.get("gesture", "...")
                current_result["emoji"] = data.get("emoji", "")
                current_result["confidence"] = data.get("confidence", 0.0)
                current_result["box"] = data.get("box", [])
                
    except Exception:
        pass

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

last_send_time = 0
api_thread = None

print(f"[INFO] Camera Turbo Mode Started...")
print(f"[INFO] Connecting to API: {API_URL}")

while True:
    ret, frame = cap.read()
    if not ret: break

    current_time = time.time()
    
    if (current_time - last_send_time > SEND_INTERVAL):
        if api_thread is None or not api_thread.is_alive():
            last_send_time = current_time
            api_thread = threading.Thread(target=send_frame_to_api, args=(frame.copy(),))
            api_thread.start()

    with lock:
        found = current_result["found"]
        text = current_result["gesture"]
        emoji = current_result["emoji"]
        conf = current_result["confidence"]
        box = current_result["box"]

    if found and len(box) == 4:
        x1, y1, x2, y2 = box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)

    cv2.rectangle(frame, (0, 0), (640, 90), (0, 0, 0), -1)

    if found:
        display_str = f"{text} {emoji}"
        frame = put_text_pil(frame, display_str, (20, 10), font_size=60)
        cv2.putText(frame, f"{conf*100:.0f}%", (x1, y1-10) if box else (20, 80), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        cv2.circle(frame, (610, 50), 8, (0, 255, 0), -1)
    else:
        frame = put_text_pil(frame, "Scan Hand...", (20, 15), font_size=40, color=(150, 150, 150))
        cv2.circle(frame, (610, 50), 8, (0, 0, 255), -1)

    cv2.imshow("Client Turbo", frame)
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()