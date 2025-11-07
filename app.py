from flask import Flask, request, jsonify
from ultralytics import YOLO
from flask_cors import CORS
import tempfile
import os

app = Flask(__name__)
CORS(app)
model = YOLO('yolov8n.pt')

@app.route('/detect', methods=['POST'])
def detect():

    print('detected called .... ')
    file = request.files['image']

    if file == None:
        print('image not found !')
    
    # Safe temporary file creation
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as temp_file:
        file.save(temp_file.name)
        temp_path = temp_file.name

    # Run YOLO detection
    results = model(temp_path)
    detections = []
    for box in results[0].boxes:
        detections.append({
            "class": model.names[int(box.cls)],
            "confidence": float(box.conf),
            "bbox": box.xyxy.tolist()[0]
        })
    
    print(detections)

    # Clean up
    os.remove(temp_path)
    return jsonify(detections)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
