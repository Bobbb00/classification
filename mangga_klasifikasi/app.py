from flask import Flask, render_template, request, redirect, url_for
from werkzeug.utils import secure_filename
import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import base64
from io import BytesIO
from PIL import Image

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads/'

# Load model (ganti path jika perlu)
MODEL_PATH = 'model/vgg16_mangga.h5'
model = None
if os.path.exists(MODEL_PATH):
    model = load_model(MODEL_PATH)

# Kelas penyakit (ubah sesuai model Anda)
CLASSES = ['Antraknosa', 'Bercak Daun', 'Busuk Buah', 'Sehat']

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Kamera: menerima base64 dari image_data
    if 'image_data' in request.form and request.form['image_data']:
        data_url = request.form['image_data']
        header, encoded = data_url.split(',', 1)
        img_bytes = base64.b64decode(encoded)
        img = Image.open(BytesIO(img_bytes)).convert('RGB')
        img = img.resize((224, 224))
        x = np.array(img)
        x = np.expand_dims(x, axis=0)
        x = x / 255.0
        if model:
            preds = model.predict(x)
            pred_class = CLASSES[np.argmax(preds)]
            confidence = float(np.max(preds))
        else:
            pred_class = 'Model not found'
            confidence = 0.0
        # Simpan preview ke static/uploads agar bisa ditampilkan di result
        preview_path = os.path.join(app.config['UPLOAD_FOLDER'], 'preview.png')
        img.save(preview_path)
        return render_template('result.html', filename='preview.png', pred_class=pred_class, confidence=confidence)
    # Fallback: upload file manual
    if 'file' in request.files:
        file = request.files['file']
        if file.filename == '':
            return redirect(request.url)
        if file:
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            img = image.load_img(filepath, target_size=(224, 224))
            x = image.img_to_array(img)
            x = np.expand_dims(x, axis=0)
            x = x / 255.0
            if model:
                preds = model.predict(x)
                pred_class = CLASSES[np.argmax(preds)]
                confidence = float(np.max(preds))
            else:
                pred_class = 'Model not found'
                confidence = 0.0
            return render_template('result.html', filename=filename, pred_class=pred_class, confidence=confidence)
    return redirect(url_for('index'))

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return redirect(url_for('static', filename='uploads/' + filename))

if __name__ == '__main__':
    if not os.path.exists(app.config['UPLOAD_FOLDER']):
        os.makedirs(app.config['UPLOAD_FOLDER'])
    app.run(debug=True)
