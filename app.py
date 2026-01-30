from flask import Flask, render_template, request, jsonify
from keras.preprocessing import image
from keras.models import Model
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import os
import cv2
from werkzeug.utils import secure_filename
from keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input
from logger import setup_logger

app = Flask(__name__)

# Set up logger
logger = setup_logger()

UPLOAD_FOLDER = 'static/uploads'
DIFF_FOLDER = 'static/diff'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(DIFF_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['DIFF_FOLDER'] = DIFF_FOLDER

# Load VGG16 model for feature extraction
base_model = MobileNetV2(weights='imagenet', include_top=False, pooling='avg')
model = base_model

def extract_features(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    x = image.img_to_array(img)
    x = np.expand_dims(x, axis=0)
    x = preprocess_input(x)
    features = model.predict(x)
    return features

def compute_similarity(features1, features2):
    similarity = cosine_similarity(features1, features2)[0][0]
    return round(similarity * 100, 2)

def compute_difference_image(img1_path, img2_path, output_path):
    img1 = cv2.imread(img1_path)
    img2 = cv2.imread(img2_path)

    # Resize both images to same shape
    img1 = cv2.resize(img1, (224, 224))
    img2 = cv2.resize(img2, (224, 224))

    # Compute absolute difference
    diff = cv2.absdiff(img1, img2)
    gray_diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)

    # Create heatmap
    heatmap = cv2.applyColorMap(gray_diff, cv2.COLORMAP_JET)

    # Overlay heatmap on original image
    overlay = cv2.addWeighted(img1, 0.6, heatmap, 0.6, 0)

    cv2.imwrite(output_path, overlay)
    return output_path

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        if 'image1' not in request.files or 'image2' not in request.files:
            return render_template('index.html', error="Please upload two images.")

        image1 = request.files['image1']
        image2 = request.files['image2']

        if image1.filename == '' or image2.filename == '':
            return render_template('index.html', error="Please select both images.")

        img1_path = os.path.join(app.config['UPLOAD_FOLDER'], secure_filename(image1.filename))
        img2_path = os.path.join(app.config['UPLOAD_FOLDER'], secure_filename(image2.filename))
        image1.save(img1_path)
        image2.save(img2_path)

        # Extract deep features
        features1 = extract_features(img1_path)
        features2 = extract_features(img2_path)

        # Compute similarity
        similarity_score = compute_similarity(features1, features2)

        # Generate semantic difference image
        diff_path = os.path.join(app.config['DIFF_FOLDER'], 'difference.jpg')
        diff_img_path = compute_difference_image(img1_path, img2_path, diff_path)

        return render_template('index.html',
                               image1=img1_path,
                               image2=img2_path,
                               diff_image=diff_img_path,
                               similarity=similarity_score)

    return render_template('index.html')

@app.route('/welcome', methods=['GET'])
def welcome():
    """
    Returns a welcome message
    """
    logger.info(f"Request received: {request.method} {request.path}")
    return jsonify({'message': 'Welcome to the Image Similarity App!'})

if __name__ == '__main__':
    app.run(debug=True)
