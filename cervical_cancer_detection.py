import cv2
import numpy as np
from PIL import Image, ImageTk
import os
import pymongo
from pymongo import MongoClient
import pandas as pd
from datetime import datetime
import tensorflow as tf
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.models import load_model
import bcrypt
from flask import Flask, render_template, request, jsonify, send_file
from werkzeug.utils import secure_filename
import json
from openpyxl.styles import PatternFill
import math

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Create uploads folder if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load the trained CNN model
try:
    model = load_model('cervical_cancer_model.h5')
    print("CNN model loaded successfully!")
except Exception as e:
    print(f"Error loading CNN model: {e}")
    model = None

# Load class indices
try:
    class_indices = pd.read_csv('class_indices.csv')
    class_names = dict(zip(class_indices['index'], class_indices['class']))
    print("Class indices loaded successfully!")
except Exception as e:
    print(f"Error loading class indices: {e}")
    class_names = {}

# MongoDB connection
client = MongoClient('mongodb://localhost:27017/')
db = client['cervical_cancer_db']
patients_collection = db['patients']
doctors_collection = db['doctors']

# Routes
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/login', methods=['GET', 'POST'])
def login_page():
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register_page():
    return render_template('register.html')

@app.route('/dashboard')
def dashboard():
    # For demonstration, pass a placeholder doctor name
    return render_template('dashboard.html', doctor_name='Name')

@app.route('/records')
def records():
    # Fetch records from the database
    records = list(patients_collection.find({}, {'_id': 0}))
    for record in records:
        if 'timestamp' in record:
            record['date'] = record['timestamp'].strftime('%Y-%m-%d %H:%M')
        else:
            record['date'] = ''
    return render_template('records.html', records=records)

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/api/login', methods=['POST'])
def login():
    data = request.get_json()
    email = data.get('email')
    password = data.get('password')
    
    doctor = doctors_collection.find_one({"email": email})
    if doctor and bcrypt.checkpw(password.encode('utf-8'), doctor['password']):
        return jsonify({
            "success": True,
            "name": doctor['name']
        })
    return jsonify({"success": False, "message": "Invalid email or password"}), 401

@app.route('/api/register', methods=['POST'])
def register():
    data = request.get_json()
    name = data.get('name')
    email = data.get('email')
    password = data.get('password')
    
    if doctors_collection.find_one({"email": email}):
        return jsonify({"success": False, "message": "Email already registered"}), 400
    
    hashed_password = bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt())
    doctors_collection.insert_one({
        "name": name,
        "email": email,
        "password": hashed_password
    })
    
    return jsonify({"success": True})

def analyze_pap_smear(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return None, "Invalid image"
    
    # Basic image validation
    height, width = img.shape[:2]
    if width < 200 or height < 200:
        return None, "Image resolution too low"
    
    # Convert to RGB (model expects RGB)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Resize to model's expected input size
    img_resized = cv2.resize(img_rgb, (224, 224))
    
    # Normalize pixel values
    img_normalized = img_resized / 255.0
    
    # Add batch dimension
    img_batch = np.expand_dims(img_normalized, axis=0)
    
    # Get CNN prediction if model is loaded
    if model is not None:
        try:
            # Get predictions from the model
            predictions = model.predict(img_batch)
            predicted_class = np.argmax(predictions[0])
            confidence = float(predictions[0][predicted_class])
            
            # Get class name from index
            class_name = class_names.get(predicted_class, "Unknown")
            
            # Advanced image analysis
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            mean_intensity = np.mean(gray)
            std_intensity = np.std(gray)
            edges = cv2.Canny(gray, 100, 200)
            edge_density = np.sum(edges) / (gray.shape[0] * gray.shape[1])
            
            # Calculate image features
            complexity = std_intensity * edge_density
            texture_score = np.mean(cv2.Laplacian(gray, cv2.CV_64F))
            contrast_score = std_intensity / mean_intensity if mean_intensity > 0 else 0
            
            # Calculate risk score components
            cnn_score = confidence * 100
            texture_score_norm = min(texture_score / 100, 1) * 100
            contrast_score_norm = min(contrast_score * 50, 100)
            
            # Weighted risk score calculation
            risk_score = (
                cnn_score * 0.5 +  # CNN confidence weight
                texture_score_norm * 0.3 +  # Texture analysis weight
                contrast_score_norm * 0.2  # Contrast analysis weight
            )
            
            # Determine risk category and message
            if risk_score > 75 and confidence > 0.8:
                risk = "High"
                result = f"High confidence detection of {class_name}. Please consult a healthcare provider immediately."
            elif risk_score > 50 and confidence > 0.6:
                risk = "Medium"
                result = f"Moderate detection of {class_name}. Regular monitoring recommended."
            elif risk_score > 25 and confidence > 0.4:
                risk = "Low"
                result = f"Low confidence detection of {class_name}. Continue regular check-ups."
            else:
                risk = "Very Low"
                result = f"No significant patterns detected. Continue regular check-ups."
            
            # Add detailed analysis to result
            result += f"\n\nDetailed Analysis:"
            result += f"\n- CNN Confidence: {confidence:.2%}"
            result += f"\n- Texture Score: {texture_score:.2f}"
            result += f"\n- Contrast Score: {contrast_score:.2f}"
            result += f"\n- Image Complexity: {complexity:.2f}"
            result += f"\n- Risk Score Components:"
            result += f"\n  * CNN Component: {cnn_score:.1f}%"
            result += f"\n  * Texture Component: {texture_score_norm:.1f}%"
            result += f"\n  * Contrast Component: {contrast_score_norm:.1f}%"
            
        except Exception as e:
            print(f"Error in CNN prediction: {e}")
            return rule_based_analysis(img)
    else:
        return rule_based_analysis(img)
    
    return {
        "result": result,
        "risk": risk,
        "risk_percentage": min(risk_score, 95),  # Cap at 95%
        "confidence": confidence,
        "class_name": class_name,
        "image_stats": {
            "mean_intensity": float(mean_intensity),
            "std_intensity": float(std_intensity),
            "edge_density": float(edge_density),
            "complexity": float(complexity),
            "texture_score": float(texture_score),
            "contrast_score": float(contrast_score),
            "cnn_score": float(cnn_score),
            "texture_score_norm": float(texture_score_norm),
            "contrast_score_norm": float(contrast_score_norm)
        }
    }, None

def rule_based_analysis(img):
    """Fallback analysis method using traditional image processing"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mean_intensity = np.mean(gray)
    std_intensity = np.std(gray)
    edges = cv2.Canny(gray, 100, 200)
    edge_density = np.sum(edges) / (gray.shape[0] * gray.shape[1])
    
    # Calculate image features
    complexity = std_intensity * edge_density
    texture_score = np.mean(cv2.Laplacian(gray, cv2.CV_64F))
    contrast_score = std_intensity / mean_intensity if mean_intensity > 0 else 0
    
    # Calculate risk score components
    texture_score_norm = min(texture_score / 100, 1) * 100
    contrast_score_norm = min(contrast_score * 50, 100)
    intensity_score = min(std_intensity / 2, 100)
    
    # Weighted risk score calculation
    risk_score = (
        texture_score_norm * 0.4 +  # Texture analysis weight
        contrast_score_norm * 0.3 +  # Contrast analysis weight
        intensity_score * 0.3  # Intensity analysis weight
    )
    
    # Determine risk category
    if risk_score > 75 and std_intensity > 60:
        risk = "High"
        result = "Suspicious patterns detected! Please consult a healthcare provider immediately."
    elif risk_score > 50 and std_intensity > 40:
        risk = "Medium"
        result = "Moderate patterns detected. Regular monitoring recommended."
    elif risk_score > 25 and std_intensity > 30:
        risk = "Low"
        result = "Low risk patterns detected. Continue regular check-ups."
    else:
        risk = "Very Low"
        result = "No significant patterns detected. Continue regular check-ups."
    
    # Add analysis details
    result += f"\n\nDetailed Analysis:"
    result += f"\n- Texture Score: {texture_score:.2f}"
    result += f"\n- Contrast Score: {contrast_score:.2f}"
    result += f"\n- Image Complexity: {complexity:.2f}"
    result += f"\n- Risk Score Components:"
    result += f"\n  * Texture Component: {texture_score_norm:.1f}%"
    result += f"\n  * Contrast Component: {contrast_score_norm:.1f}%"
    result += f"\n  * Intensity Component: {intensity_score:.1f}%"
    
    return {
        "result": result,
        "risk": risk,
        "risk_percentage": min(risk_score, 95),
        "image_stats": {
            "mean_intensity": float(mean_intensity),
            "std_intensity": float(std_intensity),
            "edge_density": float(edge_density),
            "complexity": float(complexity),
            "texture_score": float(texture_score),
            "contrast_score": float(contrast_score),
            "texture_score_norm": float(texture_score_norm),
            "contrast_score_norm": float(contrast_score_norm),
            "intensity_score": float(intensity_score)
        }
    }, None

@app.route('/api/upload', methods=['POST'])
def upload_image():
    if 'image' not in request.files:
        return jsonify({"success": False, "message": "Invalid input image upload valid image"}), 400
    
    file = request.files['image']
    if file.filename == '':
        return jsonify({"success": False, "message": "Invalid input image upload valid image"}), 400
    
    # Only accept .bmp images
    if not file.filename.lower().endswith('.bmp'):
        return jsonify({"success": False, "message": "Invalid input image upload valid image"}), 400
    
    if file:
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Validate image
        try:
            image = cv2.imread(filepath)
            if image is None:
                return jsonify({"success": False, "message": "Invalid input image upload valid image"}), 400
            
            # Convert to grayscale for analysis
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Stricter pap smear image validation
            height, width = image.shape[:2]
            if width < 200 or height < 200:
                return jsonify({"success": False, "message": "Invalid input image upload valid image"}), 400
            mean_intensity = np.mean(gray)
            std_intensity = np.std(gray)
            entropy = calculate_entropy(gray)
            if mean_intensity < 80 or mean_intensity > 180 or std_intensity < 30 or entropy < 4.0:
                return jsonify({"success": False, "message": "Invalid input image upload valid image"}), 400
            edges = cv2.Canny(gray, 100, 200)
            edge_density = np.sum(edges) / (width * height)
            if edge_density < 0.02 or edge_density > 0.15:
                return jsonify({"success": False, "message": "Invalid input image upload valid image"}), 400
            return jsonify({"success": True, "filename": filename})
        except Exception as e:
            return jsonify({"success": False, "message": "Invalid input image upload valid image"}), 400

@app.route('/api/analyze', methods=['POST'])
def analyze_image():
    if 'image' not in request.files:
        return jsonify({"success": False, "message": "No image uploaded"}), 400
    file = request.files['image']
    if file.filename == '':
        return jsonify({"success": False, "message": "No image selected"}), 400
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)
    analysis, error = analyze_pap_smear(filepath)
    if error:
        return jsonify({"success": False, "message": error}), 400
    # Optionally save to database
    patient_data = {
        "name": request.form.get('patientName', 'N/A'),
        "age": request.form.get('patientAge', 'N/A'),
        "gender": request.form.get('patientGender', 'N/A'),
        "risk_percentage": analysis['risk_percentage'],
        "severity": analysis['risk'],
        "timestamp": datetime.now()
    }
    patients_collection.insert_one(patient_data)
    return jsonify({"success": True, **analysis})

@app.route('/api/records')
def get_records():
    try:
        records = list(patients_collection.find({}, {'_id': 0}))
        for record in records:
            record['timestamp'] = record['timestamp'].strftime("%Y-%m-%d %H:%M")
            record['risk_percentage'] = float(record['risk_percentage'])
        return jsonify(records)
    except Exception as e:
        return jsonify([])

@app.route('/api/download')
def download_records():
    try:
        records = list(patients_collection.find({}, {'_id': 0}))
        df = pd.DataFrame([{
            'Name': record['name'],
            'Age': record['age'],
            'Gender': record['gender'],
            'Risk Percentage': f"{record['risk_percentage']:.2f}%",
            'Severity': record['severity'],
            'Date': record['timestamp'].strftime("%Y-%m-%d %H:%M")
        } for record in records])
        excel_path = os.path.join(app.config['UPLOAD_FOLDER'], 'patient_records.xlsx')
        with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
            df.to_excel(writer, index=False, sheet_name='Patient Records')
            workbook = writer.book
            worksheet = writer.sheets['Patient Records']
            for idx, col in enumerate(df.columns):
                max_length = max(
                    df[col].astype(str).apply(len).max(),
                    len(col)
                )
                worksheet.column_dimensions[chr(65 + idx)].width = max_length + 2
            for row in worksheet.iter_rows(min_row=1, max_row=1):
                for cell in row:
                    cell.font = cell.font.copy(bold=True)
                    cell.fill = PatternFill(start_color="4A90E2", end_color="4A90E2", fill_type="solid")
                    cell.font = cell.font.copy(color="FFFFFF")
        return send_file(
            excel_path,
            as_attachment=True,
            download_name='patient_records.xlsx',
            mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
        )
    except Exception as e:
        return jsonify({"success": False, "message": "Failed to generate Excel file"}), 500

@app.route('/api/logout', methods=['POST'])
def logout():
    return jsonify({"success": True})

def calculate_entropy(gray_img):
    # Calculate histogram
    hist = cv2.calcHist([gray_img], [0], None, [256], [0, 256])
    hist = hist.ravel() / hist.sum()
    # Remove zeros for log2
    hist = hist[hist > 0]
    entropy = -np.sum(hist * np.log2(hist))
    return float(entropy)

if __name__ == '__main__':
    app.run(debug=True) 