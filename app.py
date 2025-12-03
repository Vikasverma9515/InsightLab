from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import os
import pandas as pd
import uuid
import json
from datetime import datetime
from ml_engine import (
    train_model_with_progress,
    save_model,
    load_model,
    make_prediction,
    preprocess_and_analyze
)

app = Flask(__name__, static_folder='web')
CORS(app)

# Configure upload folder
UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024  # 10MB max file size

# Store training sessions
training_sessions = {}
trained_models = {}


@app.route('/')
def index():
    """Serve the main HTML page"""
    return send_from_directory('web', 'index.html')


@app.route('/<path:path>')
def serve_static(path):
    """Serve static files"""
    return send_from_directory('web', path)


@app.route('/api/upload', methods=['POST'])
def upload_file():
    """Handle CSV file upload"""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not file.filename.endswith('.csv'):
            return jsonify({'error': 'Only CSV files are allowed'}), 400
        
        # Generate unique filename
        file_id = str(uuid.uuid4())
        filename = f"{file_id}.csv"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        
        # Save file
        file.save(filepath)
        
        # Read and validate CSV
        try:
            df = pd.read_csv(filepath)
            
            # Get basic info
            info = {
                'file_id': file_id,
                'filename': file.filename,
                'rows': len(df),
                'columns': len(df.columns),
                'column_names': df.columns.tolist(),
                'preview': df.head(5).to_dict('records')
            }
            
            return jsonify(info), 200
            
        except Exception as e:
            # Clean up invalid file
            os.remove(filepath)
            return jsonify({'error': f'Invalid CSV file: {str(e)}'}), 400
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/columns/<file_id>', methods=['GET'])
def get_columns(file_id):
    """Get column names from uploaded CSV"""
    try:
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], f"{file_id}.csv")
        
        if not os.path.exists(filepath):
            return jsonify({'error': 'File not found'}), 404
        
        df = pd.read_csv(filepath)
        
        return jsonify({
            'columns': df.columns.tolist()
        }), 200
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/preprocess', methods=['POST'])
def preprocess_data_endpoint():
    """Preprocess data and return analysis"""
    try:
        data = request.json
        
        if 'file_id' not in data:
            return jsonify({'error': 'Missing file_id'}), 400
            
        file_id = data['file_id']
        target_column = data.get('target_column')
        
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], f"{file_id}.csv")
        
        if not os.path.exists(filepath):
            return jsonify({'error': 'File not found'}), 404
            
        df = pd.read_csv(filepath)
        
        # Perform preprocessing analysis
        analysis = preprocess_and_analyze(df, target_column)
        
        return jsonify(analysis), 200
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/train', methods=['POST'])
def train_model():
    """Train ML model with progress tracking"""
    try:
        data = request.json
        
        # Validate input
        required_fields = ['file_id', 'target_column', 'model_type', 'model_name']
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'Missing required field: {field}'}), 400
        
        file_id = data['file_id']
        target_column = data['target_column']
        model_type = data['model_type']
        model_name = data['model_name']
        scaler_type = data.get('scaler_type', 'standard')
        
        # Load CSV
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], f"{file_id}.csv")
        if not os.path.exists(filepath):
            return jsonify({'error': 'File not found'}), 404
        
        df = pd.read_csv(filepath)
        
        # Validate target column
        if target_column not in df.columns:
            return jsonify({'error': f'Target column "{target_column}" not found'}), 400
        
        # Create training session
        session_id = str(uuid.uuid4())
        training_sessions[session_id] = {
            'progress': 0,
            'status': 'starting',
            'started_at': datetime.now().isoformat()
        }
        
        # Define progress callback
        def update_progress(progress, status):
            training_sessions[session_id]['progress'] = progress
            training_sessions[session_id]['status'] = status
        
        # Train model
        try:
            result = train_model_with_progress(
                df, 
                target_column, 
                model_type,
                scaler_type,
                update_progress
            )
            
            # Save model
            metadata = {
                'model_name': model_name,
                'model_type': model_type,
                'target_column': target_column,
                'scaler_type': scaler_type,
                'feature_names': result['feature_names'],
                'metrics': result['metrics'],
                'trained_at': datetime.now().isoformat()
            }
            
            model_path = save_model(result['model'], model_name, metadata)
            
            # Store in memory for quick access
            trained_models[session_id] = {
                'model': result['model'],
                'metadata': metadata,
                'visualizations': result['visualizations']
            }
            
            # Update session
            training_sessions[session_id]['progress'] = 100
            training_sessions[session_id]['status'] = 'complete'
            training_sessions[session_id]['completed_at'] = datetime.now().isoformat()
            
            return jsonify({
                'session_id': session_id,
                'model_name': model_name,
                'metrics': result['metrics'],
                'visualizations': result['visualizations'],
                'feature_names': result['feature_names']
            }), 200
            
        except Exception as e:
            training_sessions[session_id]['status'] = 'failed'
            training_sessions[session_id]['error'] = str(e)
            return jsonify({'error': f'Training failed: {str(e)}'}), 500
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/progress/<session_id>', methods=['GET'])
def get_progress(session_id):
    """Get training progress for a session"""
    if session_id not in training_sessions:
        return jsonify({'error': 'Session not found'}), 404
    
    return jsonify(training_sessions[session_id]), 200


@app.route('/api/predict', methods=['POST'])
def predict():
    """Make prediction using trained model"""
    try:
        data = request.json
        
        if 'session_id' not in data:
            return jsonify({'error': 'Missing session_id'}), 400
        
        if 'input_data' not in data:
            return jsonify({'error': 'Missing input_data'}), 400
        
        session_id = data['session_id']
        input_data = data['input_data']
        
        # Get model from session
        if session_id not in trained_models:
            return jsonify({'error': 'Model not found. Please train a model first.'}), 404
        
        model_data = trained_models[session_id]
        model = model_data['model']
        feature_names = model_data['metadata']['feature_names']
        
        # Make prediction
        result = make_prediction(model, input_data, feature_names)
        
        return jsonify(result), 200
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/models', methods=['GET'])
def list_models():
    """List all trained models"""
    try:
        model_dir = os.path.join(os.path.dirname(__file__), 'trained_model')
        
        if not os.path.exists(model_dir):
            return jsonify({'models': []}), 200
        
        models = []
        for filename in os.listdir(model_dir):
            if filename.endswith('_metadata.json'):
                with open(os.path.join(model_dir, filename), 'r') as f:
                    metadata = json.load(f)
                    models.append(metadata)
        
        return jsonify({'models': models}), 200
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    print("🚀 ML Model Training Server Starting...")
    print("📍 Server running at: http://localhost:5001")
    print("📊 Open your browser and navigate to the URL above")
    print("-" * 50)
    app.run(debug=True, host='0.0.0.0', port=5001)
