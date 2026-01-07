import os
import csv
import json
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import whisper

app = Flask(__name__)
CORS(app)

# Configuration
LJSPEECH_DIR = 'LJSpeech-1.1'
METADATA_FILE = os.path.join(LJSPEECH_DIR, 'metadata.csv')
WAVS_DIR = os.path.join(LJSPEECH_DIR, 'wavs')

# Load Whisper model
print("Loading Whisper model...")
model = whisper.load_model("base")
print("Model loaded successfully!")

# Load metadata
metadata_cache = {}

def load_metadata():
    """Load metadata from CSV file"""
    global metadata_cache
    if metadata_cache:
        return metadata_cache
    
    metadata_cache = {}
    try:
        with open(METADATA_FILE, 'r', encoding='utf-8') as f:
            reader = csv.reader(f, delimiter='|')
            for row in reader:
                if len(row) >= 3:
                    file_id = row[0].strip()
                    transcription = row[1].strip()
                    normalized = row[2].strip()
                    metadata_cache[file_id] = {
                        'transcription': transcription,
                        'normalized': normalized
                    }
        print(f"Loaded {len(metadata_cache)} metadata entries")
    except Exception as e:
        print(f"Error loading metadata: {e}")
    
    return metadata_cache

@app.route('/')
def index():
    return jsonify({
        'message': 'LJSpeech Transcription API',
        'endpoints': {
            'GET /api/files': 'List audio files with pagination',
            'POST /api/transcribe/<file_id>': 'Transcribe a specific file',
            'GET /api/audio/<file_id>': 'Get audio file',
            'GET /api/metadata/<file_id>': 'Get metadata for a file',
            'GET /api/stats': 'Get dataset statistics',
            'GET /health': 'Health check'
        }
    })

@app.route('/api/files', methods=['GET'])
def list_files():
    """List all audio files in the dataset"""
    try:
        page = int(request.args.get('page', 1))
        per_page = int(request.args.get('per_page', 50))
        search = request.args.get('search', '').strip().lower()
        
        # Get all WAV files
        wav_files = [f for f in os.listdir(WAVS_DIR) if f.endswith('.wav')]
        wav_files.sort()
        
        # Filter by search if provided
        if search:
            wav_files = [f for f in wav_files if search in f.lower()]
        
        # Paginate
        total = len(wav_files)
        start = (page - 1) * per_page
        end = start + per_page
        paginated_files = wav_files[start:end]
        
        # Get metadata for files
        metadata = load_metadata()
        files_data = []
        for filename in paginated_files:
            file_id = filename.replace('.wav', '')
            file_metadata = metadata.get(file_id, {})
            files_data.append({
                'id': file_id,
                'filename': filename,
                'transcription': file_metadata.get('transcription', ''),
                'normalized': file_metadata.get('normalized', '')
            })
        
        return jsonify({
            'files': files_data,
            'pagination': {
                'page': page,
                'per_page': per_page,
                'total': total,
                'pages': (total + per_page - 1) // per_page
            }
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/transcribe/<file_id>', methods=['POST'])
def transcribe_file(file_id):
    """Transcribe a specific file from the dataset"""
    try:
        # Construct file path
        filename = f"{file_id}.wav"
        file_path = os.path.join(WAVS_DIR, filename)
        
        if not os.path.exists(file_path):
            return jsonify({'error': 'File not found'}), 404
        
        # Get ground truth from metadata
        metadata = load_metadata()
        ground_truth = metadata.get(file_id, {})
        
        # Transcribe audio
        result = model.transcribe(file_path)
        transcription = result["text"].strip()
        
        return jsonify({
            'success': True,
            'file_id': file_id,
            'filename': filename,
            'transcription': transcription,
            'language': result.get('language', 'unknown'),
            'ground_truth': {
                'transcription': ground_truth.get('transcription', ''),
                'normalized': ground_truth.get('normalized', '')
            }
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/audio/<file_id>', methods=['GET'])
def get_audio(file_id):
    """Serve audio file"""
    try:
        filename = f"{file_id}.wav"
        file_path = os.path.join(WAVS_DIR, filename)
        
        if not os.path.exists(file_path):
            return jsonify({'error': 'File not found'}), 404
        
        return send_file(file_path, mimetype='audio/wav')
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/metadata/<file_id>', methods=['GET'])
def get_metadata(file_id):
    """Get metadata for a specific file"""
    try:
        metadata = load_metadata()
        file_metadata = metadata.get(file_id, {})
        
        if not file_metadata:
            return jsonify({'error': 'Metadata not found'}), 404
        
        return jsonify({
            'file_id': file_id,
            'transcription': file_metadata.get('transcription', ''),
            'normalized': file_metadata.get('normalized', '')
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/stats', methods=['GET'])
def get_stats():
    """Get dataset statistics"""
    try:
        metadata = load_metadata()
        wav_files = [f for f in os.listdir(WAVS_DIR) if f.endswith('.wav')]
        
        return jsonify({
            'total_files': len(wav_files),
            'total_metadata': len(metadata),
            'dataset_name': 'LJSpeech-1.1'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'healthy', 'model': 'loaded'})

if __name__ == '__main__':
    # Pre-load metadata
    load_metadata()
    app.run(debug=True, host='0.0.0.0', port=5000)

