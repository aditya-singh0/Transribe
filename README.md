# Transribe

# LJSpeech Transcription API

A REST API for transcribing audio files from the LJSpeech dataset using OpenAI's Whisper model.

## Features

- 📁 Browse 13,100+ audio files from the LJSpeech dataset via API
- 🔍 Search files by ID
- 🎤 Transcribe audio files using Whisper
- 📝 Compare transcriptions with ground truth from metadata
- 🎵 Serve audio files via API

## Dataset

The LJSpeech dataset contains:
- **13,100 audio clips** (WAV format, 22050 Hz)
- **Metadata** with transcriptions for each file
- **Total duration**: ~24 hours
- **Format**: Single speaker reading passages from public domain books

## Requirements

- Python 3.8 or higher
- pip (Python package manager)
- LJSpeech-1.1 dataset in the project directory

## Installation

1. Install Python dependencies:
```bash
pip install -r requirements.txt
```

2. Ensure the LJSpeech dataset is in the `LJSpeech-1.1/` directory with:
   - `metadata.csv` file
   - `wavs/` directory containing audio files

## Usage

1. Start the Flask server:
```bash
python app.py
```

2. The API will be available at:
```
http://localhost:5000
```

3. Use the API endpoints to:
   - List files: `GET /api/files?page=1&per_page=50`
   - Transcribe: `POST /api/transcribe/<file_id>`
   - Get audio: `GET /api/audio/<file_id>`
   - Get metadata: `GET /api/metadata/<file_id>`
   - Get stats: `GET /api/stats`

## API Endpoints

- `GET /api/files` - List files with pagination and search
- `POST /api/transcribe/<file_id>` - Transcribe a specific file
- `GET /api/audio/<file_id>` - Get audio file
- `GET /api/metadata/<file_id>` - Get metadata for a file
- `GET /api/stats` - Get dataset statistics

## Model Configuration

The application uses Whisper's "base" model by default. You can change this in `app.py`:

```python
model = whisper.load_model("base")
```

Available models (from fastest to most accurate):
- `tiny` - Fastest, least accurate
- `base` - Balanced (default)
- `small` - Better accuracy
- `medium` - High accuracy
- `large` - Best accuracy, slowest

## File Structure

```
Transcribe/
├── app.py                 # Flask API backend
├── requirements.txt       # Python dependencies
└── LJSpeech-1.1/         # Dataset directory (excluded from git)
    ├── metadata.csv      # File metadata
    └── wavs/             # Audio files
```

## Troubleshooting

- **Model download**: The first run will download the Whisper model (~150MB)
- **Slow transcription**: Try using a smaller model (e.g., 'tiny')
- **Memory issues**: Use a smaller model or process files individually
- **File not found**: Ensure the LJSpeech dataset is properly extracted

## License

This application is open source. The LJSpeech dataset is in the public domain.

