# Spam Sentinel (AI Email Spam Detector)

A Flask + TensorFlow web application that detects whether an email message is **SPAM** or **HAM** using a pre-trained deep learning model.

## Features
- Simple web UI for pasting an email message
- REST API endpoint for predictions: `POST /predict`
- Loads the trained model and tokenizer once at startup

## Tech Stack
- **Python**
- **Flask** (web server + API)
- **TensorFlow / Keras** (spam detection model)
- **NumPy**
- **NLTK** (stopwords)
- **pickle** (tokenizer)

## Project Files
- `app.py` — Flask app (UI + `/predict` endpoint)
- `Test.py` — Offline/local inference testing script
- `spam_detection_model.h5` — Trained model
- `tokenizer.pickle` — Tokenizer used for preprocessing

## How It Works
1. **Preprocess text** (same approach used for inference):
   - Removes the word `Subject` (if present)
   - Removes punctuation
   - Removes English stopwords
   - Lowercases remaining words
2. Converts cleaned text into token ids using the saved tokenizer.
3. Pads/truncates sequences to `maxlen=100`.
4. Model predicts a probability between 0 and 1.
5. Classification rule:
   - `prediction >= 0.5` → **SPAM**
   - otherwise → **HAM**

## Setup
> It’s recommended to use a virtual environment.

```bash
python -m venv venv
venv\Scripts\activate
```

Install dependencies (adjust versions if needed):

```bash
pip install flask flask-cors tensorflow nltk numpy
```

NLTK stopwords may require downloading once:

```bash
python -c "import nltk; nltk.download('stopwords')"
```

## Run the Web App
```bash
python app.py
```

Then open:
- **http://localhost:5000**

## API Usage (`POST /predict`)
Endpoint:
- `POST http://localhost:5000/predict`

Request body (JSON):
```json
{
  "email_text": "Paste your email message here"
}
```

Example using `curl`:
```bash
curl -X POST http://localhost:5000/predict \\
  -H "Content-Type: application/json" \\
  -d "{\"email_text\":\"Subject: Congratulations! You won a prize.\"}"
```

Response (JSON):
```json
{
  "status": "success",
  "prediction": "SPAM",
  "confidence_score": "73.21%"
}
```

## Test Locally (Without the Web UI)
Run:
```bash
python Test.py
```

This will load the model + tokenizer and print predictions for two example email strings.

## Notes
- The model and tokenizer files (`spam_detection_model.h5`, `tokenizer.pickle`) are expected to be in the same directory as `app.py`.
- The confidence score returned by `app.py` is computed from the model probability and the chosen class.

## License
Add your license information here (e.g., MIT).

