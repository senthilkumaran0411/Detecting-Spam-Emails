import string
import pickle
import numpy as np
import tensorflow as tf
from flask import Flask, request, jsonify, render_template_string
from flask_cors import CORS
from tensorflow.keras.preprocessing.sequence import pad_sequences
from nltk.corpus import stopwords

# Initialize the Flask Application
app = Flask(__name__)
CORS(app)

# --- HOME PAGE ROUTE ---
@app.route('/')
def home():
    return render_template_string('''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Spam Sentinel - AI Email Detector</title>
    <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&family=Plus+Jakarta+Sans:wght@300;400;500;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-color: #0b0f19;
            --card-bg: rgba(20, 27, 45, 0.75);
            --primary: #6366f1;
            --primary-hover: #4f46e5;
            --spam-color: #ef4444;
            --ham-color: #10b981;
            --text-main: #f3f4f6;
            --text-muted: #9ca3af;
            --border-color: rgba(255, 255, 255, 0.08);
        }
        
        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }
        
        body {
            font-family: 'Plus Jakarta Sans', sans-serif;
            background-color: var(--bg-color);
            color: var(--text-main);
            min-height: 100vh;
            display: flex;
            align-items: center;
            justify-content: center;
            overflow-x: hidden;
            background-image: 
                radial-gradient(circle at 10% 20%, rgba(99, 102, 241, 0.15) 0%, transparent 40%),
                radial-gradient(circle at 90% 80%, rgba(16, 185, 129, 0.1) 0%, transparent 40%);
        }
        
        .container {
            width: 100%;
            max-width: 650px;
            padding: 2rem;
            z-index: 1;
        }
        
        .card {
            background: var(--card-bg);
            backdrop-filter: blur(16px);
            -webkit-backdrop-filter: blur(16px);
            border: 1px solid var(--border-color);
            border-radius: 24px;
            padding: 2.5rem;
            box-shadow: 0 20px 40px rgba(0, 0, 0, 0.35);
            transition: transform 0.3s ease, box-shadow 0.3s ease;
        }
        
        .header {
            text-align: center;
            margin-bottom: 2rem;
        }
        
        .header h1 {
            font-family: 'Outfit', sans-serif;
            font-size: 2.5rem;
            font-weight: 800;
            background: linear-gradient(135deg, #a5b4fc 0%, #6366f1 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0.5rem;
        }
        
        .header p {
            color: var(--text-muted);
            font-size: 0.95rem;
        }
        
        .form-group {
            margin-bottom: 1.5rem;
        }
        
        label {
            display: block;
            font-size: 0.875rem;
            font-weight: 600;
            margin-bottom: 0.5rem;
            color: #c7d2fe;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }
        
        textarea {
            width: 100%;
            height: 160px;
            background: rgba(10, 15, 30, 0.6);
            border: 1px solid var(--border-color);
            border-radius: 16px;
            padding: 1rem;
            color: var(--text-main);
            font-family: inherit;
            font-size: 0.95rem;
            resize: none;
            outline: none;
            transition: border-color 0.2s, box-shadow 0.2s;
        }
        
        textarea:focus {
            border-color: var(--primary);
            box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.2);
        }
        
        .btn {
            display: block;
            width: 100%;
            background: linear-gradient(135deg, #6366f1 0%, #4f46e5 100%);
            color: white;
            border: none;
            border-radius: 16px;
            padding: 1rem;
            font-size: 1rem;
            font-weight: 700;
            cursor: pointer;
            transition: opacity 0.2s, transform 0.1s;
            box-shadow: 0 4px 12px rgba(99, 102, 241, 0.3);
        }
        
        .btn:hover {
            opacity: 0.95;
            transform: translateY(-1px);
        }
        
        .btn:active {
            transform: translateY(1px);
        }
        
        .result-container {
            margin-top: 2rem;
            padding-top: 2rem;
            border-top: 1px solid var(--border-color);
            display: none;
            opacity: 0;
            transform: translateY(10px);
            transition: opacity 0.4s ease, transform 0.4s ease;
        }
        
        .result-container.show {
            display: block;
            opacity: 1;
            transform: translateY(0);
        }
        
        .result-badge {
            display: inline-flex;
            align-items: center;
            padding: 0.5rem 1.5rem;
            border-radius: 9999px;
            font-size: 1.15rem;
            font-weight: 800;
            letter-spacing: 0.05em;
            margin-bottom: 1rem;
            text-transform: uppercase;
        }
        
        .result-badge.spam {
            background-color: rgba(239, 68, 68, 0.15);
            color: var(--spam-color);
            border: 1px solid rgba(239, 68, 68, 0.3);
        }
        
        .result-badge.ham {
            background-color: rgba(16, 185, 129, 0.15);
            color: var(--ham-color);
            border: 1px solid rgba(16, 185, 129, 0.3);
        }
        
        .confidence-section {
            background: rgba(10, 15, 30, 0.4);
            border-radius: 16px;
            padding: 1.25rem;
            margin-top: 1rem;
            border: 1px solid rgba(255, 255, 255, 0.04);
        }
        
        .confidence-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 0.5rem;
            font-size: 0.9rem;
        }
        
        .progress-bar-container {
            width: 100%;
            height: 8px;
            background: rgba(255, 255, 255, 0.1);
            border-radius: 999px;
            overflow: hidden;
        }
        
        .progress-bar {
            height: 100%;
            width: 0%;
            border-radius: 999px;
            transition: width 0.8s cubic-bezier(0.4, 0, 0.2, 1);
        }
        
        .progress-bar.spam {
            background: linear-gradient(90deg, #f87171, #ef4444);
        }
        
        .progress-bar.ham {
            background: linear-gradient(90deg, #34d399, #10b981);
        }
        
        .footer {
            text-align: center;
            margin-top: 1.5rem;
            font-size: 0.8rem;
            color: var(--text-muted);
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="card">
            <div class="header">
                <h1>Spam Sentinel</h1>
                <p>AI-Powered Email Spam Classification System</p>
            </div>
            
            <div class="form-group">
                <label for="email-text">Email Message Content</label>
                <textarea id="email-text" placeholder="Paste the email message body here to check for spam..."></textarea>
            </div>
            
            <button class="btn" id="check-btn" onclick="checkSpam()">Analyze Message</button>
            
            <div class="result-container" id="result-box">
                <div style="text-align: center;">
                    <div class="result-badge" id="badge">SPAM</div>
                </div>
                <div class="confidence-section">
                    <div class="confidence-header">
                        <span style="color: var(--text-muted);">Confidence Score</span>
                        <span id="score-text" style="font-weight: 700;">0.00%</span>
                    </div>
                    <div class="progress-bar-container">
                        <div class="progress-bar" id="bar"></div>
                    </div>
                </div>
            </div>
        </div>
        <div class="footer">
            Spam Sentinel v1.0 • Running on Flask & TensorFlow
        </div>
    </div>

    <script>
        async function checkSpam() {
            const textarea = document.getElementById('email-text');
            const button = document.getElementById('check-btn');
            const resultBox = document.getElementById('result-box');
            const badge = document.getElementById('badge');
            const scoreText = document.getElementById('score-text');
            const bar = document.getElementById('bar');
            
            const text = textarea.value.trim();
            if (!text) {
                alert('Please enter some email content first!');
                return;
            }
            
            button.innerText = 'Analyzing...';
            button.disabled = true;
            
            try {
                const response = await fetch('/predict', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json'
                    },
                    body: JSON.stringify({ email_text: text })
                });
                
                const data = await response.json();
                
                button.innerText = 'Analyze Message';
                button.disabled = false;
                
                if (response.ok) {
                    resultBox.style.display = 'block';
                    setTimeout(() => resultBox.classList.add('show'), 10);
                    
                    const isSpam = data.prediction === 'SPAM';
                    badge.innerText = data.prediction;
                    badge.className = 'result-badge ' + (isSpam ? 'spam' : 'ham');
                    
                    scoreText.innerText = data.confidence_score;
                    scoreText.style.color = isSpam ? 'var(--spam-color)' : 'var(--ham-color)';
                    
                    bar.className = 'progress-bar ' + (isSpam ? 'spam' : 'ham');
                    bar.style.width = data.confidence_score;
                } else {
                    alert('Error: ' + (data.error || 'Unknown error occurred'));
                }
            } catch (error) {
                button.innerText = 'Analyze Message';
                button.disabled = false;
                alert('Connection to backend failed. Make sure the server is running.');
                console.error(error);
            }
        }
    </script>
</body>
</html>''')

# --- 1. LOAD THE MODEL & TOKENIZER ONCE AT STARTUP ---
# (Using the recommended native .keras format)
try:
    model = tf.keras.models.load_model('spam_detection_model.h5')
    with open('tokenizer.pickle', 'rb') as handle:
        tokenizer = pickle.load(handle)
    print("Model and Tokenizer loaded successfully into backend memory!")
except Exception as e:
    print(f"Error loading production artifacts: {e}")
    raise e

# --- 2. PREPROCESSING PIPELINE ---
punctuations_list = string.punctuation
stop_words = set(stopwords.words('english'))

def clean_custom_text(text):
    text = text.replace('Subject', '')
    temp = str.maketrans('', '', punctuations_list)
    text = text.translate(temp)
    imp_words = [word.lower() for word in text.split() if word.lower() not in stop_words]
    return " ".join(imp_words)

# --- 3. THE API ENDPOINT ---
@app.route('/predict', methods=['POST'])
def predict():
    # Fetch data sent from the client
    data = request.get_json()
    
    if not data or 'email_text' not in data:
        return jsonify({"error": "Missing 'email_text' field in request data"}), 400
    
    raw_text = data['email_text']
    
    # Process text exactly like training steps
    cleaned_text = clean_custom_text(raw_text)
    sequence = tokenizer.texts_to_sequences([cleaned_text])
    padded_sequence = pad_sequences(sequence, maxlen=100, padding='post', truncating='post')
    
    # Run prediction
    prediction = model.predict(padded_sequence, verbose=0)[0][0]
    
    is_spam = bool(prediction >= 0.5)
    confidence = float(prediction if is_spam else (1 - prediction))
    
    # Return structured JSON response
    return jsonify({
        "status": "success",
        "prediction": "SPAM" if is_spam else "HAM",
        "confidence_score": f"{confidence * 100:.2f}%"
    })

# Run the Flask local server
if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)