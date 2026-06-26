import string
import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from nltk.corpus import stopwords

# --- 1. LOAD THE PRODUCTION ARTIFACTS ---
loaded_model = tf.keras.models.load_model('spam_detection_model.h5')

with open('tokenizer.pickle', 'rb') as handle:
    loaded_tokenizer = pickle.load(handle)

# --- 2. DEFINE THE PREPROCESSING PIPELINE ---
punctuations_list = string.punctuation
stop_words = set(stopwords.words('english'))

def clean_custom_text(text):
    # Remove 'Subject' prefix if present
    text = text.replace('Subject', '')
    
    # Remove punctuation
    temp = str.maketrans('', '', punctuations_list)
    text = text.translate(temp)
    
    # Remove stopwords and lowercase words
    imp_words = [word.lower() for word in text.split() if word.lower() not in stop_words]
    return " ".join(imp_words)

# --- 3. THE REAL-WORLD PREDICTION FUNCTION ---
def predict_email(raw_email_text):
    # Match the processing steps used during training
    cleaned_text = clean_custom_text(raw_email_text)
    
    sequence = loaded_tokenizer.texts_to_sequences([cleaned_text])
    padded_sequence = pad_sequences(sequence, maxlen=100, padding='post', truncating='post')
    
    # Run the model inference
    prediction = loaded_model.predict(padded_sequence, verbose=0)[0][0]
    
    # Format user-friendly response
    is_spam = prediction >= 0.5
    confidence = prediction if is_spam else (1 - prediction)
    
    return {
        "classification": "SPAM" if is_spam else "HAM (Legitimate)",
        "confidence_score": f"{confidence * 100:.2f}%"
    }

# --- 4. TEST IT WITH NEW LIVE STRINGS ---
incoming_email_1 = "Subject: Urgent! You have won a $1,000 Walmart gift card. Click here to claim your cash prize immediately!"
incoming_email_2 = "Subject: Project update meeting. Hey team, let's connect tomorrow morning at 10 AM to review the latest API architecture design."

print("Testing Email 1:")
print(predict_email(incoming_email_1))

print("\nTesting Email 2:")
print(predict_email(incoming_email_2))