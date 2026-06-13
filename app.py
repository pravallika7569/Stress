from flask import Flask, render_template, request, jsonify
import numpy as np
import joblib
import random
import os

# Initialize Flask app
app = Flask(__name__)

# Check if model and scaler exist, if not train
if not os.path.exists('stress_model.pkl') or not os.path.exists('scaler.pkl'):
    import model  # This will run your model.py to train and save the model

# Load trained XGBoost model and scaler
model = joblib.load('stress_model.pkl')
scaler = joblib.load('scaler.pkl')

# Predefined chatbot responses and stress techniques
chatbot_responses = {
    "low": [
        "You're managing stress well! Want tips to maintain it?",
        "Low stress detected — remember to take mindful breaks!",
        "Excellent stress levels! Consider sharing your techniques with others."
    ],
    "medium": [
        "You seem a bit stressed. Want to try a quick breathing exercise?",
        "Medium stress is manageable — maybe a short walk or meditation could help.",
        "Let's reduce stress together. How about a 5-minute mindfulness session?"
    ],
    "high": [
        "High stress detected! Let's try a breathing exercise to calm down.",
        "High stress can be tough. Do you want a guided relaxation technique?",
        "It's important to address high stress. I can suggest immediate stress-relief methods."
    ]
}

techniques = {
    "breathing": [
        "Box Breathing: Inhale 4s, hold 4s, exhale 4s, hold 4s. Repeat 5 times.",
        "4-7-8 Breathing: Inhale 4s, hold 7s, exhale 8s. Repeat 4 times.",
        "Diaphragmatic Breathing: Hand on stomach moves, chest stays still."
    ],
    "meditation": [
        "Mindfulness Meditation: Focus on breath for 5 minutes.",
        "Body Scan: Notice sensations from toes to head.",
        "Loving-Kindness Meditation: Send wishes for happiness and peace."
    ],
    "physical": [
        "Progressive Muscle Relaxation: Tense and release each muscle group.",
        "Take a 10-minute mindful walk outside.",
        "Do 5 minutes of gentle stretching."
    ]
}

# Home route
@app.route('/')
def home():
    return render_template('index.html')

# Stress prediction route
@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        features = [
            float(data['heart_rate']),
            float(data['sleep_quality']),
            float(data['mood']),
            float(data['anxiety']),
            float(data['activity']),
            float(data['social_support']),
            float(data['workload'])
        ]
        features_scaled = scaler.transform(np.array([features]))
        pred = model.predict(features_scaled)[0]
        prob = model.predict_proba(features_scaled)[0]
        confidence = float(np.max(prob))
        levels = ["low", "medium", "high"]
        stress_level = levels[pred]
        return jsonify({
            "stress_level": stress_level,
            "confidence": confidence,
            "message": f"Detected {stress_level} stress level with {confidence*100:.2f}% confidence"
        })
    except Exception as e:
        return jsonify({"error": str(e)})

# Chatbot route
@app.route('/chat', methods=['POST'])
def chat():
    try:
        data = request.get_json()
        user_message = data['message'].lower()
        stress_level = data.get('stress_level', 'medium')
        response = ""

        # Keyword categories
        stress_keywords = ['stress', 'anxious', 'anxiety', 'worried', 'nervous']
        breathing_keywords = ['breath', 'breathe', 'breathing']
        meditation_keywords = ['meditate', 'meditation', 'mindfulness']
        physical_keywords = ['exercise', 'physical', 'walk', 'stretch']
        greetings = ['hi', 'hello', 'hey', 'hola']
        gratitude = ['thank', 'thanks', 'appreciate']
        goodbye = ['bye', 'goodbye', 'see you']

        # Determine response
        if any(word in user_message for word in greetings):
            response = "Hello! I'm your stress relief assistant. How are you feeling today?"
        elif any(word in user_message for word in stress_keywords):
            all_techniques = sum(techniques.values(), [])
            response = random.choice(all_techniques)
        elif any(word in user_message for word in breathing_keywords):
            response = random.choice(techniques['breathing'])
        elif any(word in user_message for word in meditation_keywords):
            response = random.choice(techniques['meditation'])
        elif any(word in user_message for word in physical_keywords):
            response = random.choice(techniques['physical'])
        elif any(word in user_message for word in gratitude):
            response = "You're welcome! Remember, I'm here whenever you need support."
        elif any(word in user_message for word in goodbye):
            response = "Goodbye! Take care and practice stress management regularly."
        else:
            # Fallback general response
            response = "I'm here to help! You can ask me about stress, breathing exercises, meditation, or physical exercises."

        return jsonify({"response": response})
    except Exception as e:
        return jsonify({"error": str(e)})

# Run the Flask app
if __name__ == '__main__':
    app.run(debug=True, port=5000)
