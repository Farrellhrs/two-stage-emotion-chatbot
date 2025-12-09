"""
Configuration file for the A/B Testing Chatbot Application
"""

import os
from pathlib import Path

# Application settings
APP_TITLE = "🤖 Emotion-Based Chatbot A/B Testing"
APP_DESCRIPTION = """
Welcome to our research experiment! 

This application compares two types of AI responses:
- **Response A (Generic):** Standard AI response without emotion detection
- **Response B (Emotion-Based):** AI response that adapts to your emotional state

Your feedback will help us understand which approach provides better conversational experiences.
"""

# Conversation topics
TOPICS = [
    "Music",
    "Politics", 
    "Games",
    "Random"
]

# Ekman emotion categories
EKMAN_EMOTIONS = [
    "anger",
    "disgust",
    "fear",
    "joy",
    "sadness",
    "surprise"
]

# Emotion to prompt mapping
EMOTION_PROMPTS = {
    "anger": "The user seems frustrated or angry. Respond with patience, understanding, and de-escalation. Acknowledge their feelings and offer constructive solutions.",
    "disgust": "The user seems disgusted or repulsed. Respond with empathy and understanding. Offer alternative perspectives gently.",
    "fear": "The user seems anxious or fearful. Respond with reassurance, calm support, and encouragement. Help them feel safe.",
    "joy": "The user seems happy and joyful. Respond with enthusiasm, positivity, and share their excitement. Keep the upbeat energy.",
    "sadness": "The user seems sad or disappointed. Respond with empathy, warmth, and emotional support. Show that you care and understand.",
    "surprise": "The user seems surprised or curious. Respond with engagement and help explore their interest. Provide helpful information."
}

# Model paths (relative to project root)
BASE_DIR = Path(__file__).parent
MODEL_DIR = BASE_DIR.parent / "Training_bert" / "Notebook_train" / "sigmoid_bcelogitslooss" / "results_nosampling"
NEUTRAL_EMOTIONAL_MODEL_DIR = BASE_DIR.parent / "Training_bert" / "Notebook_train" / "results"
DATA_DIR = BASE_DIR / "data"

# Stage 1: Neutral/Emotional Detector
NEUTRAL_EMOTIONAL_MODEL_PATH = NEUTRAL_EMOTIONAL_MODEL_DIR / "best_model_neutral_emotional.pt"
USE_TWO_STAGE_PIPELINE = True  # Enable 2-stage emotion detection

# Stage 2: BERT Emotion Classifier (6 emotions)
BERT_MODEL_PATH = MODEL_DIR / "best_model_multilabel_sigmoid_bce.pt"
BERT_MODEL_NAME = "bert-base-uncased"
BERT_MAX_LENGTH = 128
BERT_PREDICTION_THRESHOLD = 0.3  # Threshold for multi-label prediction
BERT_MULTI_LABEL = True  # Flag to indicate multi-label model

# Qwen model configuration
QWEN_MODEL_NAME = "Qwen/Qwen3-1.7B"  # Updated to Qwen3-1.7B
QWEN_MAX_NEW_TOKENS = 400
QWEN_TEMPERATURE = 0.7
QWEN_TOP_P = 0.9

# Data storage
DATA_DIR.mkdir(exist_ok=True)
USER_DATA_FILE = DATA_DIR / "user_profiles.json"
AB_RESULTS_FILE = DATA_DIR / "ab_test_results.json"
CONVERSATION_LOGS_FILE = DATA_DIR / "conversation_logs.json"

# Device configuration
DEVICE = "cuda"  # Will auto-detect CUDA availability in the models
