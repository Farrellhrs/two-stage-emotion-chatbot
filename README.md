# 🤖 Emotion-Based Chatbot A/B Testing Application

A Streamlit-based web application for conducting A/B testing experiments comparing emotion-based AI responses (BERT + Qwen) with generic AI responses (Qwen only).

## 📋 Overview

This application is designed for research purposes to evaluate user preferences between:
- **Response A (Generic):** Standard Qwen 2.5 1.5B model responses
- **Response B (Emotion-Based):** Responses conditioned on emotions detected by a fine-tuned BERT classifier

## 🎯 Features

### 1. Survey Form
- Collects participant demographic information
- Required fields: Name, Batch/Year, Gender, Year of Birth
- Optional fields: Department, Email

### 2. Chatbot Interface
- **Topic Selection:** Music, Politics, Games, Random
- **Dual Response Display:** Side-by-side comparison of both AI responses
- **Emotion Detection:** BERT classifier identifies user emotions (6 Ekman categories)
- **Preference Voting:** Users select their preferred response
- **Session Management:** Track messages, votes, and statistics

### 3. Data Collection
- User profiles saved to JSON
- A/B test results with preferences
- Complete conversation logs
- Real-time statistics

## 🏗️ Project Structure

```
UI Chatbot/
├── app.py                          # Main Streamlit application
├── config.py                       # Configuration settings
├── requirements.txt                # Python dependencies
├── README.md                       # This file
│
├── models/
│   ├── __init__.py
│   ├── bert_emotion_classifier.py  # BERT emotion detection
│   └── qwen_response_generator.py  # Qwen response generation
│
├── utils/
│   ├── __init__.py
│   └── data_storage.py             # Data persistence utilities
│
└── data/                           # Generated data folder
    ├── user_profiles.json          # Participant information
    ├── ab_test_results.json        # A/B testing results
    └── conversation_logs.json      # Complete chat logs
```

## 🚀 Installation

### Prerequisites
- Python 3.8 or higher
- CUDA-capable GPU (optional but recommended)
- Fine-tuned BERT model checkpoint

### Step 1: Install Dependencies

```bash
cd "d:\farrell2\TA Farrerll\UI Chatbot"
pip install -r requirements.txt
```

### Step 2: Verify Model Files

Ensure the BERT model checkpoint exists:
```
d:\farrell2\TA Farrerll\Training_bert\Notebook_train\results\best_model_multiclass.pt
```

### Step 3: Run the Application

```bash
streamlit run app.py
```

The application will open in your default web browser at `http://localhost:8501`

## 🎮 Usage

### For Participants

1. **Fill Survey Form**
   - Enter your basic information
   - Click "Start Chatbot Experiment"

2. **Select Topic**
   - Choose a conversation topic from the sidebar
   - Click "Start Conversation"

3. **Chat and Vote**
   - Type your messages in the chat input
   - Compare Response A (Generic) vs Response B (Emotion-Based)
   - Vote for your preferred response
   - Continue chatting as long as you like

4. **End Session**
   - Click "End Experiment" when finished
   - View your session summary

### For Researchers

#### Access Data Files

All data is saved in `data/` folder:

1. **User Profiles** (`user_profiles.json`)
```json
[
  {
    "full_name": "John Doe",
    "batch": "2021",
    "gender": "Male",
    "year_of_birth": 2000,
    "user_id": "20250106_143022_123456",
    "registration_time": "2025-01-06T14:30:22.123456"
  }
]
```

2. **A/B Test Results** (`ab_test_results.json`)
```json
[
  {
    "interaction_id": "20250106_143022_0",
    "user_name": "John Doe",
    "conversation_id": "20250106_143022",
    "topic": "Music",
    "user_message": "What's your favorite song?",
    "detected_emotion": "joy",
    "response_a_generic": "I don't have personal preferences...",
    "response_b_emotion": "I'm so glad you asked with such enthusiasm!...",
    "user_preference": "B",
    "timestamp": "2025-01-06T14:32:15.789012"
  }
]
```

3. **Conversation Logs** (`conversation_logs.json`)
   - Complete chat histories for qualitative analysis

#### Analyze Results

```python
from utils.data_storage import DataStorage

storage = DataStorage()
stats = storage.get_statistics()

print(f"Total Interactions: {stats['total_interactions']}")
print(f"Preference A: {stats['preference_a_percentage']:.1f}%")
print(f"Preference B: {stats['preference_b_percentage']:.1f}%")
print(f"Emotion Breakdown: {stats['emotion_breakdown']}")
```

## 🧪 Model Details

### BERT Emotion Classifier
- **Model:** BERT-base-uncased fine-tuned on emotion dataset
- **Classes:** 6 Ekman emotions (anger, disgust, fear, joy, sadness, surprise)
- **Input:** User text message
- **Output:** Predicted emotion label

### Qwen Response Generator
- **Model:** Qwen 2.5 1.5B Instruct
- **Two Modes:**
  - Generic: No emotion conditioning
  - Emotion-Based: System prompt augmented with detected emotion
- **Parameters:** Temperature=0.7, Top-p=0.9, Max tokens=200

## ⚙️ Configuration

Edit `config.py` to customize:

```python
# Topics
TOPICS = ["Music", "Politics", "Games", "Random"]

# Emotion prompts
EMOTION_PROMPTS = {
    "joy": "The user is happy. Respond with enthusiasm...",
    # ... customize for each emotion
}

# Model settings
QWEN_MAX_NEW_TOKENS = 200
QWEN_TEMPERATURE = 0.7
```

## 📊 A/B Testing Methodology

### Experimental Design
- **Between-Subjects:** Each response pair is randomized
- **Metrics Collected:**
  - User preference (A vs B)
  - Detected emotions
  - Response times
  - Topic contexts

### Data Analysis Suggestions
1. **Overall Preference Rate:** Which response type is preferred?
2. **Emotion-Specific Analysis:** Does preference vary by emotion?
3. **Topic-Specific Analysis:** Does topic affect preference?
4. **Qualitative Analysis:** Review conversation logs for insights

## 🔧 Troubleshooting

### Models Not Loading
```bash
# Check if BERT checkpoint exists
ls "../Training_bert/Notebook_train/results/best_model_multiclass.pt"

# Check GPU availability
python -c "import torch; print(torch.cuda.is_available())"
```

### Out of Memory
- Reduce `QWEN_MAX_NEW_TOKENS` in `config.py`
- Use CPU instead of GPU (slower but works)
- Close other applications

### Slow Response Generation
- First generation is always slower (model loading)
- Subsequent generations should be faster
- Consider using smaller Qwen model variant

## 📝 Citation

If you use this application in your research, please cite:

```bibtex
@misc{emotion_ab_testing_2025,
  title={Emotion-Based Chatbot A/B Testing Application},
  author={Your Name},
  year={2025},
  howpublished={\url{https://github.com/yourusername/emotion-chatbot}}
}
```

## 📄 License

This project is for research purposes. Please ensure compliance with:
- Hugging Face model licenses (BERT, Qwen)
- Your institution's IRB/ethics requirements
- Data privacy regulations (GDPR, etc.)

## 🤝 Contributing

For questions or contributions, please contact the research team.

## 🙏 Acknowledgments

- BERT model: Google Research
- Qwen model: Alibaba Cloud
- Streamlit: Streamlit Inc.
- Research participants for their valuable feedback

---

**Developed for A/B Testing Research on Emotion-Based Conversational AI**
