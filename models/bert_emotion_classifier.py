"""
BERT Emotion Classifier (Multi-Label with Sigmoid + BCEWithLogitsLoss)
Two-stage pipeline:
  Stage 1: Neutral/Emotional detection
  Stage 2: 6-emotion classification (only if emotional)
"""

import torch
from transformers import BertTokenizer, BertForSequenceClassification
from pathlib import Path
import config
from models.neutral_emotional_detector import NeutralEmotionalDetector

class BERTEmotionClassifier:
    def __init__(self, use_two_stage=True):
        """
        Initialize multi-label BERT emotion classifier with 2-stage pipeline
        
        Args:
            use_two_stage (bool): If True, use neutral/emotional detector first
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        # Stage 1: Neutral/Emotional Detector
        self.use_two_stage = use_two_stage
        self.neutral_detector = None
        
        if self.use_two_stage:
            print("🔧 Loading Stage 1: Neutral/Emotional Detector...")
            try:
                self.neutral_detector = NeutralEmotionalDetector()
                print("✅ Stage 1 loaded successfully!")
            except Exception as e:
                print(f"⚠️ Warning: Could not load Stage 1 detector: {e}")
                print("   Falling back to single-stage emotion detection")
                self.use_two_stage = False
        
        # Multi-label configuration
        self.is_multilabel = config.BERT_MULTI_LABEL
        self.threshold = config.BERT_PREDICTION_THRESHOLD
        
        print(f"Model type: {'Multi-Label (Sigmoid + BCE)' if self.is_multilabel else 'Multi-Class (Softmax)'}")
        if self.is_multilabel:
            print(f"Prediction threshold: {self.threshold}")
        
        # Load tokenizer
        self.tokenizer = BertTokenizer.from_pretrained(config.BERT_MODEL_NAME)
        
        # Initialize model for multi-label classification
        self.model = BertForSequenceClassification.from_pretrained(
            config.BERT_MODEL_NAME,
            num_labels=len(config.EKMAN_EMOTIONS),
            problem_type="multi_label_classification" if self.is_multilabel else "single_label_classification"
        )
        
        # Load fine-tuned weights
        if config.BERT_MODEL_PATH.exists():
            print(f"Loading fine-tuned model from: {config.BERT_MODEL_PATH}")
            state_dict = torch.load(config.BERT_MODEL_PATH, map_location=self.device)
            self.model.load_state_dict(state_dict)
            print("✅ Multi-label BERT model loaded successfully!")
            print("   Can predict multiple emotions per text (e.g., 'sad and angry')")
        else:
            print(f"⚠️ Warning: Fine-tuned model not found at {config.BERT_MODEL_PATH}")
            print("Using base BERT model (not fine-tuned)")
        
        self.model.to(self.device)
        self.model.eval()
        
        # Emotion labels
        self.id2emotion = {i: emotion for i, emotion in enumerate(config.EKMAN_EMOTIONS)}
        
    def predict_emotion(self, text):
        """
        Predict emotion(s) from text
        For multi-label model: returns primary emotion (highest probability)
        
        Args:
            text (str): Input text message
            
        Returns:
            str: Primary emotion label (anger, disgust, fear, joy, sadness, surprise)
        """
        if self.is_multilabel:
            # Multi-label prediction with sigmoid
            result = self.predict_emotion_with_confidence(text)
            return result['primary_emotion']
        else:
            # Single-label prediction with argmax
            inputs = self.tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=config.BERT_MAX_LENGTH,
                padding="max_length"
            )
            
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits
                predicted_class = torch.argmax(logits, dim=1).item()
            
            emotion = self.id2emotion[predicted_class]
            return emotion
    
    def predict_emotion_with_confidence(self, text):
        """
        Predict emotion(s) with confidence scores using 2-stage pipeline
        
        Stage 1: Check if text is neutral or emotional
        Stage 2: If emotional, predict specific emotions
        
        Args:
            text (str): Input text message
            
        Returns:
            dict: Dictionary with emotion predictions and scores
                 Includes 'stage1_label' for neutral/emotional classification
        """
        result = {}
        
        # Stage 1: Neutral/Emotional Detection
        if self.use_two_stage and self.neutral_detector is not None:
            stage1_result = self.neutral_detector.detect(text)
            result['stage1_label'] = stage1_result['label']
            result['stage1_confidence'] = stage1_result['confidence']
            result['stage1_probabilities'] = stage1_result['probabilities']
            
            # If neutral, return early without emotion detection
            if stage1_result['label'] == 'neutral':
                print(f"🔍 Stage 1: NEUTRAL detected (confidence: {stage1_result['confidence']:.3f})")
                print("   → Skipping emotion classification")
                
                return {
                    'stage1_label': 'neutral',
                    'stage1_confidence': stage1_result['confidence'],
                    'stage1_probabilities': stage1_result['probabilities'],
                    'primary_emotion': 'neutral',
                    'primary_confidence': stage1_result['confidence'],
                    'predicted_emotions': ['neutral'],
                    'all_scores': {emotion: 0.0 for emotion in config.EKMAN_EMOTIONS},
                    'is_multilabel': self.is_multilabel,
                    'threshold': self.threshold if self.is_multilabel else None,
                    'skip_emotion_detection': True
                }
            
            print(f"🔍 Stage 1: EMOTIONAL detected (confidence: {stage1_result['confidence']:.3f})")
            print("   → Proceeding to Stage 2: Emotion Classification")
        else:
            result['stage1_label'] = 'unknown'  # Single-stage mode
        
        # Stage 2: Emotion Classification (6 emotions)
        # Tokenize
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=config.BERT_MAX_LENGTH,
            padding="max_length"
        )
        
        # Move to device
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Predict
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            
            if self.is_multilabel:
                # Multi-label: use sigmoid activation
                probabilities = torch.sigmoid(logits).squeeze().cpu().numpy()
                
                # Create emotion: probability mapping
                emotion_scores = {
                    self.id2emotion[i]: float(probabilities[i]) 
                    for i in range(len(config.EKMAN_EMOTIONS))
                }
                
                # Get predicted emotions (above threshold)
                predicted_emotions = [
                    self.id2emotion[i] 
                    for i in range(len(config.EKMAN_EMOTIONS))
                    if probabilities[i] > self.threshold
                ]
                
                # Get primary emotion (highest probability)
                primary_emotion_idx = probabilities.argmax()
                primary_emotion = self.id2emotion[primary_emotion_idx]
                primary_confidence = float(probabilities[primary_emotion_idx])
                
                # Merge with stage 1 results
                result.update({
                    'primary_emotion': primary_emotion,
                    'primary_confidence': primary_confidence,
                    'predicted_emotions': predicted_emotions if predicted_emotions else [primary_emotion],
                    'all_scores': emotion_scores,
                    'is_multilabel': True,
                    'threshold': self.threshold,
                    'skip_emotion_detection': False
                })
                
                return result
            else:
                # Single-label: use softmax activation
                probabilities = torch.softmax(logits, dim=1).squeeze().cpu().numpy()
                
                emotion_scores = {
                    self.id2emotion[i]: float(probabilities[i]) 
                    for i in range(len(config.EKMAN_EMOTIONS))
                }
                
                top_emotion = max(emotion_scores.items(), key=lambda x: x[1])
                
                # Merge with stage 1 results
                result.update({
                    'emotion': top_emotion[0],
                    'primary_emotion': top_emotion[0],
                    'confidence': top_emotion[1],
                    'primary_confidence': top_emotion[1],
                    'predicted_emotions': [top_emotion[0]],
                    'all_scores': emotion_scores,
                    'is_multilabel': False,
                    'skip_emotion_detection': False
                })
                
                return result


if __name__ == "__main__":
    # Test the classifier
    classifier = BERTEmotionClassifier()
    
    test_sentences = [
        "I'm so happy today! Everything is going great!",
        "I'm really angry about what happened.",
        "That's absolutely disgusting.",
        "I'm scared about the future.",
        "I feel so sad and lonely.",
        "Wow, I didn't expect that at all!",
        "I'm both sad and angry about how things turned out.",  # Multi-label example
        "This is joyful but also a bit scary at the same time."  # Multi-label example
    ]
    
    print("\n" + "="*70)
    print("Testing Multi-Label BERT Emotion Classifier")
    print("="*70)
    
    for sentence in test_sentences:
        result = classifier.predict_emotion_with_confidence(sentence)
        print(f"\nText: {sentence}")
        
        if result.get('is_multilabel'):
            print(f"Primary Emotion: {result['primary_emotion']} (confidence: {result['primary_confidence']:.3f})")
            print(f"All Predicted Emotions: {', '.join(result['predicted_emotions'])}")
            print(f"All Probabilities:")
            for emotion, score in sorted(result['all_scores'].items(), key=lambda x: x[1], reverse=True):
                indicator = "✓" if emotion in result['predicted_emotions'] else " "
                print(f"  {indicator} {emotion.capitalize():<12}: {score:.3f}")
        else:
            print(f"Emotion: {result['emotion']} (confidence: {result['confidence']:.3f})")
