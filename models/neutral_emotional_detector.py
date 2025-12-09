"""
Stage 1: Neutral vs Emotional Detector
Binary classifier to determine if text is neutral or emotional
"""

import torch
from transformers import BertTokenizer, BertForSequenceClassification
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))
import config

class NeutralEmotionalDetector:
    def __init__(self, model_path=None):
        """
        Initialize binary neutral/emotional detector
        
        Args:
            model_path: Path to the trained binary classifier model
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"🔍 Initializing Neutral/Emotional Detector")
        print(f"   Device: {self.device}")
        
        # Model path
        if model_path is None:
            # Default path to neutral-emotional model
            model_path = Path(config.BASE_DIR).parent / "Training_bert" / "Notebook_train" / "results" / "best_model_neutral_emotional.pt"
        
        self.model_path = Path(model_path)
        
        # Load tokenizer (same as emotion classifier)
        self.tokenizer = BertTokenizer.from_pretrained(config.BERT_MODEL_NAME)
        
        # Initialize BERT model for binary classification
        self.model = BertForSequenceClassification.from_pretrained(
            config.BERT_MODEL_NAME,
            num_labels=2,  # Binary: neutral (1) vs emotional (0)
            problem_type="single_label_classification"
        )
        
        # Load fine-tuned weights
        if self.model_path.exists():
            print(f"   Loading model from: {self.model_path}")
            state_dict = torch.load(self.model_path, map_location=self.device)
            self.model.load_state_dict(state_dict)
            print("   ✅ Neutral/Emotional detector loaded successfully!")
        else:
            print(f"   ⚠️ Warning: Model not found at {self.model_path}")
            print("   Using base BERT (not recommended for production)")
        
        self.model.to(self.device)
        self.model.eval()
        
        # Label mapping (based on your training: neutral=True, emotional=False)
        # In binary classification: typically 0=first class, 1=second class
        # Adjust based on your training label order
        self.id2label = {
            0: "neutral",     # Index 0 = neutral
            1: "emotional"    # Index 1 = emotional
        }
        
    def detect(self, text):
        """
        Detect if text is neutral or emotional
        
        Args:
            text (str): Input text to classify
            
        Returns:
            dict: {
                'label': 'neutral' or 'emotional',
                'confidence': float (0-1),
                'probabilities': {'neutral': float, 'emotional': float}
            }
        """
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
            
            # Apply softmax for probabilities
            probabilities = torch.softmax(logits, dim=1).squeeze().cpu().numpy()
            
            # Get predicted class
            predicted_class = probabilities.argmax()
            predicted_label = self.id2label[predicted_class]
            confidence = float(probabilities[predicted_class])
        
        result = {
            'label': predicted_label,
            'confidence': confidence,
            'probabilities': {
                'neutral': float(probabilities[0]),      # Index 0 = neutral
                'emotional': float(probabilities[1])     # Index 1 = emotional
            }
        }
        
        return result
    
    def is_emotional(self, text):
        """
        Quick check if text is emotional
        
        Args:
            text (str): Input text
            
        Returns:
            bool: True if emotional, False if neutral
        """
        result = self.detect(text)
        return result['label'] == 'emotional'
    
    def is_neutral(self, text):
        """
        Quick check if text is neutral
        
        Args:
            text (str): Input text
            
        Returns:
            bool: True if neutral, False if emotional
        """
        result = self.detect(text)
        return result['label'] == 'neutral'


if __name__ == "__main__":
    # Test the detector
    print("\n" + "="*70)
    print("Testing Neutral/Emotional Detector")
    print("="*70)
    
    detector = NeutralEmotionalDetector()
    
    test_cases = [
        # Neutral examples
        "What time is it?",
        "The sky is blue.",
        "I need to buy some groceries.",
        "The meeting is at 3 PM.",
        
        # Emotional examples
        "I'm so angry about this!",
        "This makes me really happy!",
        "I'm scared and worried.",
        "That's disgusting!",
    ]
    
    print("\n" + "-"*70)
    for text in test_cases:
        result = detector.detect(text)
        print(f"\nText: {text}")
        print(f"Label: {result['label'].upper()} (confidence: {result['confidence']:.3f})")
        print(f"Probabilities: Neutral={result['probabilities']['neutral']:.3f}, "
              f"Emotional={result['probabilities']['emotional']:.3f}")
    print("\n" + "="*70)
