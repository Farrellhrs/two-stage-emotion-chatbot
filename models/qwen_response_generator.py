"""
Qwen Response Generator
Generates responses using Qwen 2.5 1.5B model with optional emotion conditioning
"""

import torch
import re
from transformers import AutoModelForCausalLM, AutoTokenizer
import config

class QwenResponseGenerator:
    def __init__(self):
        """Initialize Qwen response generator"""
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        print(f"Loading Qwen model: {config.QWEN_MODEL_NAME}")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            config.QWEN_MODEL_NAME,
            trust_remote_code=True
        )
        
        # Load model
        self.model = AutoModelForCausalLM.from_pretrained(
            config.QWEN_MODEL_NAME,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
            trust_remote_code=True
        )
        
        if not torch.cuda.is_available():
            self.model.to(self.device)
        
        self.model.eval()
        print("✅ Qwen model loaded successfully!")
        
    def generate_response(self, user_message, topic=None, emotion=None, all_emotions=None):
        """
        Generate response using Qwen
        
        Args:
            user_message (str): User's input message
            topic (str, optional): Conversation topic
            emotion (str, optional): Primary detected emotion (if None, generates generic response)
            all_emotions (list, optional): List of all detected emotions for multi-emotion context
            
        Returns:
            str: Generated response
        """
        # Build system prompt
        system_prompt = self._build_system_prompt(topic, emotion, all_emotions)
        
        # Create conversation
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message}
        ]
        
        # Format with chat template
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        # Tokenize
        model_inputs = self.tokenizer([text], return_tensors="pt").to(self.device)
        
        # Generate
        with torch.no_grad():
            generated_ids = self.model.generate(
                **model_inputs,
                max_new_tokens=config.QWEN_MAX_NEW_TOKENS,
                temperature=config.QWEN_TEMPERATURE,
                top_p=config.QWEN_TOP_P,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        # Decode response - move tensors to same device before comparison
        input_length = model_inputs.input_ids.shape[1]
        generated_ids = [
            output_ids[input_length:] 
            for output_ids in generated_ids
        ]
        
        response = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        
        # Parse and separate thinking from response
        response_text, thinking_text = self._parse_thinking(response.strip())
        
        return response_text, thinking_text
    
    def _parse_thinking(self, response):
        """
        Parse response to separate <think> content from actual response
        
        Args:
            response (str): Raw model response
            
        Returns:
            tuple: (clean_response, thinking_content)
        """
        thinking_content = None
        clean_response = response
        
        # Pattern to match <think>...</think> tags
        think_pattern = r'<think>(.*?)</think>'
        
        # Find thinking content
        think_match = re.search(think_pattern, response, re.DOTALL)
        if think_match:
            thinking_content = think_match.group(1).strip()
            # Remove thinking tags from response
            clean_response = re.sub(think_pattern, '', response, flags=re.DOTALL).strip()
        
        # Also handle unclosed <think> tags (model sometimes doesn't close them)
        if '<think>' in clean_response and '</think>' not in clean_response:
            parts = clean_response.split('<think>', 1)
            clean_response = parts[0].strip()
            if len(parts) > 1:
                thinking_content = parts[1].strip()
        
        return clean_response, thinking_content
    
    def _build_system_prompt(self, topic, emotion, all_emotions=None):
        """
        Build system prompt based on topic and emotion(s)
        
        Args:
            topic (str, optional): Conversation topic
            emotion (str, optional): Primary detected emotion
            all_emotions (list, optional): List of all detected emotions
            
        Returns:
            str: System prompt
        """
        base_prompt = "You are a helpful and friendly conversational AI assistant."
        
        # Add topic context
        if topic and topic != "Random":
            base_prompt += f" The user wants to discuss {topic.lower()}."
        
        # Add emotion-based instruction
        if emotion and emotion in config.EMOTION_PROMPTS:
            # Check if multiple emotions detected
            if all_emotions and len(all_emotions) > 1:
                # Multi-emotion case
                emotion_list = ", ".join(all_emotions[:-1]) + f" and {all_emotions[-1]}"
                base_prompt += f" A BERT emotion detection model detected that the user is experiencing {emotion_list}."
                
                # Add instructions for all detected emotions
                base_prompt += " Consider these emotional states:"
                for emo in all_emotions:
                    if emo in config.EMOTION_PROMPTS:
                        base_prompt += f" {config.EMOTION_PROMPTS[emo]}"
            else:
                # Single emotion case
                base_prompt += f" A BERT emotion detection model detected that the user is experiencing {emotion}."
                emotion_instruction = config.EMOTION_PROMPTS[emotion]
                base_prompt += f" {emotion_instruction}"
        else:
            # Generic instruction for non-emotional response
            base_prompt += " Provide a clear, helpful, and natural response."
        
        base_prompt += " Keep your response concise (2-3 sentences) and conversational."
        
        return base_prompt


if __name__ == "__main__":
    # Test the generator
    generator = QwenResponseGenerator()
    
    test_cases = [
        {
            "message": "I'm so happy about my exam results!",
            "topic": "Random",
            "emotion": "joy"
        },
        {
            "message": "I'm really worried about the upcoming test.",
            "topic": "Random",
            "emotion": "fear"
        },
        {
            "message": "What's your favorite music genre?",
            "topic": "Music",
            "emotion": None
        }
    ]
    
    print("\n" + "="*60)
    print("Testing Qwen Response Generator")
    print("="*60)
    
    for test in test_cases:
        print(f"\n{'='*60}")
        print(f"User: {test['message']}")
        print(f"Topic: {test['topic']}")
        print(f"Emotion: {test['emotion']}")
        print(f"{'='*60}")
        
        # Generate response without emotion
        generic_response = generator.generate_response(
            test['message'], 
            test['topic'], 
            emotion=None
        )
        print(f"\n[Generic Response]:\n{generic_response}")
        
        # Generate response with emotion (if provided)
        if test['emotion']:
            emotion_response = generator.generate_response(
                test['message'], 
                test['topic'], 
                test['emotion'],
                all_emotions=[test['emotion']]  # Single emotion as list
            )
            print(f"\n[Emotion-Based Response ({test['emotion']})]:\n{emotion_response}")
