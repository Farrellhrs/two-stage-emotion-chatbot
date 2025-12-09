"""
Data Storage Utilities
Handles saving user profiles, A/B test results, and conversation logs
"""

import json
from datetime import datetime
from pathlib import Path
import config

class DataStorage:
    def __init__(self):
        """Initialize data storage"""
        # Ensure data directory exists
        config.DATA_DIR.mkdir(exist_ok=True)
        
    def save_user_info(self, user_info):
        """
        Save user profile information
        
        Args:
            user_info (dict): User information from survey
        """
        # Load existing data
        existing_data = self._load_json(config.USER_DATA_FILE)
        
        # Add timestamp and unique ID
        user_info['user_id'] = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        user_info['registration_time'] = datetime.now().isoformat()
        
        # Append new user
        existing_data.append(user_info)
        
        # Save back
        self._save_json(config.USER_DATA_FILE, existing_data)
        
        print(f"✅ User profile saved: {user_info['full_name']}")
    
    def save_interaction(self, user_info, conversation_id, topic, message, preference):
        """
        Save individual chat interaction with A/B preference
        
        Args:
            user_info (dict): User information
            conversation_id (str): Unique conversation ID
            topic (str): Conversation topic
            message (dict): Message object with both responses
            preference (str): User preference 'A' or 'B'
        """
        # Load existing A/B results
        ab_results = self._load_json(config.AB_RESULTS_FILE)
        
        # Create interaction record
        interaction = {
            'interaction_id': f"{conversation_id}_{len(ab_results)}",
            'user_name': user_info.get('full_name', 'Unknown'),
            'conversation_id': conversation_id,
            'topic': topic,
            'user_message': message.get('user_message', ''),  # Get user_message from assistant message object
            'detected_emotion': message.get('detected_emotion'),
            # Include 2-stage pipeline info
            'stage1_label': message.get('stage1_label', 'unknown'),
            'stage1_confidence': message.get('stage1_confidence', 0.0),
            'stage1_probabilities': message.get('stage1_probabilities', {}),
            'all_emotions': message.get('all_emotions', []),
            'emotion_scores': message.get('emotion_scores', {}),
            'used_emotion_for_b': message.get('used_emotion_for_b', False),
            'response_a_generic': message.get('response_a'),
            'response_b_emotion': message.get('response_b'),
            'user_preference': preference,
            'timestamp': datetime.now().isoformat()
        }
        
        # Append interaction
        ab_results.append(interaction)
        
        # Save back
        self._save_json(config.AB_RESULTS_FILE, ab_results)
        
    def save_conversation_log(self, user_info, conversation_id, topic, chat_history):
        """
        Save complete conversation log
        
        Args:
            user_info (dict): User information
            conversation_id (str): Unique conversation ID
            topic (str): Conversation topic
            chat_history (list): Complete chat history
        """
        # Load existing logs
        logs = self._load_json(config.CONVERSATION_LOGS_FILE)
        
        # Create conversation record
        conversation = {
            'conversation_id': conversation_id,
            'user_name': user_info.get('full_name', 'Unknown'),
            'user_batch': user_info.get('batch', 'Unknown'),
            'topic': topic,
            'start_time': chat_history[0]['timestamp'] if chat_history else None,
            'end_time': datetime.now().isoformat(),
            'message_count': len([m for m in chat_history if m['role'] == 'user']),
            'messages': chat_history
        }
        
        # Append conversation
        logs.append(conversation)
        
        # Save back
        self._save_json(config.CONVERSATION_LOGS_FILE, logs)
        
    def get_statistics(self):
        """
        Get overall statistics from A/B testing
        
        Returns:
            dict: Statistics summary
        """
        ab_results = self._load_json(config.AB_RESULTS_FILE)
        
        total_interactions = len(ab_results)
        preference_a = sum(1 for r in ab_results if r.get('user_preference') == 'A')
        preference_b = sum(1 for r in ab_results if r.get('user_preference') == 'B')
        
        # Emotion-based breakdown
        emotion_stats = {}
        for result in ab_results:
            emotion = result.get('detected_emotion', 'unknown')
            if emotion not in emotion_stats:
                emotion_stats[emotion] = {'total': 0, 'prefer_a': 0, 'prefer_b': 0}
            
            emotion_stats[emotion]['total'] += 1
            if result.get('user_preference') == 'A':
                emotion_stats[emotion]['prefer_a'] += 1
            elif result.get('user_preference') == 'B':
                emotion_stats[emotion]['prefer_b'] += 1
        
        return {
            'total_interactions': total_interactions,
            'preference_a_count': preference_a,
            'preference_b_count': preference_b,
            'preference_a_percentage': (preference_a / total_interactions * 100) if total_interactions > 0 else 0,
            'preference_b_percentage': (preference_b / total_interactions * 100) if total_interactions > 0 else 0,
            'emotion_breakdown': emotion_stats
        }
    
    def _load_json(self, filepath):
        """Load JSON file or return empty list if not exists"""
        if filepath.exists():
            with open(filepath, 'r', encoding='utf-8') as f:
                return json.load(f)
        return []
    
    def _save_json(self, filepath, data):
        """Save data to JSON file"""
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    # Test data storage
    storage = DataStorage()
    
    # Test user info
    test_user = {
        'full_name': 'Test User',
        'batch': '2021',
        'gender': 'Male',
        'year_of_birth': 2000
    }
    
    storage.save_user_info(test_user)
    print("✅ Data storage test completed!")
