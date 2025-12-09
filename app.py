"""
Main Streamlit Application for A/B Testing Chatbot
Emotion-Based Response (BERT + Qwen) vs Generic Response (Qwen only)
"""

import streamlit as st
import json
import os
from datetime import datetime
from pathlib import Path

# Import custom modules
from models.bert_emotion_classifier import BERTEmotionClassifier
from models.qwen_response_generator import QwenResponseGenerator
from utils.data_storage import DataStorage
from config import TOPICS, EKMAN_EMOTIONS, APP_TITLE, APP_DESCRIPTION
import config

# Load models ONCE globally (shared across all users)
@st.cache_resource
def load_shared_models():
    """Load models once and share across all users/sessions"""
    print("🔄 Loading models globally (shared across all users)...")
    
    # Load BERT emotion classifier with 2-stage pipeline
    bert_classifier = BERTEmotionClassifier(
        use_two_stage=config.USE_TWO_STAGE_PIPELINE
    )
    
    # Load Qwen response generator
    qwen_generator = QwenResponseGenerator()
    
    print("✅ Global models loaded successfully!")
    return bert_classifier, qwen_generator

# Initialize session state
def init_session_state():
    """Initialize all session state variables"""
    if 'page' not in st.session_state:
        st.session_state.page = 'survey'
    
    if 'user_info' not in st.session_state:
        st.session_state.user_info = {}
    
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    
    if 'current_topic' not in st.session_state:
        st.session_state.current_topic = None
    
    if 'conversation_id' not in st.session_state:
        st.session_state.conversation_id = None
    
    if 'data_storage' not in st.session_state:
        st.session_state.data_storage = DataStorage()

def render_survey_page():
    """Render the survey form page"""
    st.title("🤖 Chatbot A/B Testing Experiment")
    
    st.markdown("---")
    
    # Single combined info box with all essential information
    st.info("""
    **Welcome to our research experiment!**  
    
    Meet **Qwen**, your AI conversation partner. You'll compare two types of responses:  
    • **Response A**: Standard AI response  
    • **Response B**: AI response that adapts to emotions  
    
    **How it works:** Select a topic → Chat → Compare A & B → Choose your favorite (~10-15 min)  
    
    ⚠️ **English only** - Please conduct all conversations in English.
    """)
    
    st.markdown("---")
    st.subheader("📋 Participant Information")
    st.markdown("Please fill in your basic information to begin the experiment.")
    
    with st.form("survey_form"):
        full_name = st.text_input("Full Name *", placeholder="e.g., John Doe")
        
        col1, col2 = st.columns(2)
        with col1:
            batch = st.text_input("Batch / Angkatan *", placeholder="e.g., 2021")
        with col2:
            gender = st.selectbox("Gender *", ["Select...", "Male", "Female", "Other", "Prefer not to say"])
        
        year_of_birth = st.number_input(
            "Year of Birth *", 
            min_value=1950, 
            max_value=2010, 
            value=2000,
            step=1
        )
        
        # Additional optional fields
        st.markdown("##### Optional Information")
        department = st.text_input("Department/Major", placeholder="e.g., Computer Science")
        email = st.text_input("Email", placeholder="optional@email.com")
        
        submitted = st.form_submit_button("🚀 Start Chatbot Experiment", use_container_width=True)
        
        if submitted:
            # Validate required fields
            if not full_name or not batch or gender == "Select...":
                st.error("⚠️ Please fill in all required fields marked with *")
            else:
                # Store user information
                st.session_state.user_info = {
                    'full_name': full_name,
                    'batch': batch,
                    'gender': gender,
                    'year_of_birth': year_of_birth,
                    'department': department,
                    'email': email,
                    'timestamp': datetime.now().isoformat()
                }
                
                # Save user info
                st.session_state.data_storage.save_user_info(st.session_state.user_info)
                
                # Generate conversation ID
                st.session_state.conversation_id = datetime.now().strftime("%Y%m%d_%H%M%S")
                
                # Move to chat page
                st.session_state.page = 'chat'
                st.rerun()

def render_chat_page():
    """Render the main chatbot A/B testing page"""
    # Load shared models (cached globally)
    bert_classifier, qwen_generator = load_shared_models()
    
    # Show greeting message only once when entering chat page
    if 'greeted' not in st.session_state:
        st.session_state.greeted = True
        # Display greeting from Claude
        st.success(f"👋 **Hello {st.session_state.user_info['full_name']}!** I'm Claude, your AI assistant for this experiment. Let's have a great conversation!")
    
    # Header with user info
    st.title("💬 Chatbot A/B Testing Experiment")
    
    with st.sidebar:
        st.markdown("### 👤 Participant Info")
        st.markdown(f"**Name:** {st.session_state.user_info['full_name']}")
        st.markdown(f"**Batch:** {st.session_state.user_info['batch']}")
        st.markdown("---")
        
        # Topic selection
        st.markdown("### 🎯 Select Conversation Topic")
        
        if st.session_state.current_topic is None:
            topic_options = ["Select a topic..."] + TOPICS
            selected_topic = st.selectbox("Topic", topic_options, key="topic_selector")
            
            if selected_topic != "Select a topic..." and st.button("Start Conversation"):
                st.session_state.current_topic = selected_topic
                st.rerun()
        else:
            st.success(f"**Current Topic:** {st.session_state.current_topic}")
            
            if st.button("Change Topic"):
                # Save current chat before changing
                if st.session_state.chat_history:
                    st.warning("Changing topic will start a new conversation.")
                st.session_state.current_topic = None
                st.session_state.chat_history = []
                st.rerun()
        
        st.markdown("---")
        
        # Statistics
        st.markdown("### 📊 Session Stats")
        st.metric("Messages Sent", len([msg for msg in st.session_state.chat_history if msg['role'] == 'user']))
        st.metric("Preferences Voted", len([msg for msg in st.session_state.chat_history if msg.get('user_preference')]))
        
        st.markdown("---")
        
        # Reset button
        if st.button("🔄 Reset Session", type="secondary"):
            st.session_state.chat_history = []
            st.session_state.current_topic = None
            st.rerun()
        
        if st.button("🏁 End Experiment", type="primary"):
            st.session_state.page = 'thank_you'
            st.rerun()
    
    # Main chat area
    if st.session_state.current_topic is None:
        st.info("👈 Please select a conversation topic from the sidebar to begin.")
        return
    
    st.markdown(f"**Topic:** {st.session_state.current_topic}")
    st.markdown("---")
    
    # Display chat history
    for idx, message in enumerate(st.session_state.chat_history):
        if message['role'] == 'user':
            with st.chat_message("user"):
                st.markdown(message['content'])
        
        elif message['role'] == 'assistant':
            # Display both responses side by side (blind A/B test)
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("#### 💬 Response A")
                st.info(message['response_a'])
                # Show thinking process if available (collapsible)
                if message.get('thinking_a'):
                    with st.expander("🧠 View AI Thinking Process"):
                        st.markdown(message['thinking_a'])
            
            with col2:
                st.markdown("#### 💬 Response B")
                st.success(message['response_b'])
                # Show thinking process if available (collapsible)
                if message.get('thinking_b'):
                    with st.expander("🧠 View AI Thinking Process"):
                        st.markdown(message['thinking_b'])
            
            # Show 2-stage detection results (for transparency) - hidden for blind testing
            # Uncomment below to show emotion detection results to users
            # if message.get('detected_emotion'):
            #     all_emotions = message.get('all_emotions', [message['detected_emotion']])
            #     stage1_label = message.get('stage1_label', 'unknown')
            #     stage1_confidence = message.get('stage1_confidence', 0.0)
            #     
            #     with st.expander("🎯 Emotion Detection Results (2-Stage Pipeline)"):
            #         # Stage 1
            #         st.markdown(f"**Stage 1:** {stage1_label.capitalize()} "
            #                    f"(confidence: {stage1_confidence:.2f})")
            #         
            #         # Stage 2 (only if emotional)
            #         if stage1_label == 'emotional' or stage1_label == 'unknown':
            #             st.markdown(f"**Stage 2 - Primary emotion:** {message['detected_emotion']}")
            #             if len(all_emotions) > 1:
            #                 st.markdown(f"**All detected emotions:** {', '.join(all_emotions)}")
            
            # Preference selection
            preference_key = f"preference_{idx}"
            
            if message.get('user_preference'):
                st.success(f"✅ You preferred: **Response {message['user_preference']}**")
            else:
                st.markdown("##### Which response do you prefer?")
                col_a, col_b = st.columns(2)
                
                with col_a:
                    if st.button("👍 Prefer Response A", key=f"vote_a_{idx}", use_container_width=True):
                        st.session_state.chat_history[idx]['user_preference'] = 'A'
                        
                        # Save to storage
                        st.session_state.data_storage.save_interaction(
                            user_info=st.session_state.user_info,
                            conversation_id=st.session_state.conversation_id,
                            topic=st.session_state.current_topic,
                            message=message,
                            preference='A'
                        )
                        st.rerun()
                
                with col_b:
                    if st.button("👍 Prefer Response B", key=f"vote_b_{idx}", use_container_width=True):
                        st.session_state.chat_history[idx]['user_preference'] = 'B'
                        
                        # Save to storage
                        st.session_state.data_storage.save_interaction(
                            user_info=st.session_state.user_info,
                            conversation_id=st.session_state.conversation_id,
                            topic=st.session_state.current_topic,
                            message=message,
                            preference='B'
                        )
                        st.rerun()
    
    # Chat input
    user_input = st.chat_input("Type your message here...")
    
    if user_input:
        # Add user message
        st.session_state.chat_history.append({
            'role': 'user',
            'content': user_input,
            'timestamp': datetime.now().isoformat()
        })
        
        with st.spinner("🤔 Generating responses..."):
            try:
                # 1. Detect emotion(s) using multi-label BERT
                emotion_result = bert_classifier.predict_emotion_with_confidence(user_input)
                
                # Extract primary emotion for response generation
                primary_emotion = emotion_result.get('primary_emotion', emotion_result.get('emotion'))
                all_emotions = emotion_result.get('predicted_emotions', [primary_emotion])
                all_scores = emotion_result.get('all_scores', {})
                
                # Print 2-Stage BERT results to CMD/terminal
                print("\n" + "="*70)
                print("🎯 2-STAGE EMOTION DETECTION RESULTS")
                print("="*70)
                print(f"User Input: \"{user_input}\"")
                
                # Stage 1 results
                stage1_label = emotion_result.get('stage1_label', 'unknown')
                stage1_confidence = emotion_result.get('stage1_confidence', 0.0)
                stage1_probs = emotion_result.get('stage1_probabilities', {})
                
                print(f"\n📍 STAGE 1: Neutral/Emotional Detection")
                print(f"   Result: {stage1_label.upper()} (confidence: {stage1_confidence:.3f})")
                if stage1_probs:
                    print(f"   Probabilities: Neutral={stage1_probs.get('neutral', 0):.3f}, "
                          f"Emotional={stage1_probs.get('emotional', 0):.3f}")
                
                # Stage 2 results (only if emotional)
                if stage1_label == 'emotional' or stage1_label == 'unknown':
                    print(f"\n📍 STAGE 2: Emotion Classification")
                    print(f"   Primary Emotion: {primary_emotion.upper()}")
                    print(f"   Predicted Emotions (threshold > 0.3): {', '.join(all_emotions) if all_emotions else 'None'}")
                    print("\n   📊 Confidence Scores (All Emotions):")
                    print("   " + "-" * 66)
                    
                    # Sort by confidence score (descending)
                    sorted_scores = sorted(all_scores.items(), key=lambda x: x[1], reverse=True)
                    for emotion, score in sorted_scores:
                        # Visual bar representation
                        bar_length = int(score * 40)  # 40 chars max
                        bar = "█" * bar_length + "░" * (40 - bar_length)
                        # Mark if above threshold
                        marker = "✓" if score > 0.3 else " "
                        print(f"     {marker} {emotion:10s} : {score:.4f}  {bar}")
                else:
                    print(f"\n📍 STAGE 2: Skipped (text is neutral)")
                
                print("="*70 + "\n")
                
                # Determine if we should use emotion-based response
                stage1_label = emotion_result.get('stage1_label', 'unknown')
                use_emotion_for_response_b = (stage1_label == 'emotional' or stage1_label == 'unknown')
                
                # 2. Generate Response A (Generic - No emotion, always neutral)
                response_a_text, thinking_a = qwen_generator.generate_response(
                    user_message=user_input,
                    topic=st.session_state.current_topic,
                    emotion=None
                )
                
                # 3. Generate Response B (Emotion-based ONLY if emotional detected)
                if use_emotion_for_response_b and primary_emotion != 'neutral':
                    # Use emotion-enhanced response
                    response_b_text, thinking_b = qwen_generator.generate_response(
                        user_message=user_input,
                        topic=st.session_state.current_topic,
                        emotion=primary_emotion,
                        all_emotions=all_emotions  # Pass all detected emotions
                    )
                else:
                    # Use neutral response (text is neutral)
                    response_b_text, thinking_b = qwen_generator.generate_response(
                        user_message=user_input,
                        topic=st.session_state.current_topic,
                        emotion=None
                    )
                
                # Add assistant responses with 2-stage pipeline info
                st.session_state.chat_history.append({
                    'role': 'assistant',
                    'user_message': user_input,  # Store the user message that triggered this response
                    'response_a': response_a_text,
                    'response_b': response_b_text,
                    'thinking_a': thinking_a,  # Store thinking process for A
                    'thinking_b': thinking_b,  # Store thinking process for B
                    'detected_emotion': primary_emotion,
                    'all_emotions': all_emotions,
                    'emotion_scores': emotion_result.get('all_scores', {}),
                    # Stage 1 info for A/B testing analysis
                    'stage1_label': emotion_result.get('stage1_label', 'unknown'),
                    'stage1_confidence': emotion_result.get('stage1_confidence', 0.0),
                    'stage1_probabilities': emotion_result.get('stage1_probabilities', {}),
                    'skip_emotion_detection': emotion_result.get('skip_emotion_detection', False),
                    'used_emotion_for_b': use_emotion_for_response_b and primary_emotion != 'neutral',
                    'user_preference': None,
                    'timestamp': datetime.now().isoformat()
                })
                
            except Exception as e:
                st.error(f"❌ Error generating responses: {str(e)}")
        
        st.rerun()

def render_thank_you_page():
    """Render thank you page after experiment"""
    st.title("🎉 Thank You for Participating!")
    
    st.markdown("""
    ### Experiment Completed Successfully
    
    Thank you for your valuable contribution to our research on emotion-based conversational AI!
    
    Your responses have been recorded and will help us understand how emotion detection 
    can improve chatbot interactions.
    
    #### 📊 Your Session Summary:
    """)
    
    total_messages = len([msg for msg in st.session_state.chat_history if msg['role'] == 'user'])
    total_votes = len([msg for msg in st.session_state.chat_history if msg.get('user_preference')])
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Messages Sent", total_messages)
    with col2:
        st.metric("Preferences Voted", total_votes)
    with col3:
        completion_rate = (total_votes / total_messages * 100) if total_messages > 0 else 0
        st.metric("Completion Rate", f"{completion_rate:.1f}%")
    
    st.markdown("---")
    
    if st.button("🔄 Start New Session"):
        # Reset all session state
        for key in ['page', 'user_info', 'chat_history', 'current_topic', 'conversation_id', 'greeted']:
            if key in st.session_state:
                del st.session_state[key]
        st.rerun()
    
    st.markdown("""
    ---
    
    If you have any questions about this research, please contact the research team.
    
    **Developed for A/B Testing Research on Emotion-Based Chatbot Responses**
    """)

def main():
    """Main application entry point"""
    # Page configuration
    st.set_page_config(
        page_title="Emotion-Based Chatbot A/B Testing",
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Custom CSS
    st.markdown("""
        <style>
        .stButton > button {
            width: 100%;
        }
        .main {
            padding: 2rem;
        }
        </style>
    """, unsafe_allow_html=True)
    
    # Initialize session state
    init_session_state()
    
    # Route to appropriate page
    if st.session_state.page == 'survey':
        render_survey_page()
    elif st.session_state.page == 'chat':
        render_chat_page()
    elif st.session_state.page == 'thank_you':
        render_thank_you_page()

if __name__ == "__main__":
    main()
