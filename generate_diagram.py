"""
System Architecture Diagram Generator
Creates a visual representation of the chatbot system
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import matplotlib.lines as mlines

def create_architecture_diagram():
    fig, ax = plt.subplots(1, 1, figsize=(16, 12))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 12)
    ax.axis('off')
    
    # Title
    ax.text(5, 11.5, 'Emotion-Based Chatbot A/B Testing System Architecture', 
            ha='center', va='top', fontsize=18, fontweight='bold')
    
    # Color scheme
    color_user = '#e8f4f8'
    color_app = '#fff4e6'
    color_model = '#e8f5e9'
    color_data = '#f3e5f5'
    
    # Layer 1: User Interface
    user_box = FancyBboxPatch((0.5, 9.5), 9, 1.5, 
                              boxstyle="round,pad=0.1", 
                              edgecolor='#2196F3', facecolor=color_user, linewidth=2)
    ax.add_patch(user_box)
    ax.text(5, 10.7, 'USER INTERFACE LAYER', ha='center', fontsize=12, fontweight='bold')
    ax.text(5, 10.2, 'Streamlit Web Application', ha='center', fontsize=10)
    
    # Survey Form
    ax.add_patch(FancyBboxPatch((1, 9.6), 2.5, 0.4, boxstyle="round,pad=0.05", 
                                facecolor='white', edgecolor='#2196F3'))
    ax.text(2.25, 9.8, 'Survey Form', ha='center', va='center', fontsize=9)
    
    # Chat Interface
    ax.add_patch(FancyBboxPatch((4, 9.6), 2.5, 0.4, boxstyle="round,pad=0.05", 
                                facecolor='white', edgecolor='#2196F3'))
    ax.text(5.25, 9.8, 'Chat Interface', ha='center', va='center', fontsize=9)
    
    # Voting System
    ax.add_patch(FancyBboxPatch((7, 9.6), 2.5, 0.4, boxstyle="round,pad=0.05", 
                                facecolor='white', edgecolor='#2196F3'))
    ax.text(8.25, 9.8, 'Voting System', ha='center', va='center', fontsize=9)
    
    # Layer 2: Application Logic
    app_box = FancyBboxPatch((0.5, 7.2), 9, 2, 
                             boxstyle="round,pad=0.1", 
                             edgecolor='#FF9800', facecolor=color_app, linewidth=2)
    ax.add_patch(app_box)
    ax.text(5, 8.9, 'APPLICATION LOGIC LAYER', ha='center', fontsize=12, fontweight='bold')
    
    # App Components
    ax.add_patch(FancyBboxPatch((1, 8.2), 2, 0.8, boxstyle="round,pad=0.05", 
                                facecolor='white', edgecolor='#FF9800'))
    ax.text(2, 8.7, 'Session', ha='center', fontsize=9, fontweight='bold')
    ax.text(2, 8.4, 'Management', ha='center', fontsize=8)
    
    ax.add_patch(FancyBboxPatch((4, 8.2), 2, 0.8, boxstyle="round,pad=0.05", 
                                facecolor='white', edgecolor='#FF9800'))
    ax.text(5, 8.7, 'Topic', ha='center', fontsize=9, fontweight='bold')
    ax.text(5, 8.4, 'Selection', ha='center', fontsize=8)
    
    ax.add_patch(FancyBboxPatch((7, 8.2), 2, 0.8, boxstyle="round,pad=0.05", 
                                facecolor='white', edgecolor='#FF9800'))
    ax.text(8, 8.7, 'Response', ha='center', fontsize=9, fontweight='bold')
    ax.text(8, 8.4, 'Coordinator', ha='center', fontsize=8)
    
    ax.add_patch(FancyBboxPatch((2.5, 7.4), 5, 0.6, boxstyle="round,pad=0.05", 
                                facecolor='white', edgecolor='#FF9800'))
    ax.text(5, 7.7, 'config.py - System Configuration', ha='center', fontsize=9)
    
    # Layer 3: Model Layer
    model_box = FancyBboxPatch((0.5, 4.5), 9, 2.4, 
                               boxstyle="round,pad=0.1", 
                               edgecolor='#4CAF50', facecolor=color_model, linewidth=2)
    ax.add_patch(model_box)
    ax.text(5, 6.6, 'AI MODEL LAYER', ha='center', fontsize=12, fontweight='bold')
    
    # BERT Model
    ax.add_patch(FancyBboxPatch((1, 5.5), 3.5, 1, boxstyle="round,pad=0.05", 
                                facecolor='white', edgecolor='#4CAF50', linewidth=2))
    ax.text(2.75, 6.2, 'BERT Emotion Classifier', ha='center', fontsize=10, fontweight='bold')
    ax.text(2.75, 5.9, 'bert_emotion_classifier.py', ha='center', fontsize=8, style='italic')
    ax.text(2.75, 5.7, '6 Ekman Emotions', ha='center', fontsize=8)
    
    # Qwen Model
    ax.add_patch(FancyBboxPatch((5.5, 5.5), 3.5, 1, boxstyle="round,pad=0.05", 
                                facecolor='white', edgecolor='#4CAF50', linewidth=2))
    ax.text(7.25, 6.2, 'Qwen Response Generator', ha='center', fontsize=10, fontweight='bold')
    ax.text(7.25, 5.9, 'qwen_response_generator.py', ha='center', fontsize=8, style='italic')
    ax.text(7.25, 5.7, 'Generic & Emotion-Based', ha='center', fontsize=8)
    
    # Pre-trained models
    ax.add_patch(FancyBboxPatch((1.5, 4.7), 2.5, 0.5, boxstyle="round,pad=0.03", 
                                facecolor='#E8F5E9', edgecolor='#4CAF50'))
    ax.text(2.75, 4.95, 'Fine-tuned BERT', ha='center', fontsize=8)
    ax.text(2.75, 4.8, 'best_model_multiclass.pt', ha='center', fontsize=7, style='italic')
    
    ax.add_patch(FancyBboxPatch((6, 4.7), 2.5, 0.5, boxstyle="round,pad=0.03", 
                                facecolor='#E8F5E9', edgecolor='#4CAF50'))
    ax.text(7.25, 4.95, 'Qwen 2.5 1.5B', ha='center', fontsize=8)
    ax.text(7.25, 4.8, 'Hugging Face Model', ha='center', fontsize=7, style='italic')
    
    # Layer 4: Data Layer
    data_box = FancyBboxPatch((0.5, 1.8), 9, 2.4, 
                              boxstyle="round,pad=0.1", 
                              edgecolor='#9C27B0', facecolor=color_data, linewidth=2)
    ax.add_patch(data_box)
    ax.text(5, 3.9, 'DATA STORAGE LAYER', ha='center', fontsize=12, fontweight='bold')
    
    # Data Storage Module
    ax.add_patch(FancyBboxPatch((3.5, 3.2), 3, 0.6, boxstyle="round,pad=0.05", 
                                facecolor='white', edgecolor='#9C27B0'))
    ax.text(5, 3.5, 'data_storage.py', ha='center', fontsize=10, fontweight='bold')
    
    # Data Files
    ax.add_patch(FancyBboxPatch((1, 2), 2.3, 0.9, boxstyle="round,pad=0.05", 
                                facecolor='white', edgecolor='#9C27B0'))
    ax.text(2.15, 2.7, 'user_profiles.json', ha='center', fontsize=9, fontweight='bold')
    ax.text(2.15, 2.4, 'Demographics', ha='center', fontsize=8)
    ax.text(2.15, 2.15, 'Registration Info', ha='center', fontsize=8)
    
    ax.add_patch(FancyBboxPatch((3.8, 2), 2.4, 0.9, boxstyle="round,pad=0.05", 
                                facecolor='white', edgecolor='#9C27B0'))
    ax.text(5, 2.7, 'ab_test_results.json', ha='center', fontsize=9, fontweight='bold')
    ax.text(5, 2.4, 'A/B Preferences', ha='center', fontsize=8)
    ax.text(5, 2.15, 'Voting Data', ha='center', fontsize=8)
    
    ax.add_patch(FancyBboxPatch((6.7, 2), 2.3, 0.9, boxstyle="round,pad=0.05", 
                                facecolor='white', edgecolor='#9C27B0'))
    ax.text(7.85, 2.7, 'conversation_logs.json', ha='center', fontsize=9, fontweight='bold')
    ax.text(7.85, 2.4, 'Chat History', ha='center', fontsize=8)
    ax.text(7.85, 2.15, 'Full Conversations', ha='center', fontsize=8)
    
    # Layer 5: Analysis
    analysis_box = FancyBboxPatch((0.5, 0.2), 9, 1.3, 
                                  boxstyle="round,pad=0.1", 
                                  edgecolor='#607D8B', facecolor='#ECEFF1', linewidth=2)
    ax.add_patch(analysis_box)
    ax.text(5, 1.3, 'ANALYSIS & REPORTING LAYER', ha='center', fontsize=12, fontweight='bold')
    
    ax.add_patch(FancyBboxPatch((1.5, 0.4), 2, 0.5, boxstyle="round,pad=0.05", 
                                facecolor='white', edgecolor='#607D8B'))
    ax.text(2.5, 0.65, 'Statistical Analysis', ha='center', fontsize=9)
    
    ax.add_patch(FancyBboxPatch((4, 0.4), 2, 0.5, boxstyle="round,pad=0.05", 
                                facecolor='white', edgecolor='#607D8B'))
    ax.text(5, 0.65, 'Visualizations', ha='center', fontsize=9)
    
    ax.add_patch(FancyBboxPatch((6.5, 0.4), 2, 0.5, boxstyle="round,pad=0.05", 
                                facecolor='white', edgecolor='#607D8B'))
    ax.text(7.5, 0.65, 'CSV Export', ha='center', fontsize=9)
    
    # Data Flow Arrows
    # User -> App
    ax.annotate('', xy=(5, 9.2), xytext=(5, 9.5),
                arrowprops=dict(arrowstyle='->', lw=2, color='#2196F3'))
    
    # App -> Models
    ax.annotate('', xy=(2.75, 6.6), xytext=(2.75, 7.2),
                arrowprops=dict(arrowstyle='->', lw=2, color='#4CAF50'))
    ax.text(1.5, 6.9, 'User Message', fontsize=8, style='italic')
    
    ax.annotate('', xy=(7.25, 6.6), xytext=(7.25, 7.2),
                arrowprops=dict(arrowstyle='->', lw=2, color='#4CAF50'))
    ax.text(6, 6.9, 'Generate Responses', fontsize=8, style='italic')
    
    # Models -> App
    ax.annotate('', xy=(7.5, 7.2), xytext=(7.5, 6.6),
                arrowprops=dict(arrowstyle='->', lw=2, color='#FF9800'))
    ax.text(8, 6.9, 'Responses A & B', fontsize=8, style='italic')
    
    ax.annotate('', xy=(2.5, 7.2), xytext=(2.5, 6.6),
                arrowprops=dict(arrowstyle='->', lw=2, color='#FF9800'))
    ax.text(1, 6.9, 'Emotion Label', fontsize=8, style='italic')
    
    # App -> Data
    ax.annotate('', xy=(5, 4.2), xytext=(5, 7.2),
                arrowprops=dict(arrowstyle='->', lw=2, color='#9C27B0'))
    ax.text(5.5, 5.7, 'Save Data', fontsize=8, style='italic')
    
    # Data -> Analysis
    ax.annotate('', xy=(5, 1.6), xytext=(5, 1.8),
                arrowprops=dict(arrowstyle='->', lw=2, color='#607D8B'))
    
    # Add legend
    legend_elements = [
        mpatches.Patch(facecolor=color_user, edgecolor='#2196F3', label='User Interface'),
        mpatches.Patch(facecolor=color_app, edgecolor='#FF9800', label='Application Logic'),
        mpatches.Patch(facecolor=color_model, edgecolor='#4CAF50', label='AI Models'),
        mpatches.Patch(facecolor=color_data, edgecolor='#9C27B0', label='Data Storage'),
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('system_architecture.png', dpi=300, bbox_inches='tight', facecolor='white')
    print("✅ System architecture diagram saved: system_architecture.png")
    plt.close()


if __name__ == "__main__":
    print("Generating system architecture diagram...")
    create_architecture_diagram()
    print("Done!")
