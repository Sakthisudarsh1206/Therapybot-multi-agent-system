"""
TherapyBot SLP - Streamlit Frontend
Beautiful chat interface for the therapy chatbot
"""

import streamlit as st
import sys
import os
from datetime import datetime
import uuid

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.agent1_ml_enhanced import MLEnhancedIntentSentimentAgent
from agents.agent2_rag_retriever import LocalRAGRetriever
from agents.agent3_response_generator import GroqResponseGenerator
from utils.memory_manager import MemoryManager

# Page configuration
st.set_page_config(
    page_title="TherapyBot SLP",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .stChatMessage {
        padding: 1rem;
        border-radius: 10px;
    }
    .emotion-badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 15px;
        font-size: 0.85rem;
        font-weight: 600;
        margin: 0.25rem;
    }
    .crisis-warning {
        background-color: #ff4444;
        color: white;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
def initialize_session_state():
    """Initialize all session state variables"""
    if 'initialized' not in st.session_state:
        st.session_state.initialized = False
        st.session_state.agents_loaded = False
        st.session_state.messages = []
        st.session_state.user_id = str(uuid.uuid4())[:8]
        st.session_state.conversation_count = 0
        st.session_state.show_analysis = True

def initialize_agents():
    """Initialize all agents (cached for performance)"""
    if not st.session_state.agents_loaded:
        with st.spinner("🔧 Initializing AI agents... This may take 30-60 seconds..."):
            try:
                # Progress tracking
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                # Agent 1
                status_text.text("Loading Agent 1: ML-Enhanced Analyzer (28 emotions, Zero-shot Intent)...")
                st.session_state.agent1 = MLEnhancedIntentSentimentAgent()
                progress_bar.progress(33)
                
                # Agent 2
                status_text.text("Loading Agent 2: Knowledge Retriever...")
                st.session_state.agent2 = LocalRAGRetriever()
                st.session_state.agent2.load_existing_vectorstore()
                progress_bar.progress(66)
                
                # Agent 3
                status_text.text("Loading Agent 3: Response Generator...")
                st.session_state.agent3 = GroqResponseGenerator()
                progress_bar.progress(100)
                
                # Memory
                st.session_state.memory = MemoryManager()
                
                st.session_state.agents_loaded = True
                status_text.text("✅ All agents ready!")
                progress_bar.empty()
                status_text.empty()
                
            except Exception as e:
                st.error(f"Error initializing agents: {e}")
                st.stop()

def get_emotion_color(emotion):
    """Get color for emotion badge"""
    emotion_colors = {
        'joy': '#4CAF50',
        'sadness': '#2196F3',
        'anger': '#F44336',
        'fear': '#9C27B0',
        'surprise': '#FF9800',
        'disgust': '#795548',
        'neutral': '#9E9E9E',
        'love': '#E91E63',
        'anxiety': '#673AB7',
        'depression': '#607D8B'
    }
    return emotion_colors.get(emotion.lower(), '#9E9E9E')

def display_quick_summary(analysis):
    """Display quick visual summary of analysis"""
    if not analysis:
        return
    
    # Create a nice summary card
    st.markdown("### 📊 Quick Analysis Summary")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        emotion = analysis.get('primary_emotion', 'neutral')
        intensity = analysis.get('emotion_intensity', 'low')
        color = get_emotion_color(emotion)
        st.markdown(f"""
        <div style="background-color: {color}; padding: 10px; border-radius: 8px; color: white; text-align: center;">
            <div style="font-size: 1.5rem;">😊</div>
            <div style="font-size: 0.9rem; font-weight: bold;">{emotion.upper()}</div>
            <div style="font-size: 0.7rem;">{intensity} intensity</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        sentiment = analysis.get('sentiment', 'NEUTRAL')
        sent_conf = analysis.get('sentiment_confidence', 0)
        sent_color = '#4CAF50' if sentiment == 'POSITIVE' else '#F44336' if sentiment == 'NEGATIVE' else '#9E9E9E'
        st.markdown(f"""
        <div style="background-color: {sent_color}; padding: 10px; border-radius: 8px; color: white; text-align: center;">
            <div style="font-size: 1.5rem;">💭</div>
            <div style="font-size: 0.9rem; font-weight: bold;">{sentiment}</div>
            <div style="font-size: 0.7rem;">{sent_conf:.0%} confidence</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        intent = analysis.get('intent', 'GENERAL')
        intent_conf = analysis.get('intent_confidence', 0)
        st.markdown(f"""
        <div style="background-color: #1f77b4; padding: 10px; border-radius: 8px; color: white; text-align: center;">
            <div style="font-size: 1.5rem;">🎯</div>
            <div style="font-size: 0.9rem; font-weight: bold;">{intent}</div>
            <div style="font-size: 0.7rem;">{intent_conf:.0%} confidence</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        risk = analysis.get('explanation', {}).get('risk_level', 'low')
        risk_emoji = '🚨' if risk == 'high' else '⚠️' if risk == 'medium' else '✅'
        risk_color = '#F44336' if risk == 'high' else '#FF9800' if risk == 'medium' else '#4CAF50'
        st.markdown(f"""
        <div style="background-color: {risk_color}; padding: 10px; border-radius: 8px; color: white; text-align: center;">
            <div style="font-size: 1.5rem;">{risk_emoji}</div>
            <div style="font-size: 0.9rem; font-weight: bold;">{risk.upper()} RISK</div>
            <div style="font-size: 0.7rem;">Assessment level</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")

def display_thinking_process(analysis):
    """Display AI's thinking process for transparency"""
    if not analysis or 'thinking_process' not in analysis:
        return
    
    # Show quick summary first
    display_quick_summary(analysis)
    
    with st.expander("🧠 AI Thinking Process (Transparency)", expanded=True):
        st.markdown("### How the AI Analyzed Your Message")
        st.markdown("---")
        
        thinking_steps = analysis['thinking_process']
        
        for step_data in thinking_steps:
            step_num = step_data['step']
            title = step_data['title']
            process = step_data['process']
            details = step_data['details']
            
            # Create collapsible section for each step
            with st.container():
                st.markdown(f"#### {title}")
                st.write(f"**{process}**")
                
                for detail in details:
                    st.markdown(f"- {detail}")
                
                if step_num < len(thinking_steps):
                    st.markdown("---")

def display_explanation(analysis):
    """Display human-readable explanations"""
    if not analysis or 'explanation' not in analysis:
        return
    
    explanation = analysis['explanation']
    
    with st.expander("💡 Analysis Explanation", expanded=False):
        # Overall assessment with appropriate styling
        risk_level = explanation.get('risk_level', 'low')
        assessment = explanation.get('overall_assessment', '')
        
        if risk_level == 'high':
            st.error(assessment)
        elif risk_level == 'medium':
            st.warning(assessment)
        else:
            st.info(assessment)
        
        st.markdown("---")
        
        # Emotion reasoning
        if explanation.get('emotion_reasoning'):
            st.markdown("**🎭 Emotion Detection Reasoning:**")
            for reason in explanation['emotion_reasoning']:
                st.markdown(f"- {reason}")
            st.markdown("")
        
        # Sentiment reasoning
        if explanation.get('sentiment_reasoning'):
            st.markdown("**💭 Sentiment Analysis Reasoning:**")
            for reason in explanation['sentiment_reasoning']:
                st.markdown(f"- {reason}")
            st.markdown("")
        
        # Intent reasoning
        if explanation.get('intent_reasoning'):
            st.markdown("**🎯 Intent Classification Reasoning:**")
            for reason in explanation['intent_reasoning']:
                st.markdown(f"- {reason}")
            st.markdown("")
        
        # Linguistic reasoning
        if explanation.get('linguistic_reasoning'):
            st.markdown("**🔬 Linguistic Pattern Analysis:**")
            for reason in explanation['linguistic_reasoning']:
                st.markdown(f"{reason}")
            st.markdown("")
        
        # Cognitive reasoning
        if explanation.get('cognitive_reasoning'):
            st.markdown("**🧠 Cognitive Pattern Detection:**")
            for reason in explanation['cognitive_reasoning']:
                st.markdown(f"{reason}")

def display_analysis(analysis):
    """Display COMPLETE WORKFLOW analysis with step-by-step transparency"""
    if not analysis:
        return
    
    with st.expander("� Complete Workflow & Detailed Analysis", expanded=False):
        st.markdown("### 🧬 AI Decision-Making Workflow")
        st.markdown("*See exactly how the AI processes your input step-by-step*")
        st.markdown("---")
        
        # STEP 1: NLP Preprocessing
        st.markdown("#### 📝 **Step 1: NLP Preprocessing Pipeline**")
        st.markdown("**What happens:** Text cleaning, tokenization, lemmatization using SpaCy")
        col1, col2 = st.columns([1, 2])
        with col1:
            st.markdown("**Input text:**")
            st.code(analysis.get('original_text', 'N/A')[:100], language=None)
        with col2:
            preprocessed = analysis.get('preprocessed', {})
            st.markdown("**Preprocessed output:**")
            st.write(f"• Tokens: {preprocessed.get('token_count', 0)} words")
            st.write(f"• Sentences: {preprocessed.get('sentence_count', 0)}")
            
            # Handle entities (they are tuples of (text, label))
            entities = preprocessed.get('entities', [])
            if entities:
                entity_str = ', '.join([f"{ent[0]} ({ent[1]})" if isinstance(ent, tuple) else str(ent) for ent in entities])
                st.write(f"• Entities: {entity_str}")
            else:
                st.write("• Entities: None")
            
            if preprocessed.get('lemmatized'):
                st.code(preprocessed['lemmatized'][:100], language=None)
        st.markdown("**Why:** Clean text improves accuracy of downstream models")
        st.markdown("---")
        
        # STEP 2: Linguistic Feature Extraction (NOVEL)
        st.markdown("#### 🔬 **Step 2: Linguistic Feature Extraction (LIWC-based)**")
        st.markdown("**What happens:** Extract psychological language patterns based on LIWC research")
        ling = analysis.get('linguistic_features', {})
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Self-Focus Score", f"{ling.get('self_focus_score', 0):.1f}%")
            st.caption("I/me/my pronouns - indicates rumination")
        with col2:
            st.metric("Absolutist Language", f"{ling.get('absolutist_score', 0):.1f}%")
            st.caption("always/never/completely - black/white thinking")
        with col3:
            temporal = ling.get('temporal_orientation', {})
            st.write(f"**Temporal Focus:**")
            st.write(f"Past: {temporal.get('past', 0)}")
            st.write(f"Present: {temporal.get('present', 0)}")
            st.write(f"Future: {temporal.get('future', 0)}")
        
        if ling.get('categories'):
            st.markdown("**Detected LIWC Categories:**")
            cats = ling['categories']
            st.write(f"• Cognitive words: {cats.get('cognitive', [])}") 
            st.write(f"• Emotion words: {cats.get('emotion', [])}")
            st.write(f"• Social words: {cats.get('social', [])}")
        st.markdown("**Why:** LIWC patterns correlate with mental health states in clinical research")
        st.markdown("---")
        
        # STEP 3: Cognitive Distortion Detection (NOVEL)
        st.markdown("#### 🧠 **Step 3: Cognitive Distortion Detection (Beck's CT)**")
        st.markdown("**What happens:** Pattern matching for 8 cognitive distortion types from Beck's Cognitive Therapy")
        cog = analysis.get('cognitive_distortions', {})
        col1, col2 = st.columns([1, 2])
        with col1:
            st.metric("Distortions Found", cog.get('count', 0))
            severity = cog.get('severity', 'low')
            severity_color = {'low': '🟢', 'medium': '🟡', 'high': '🔴'}.get(severity, '⚪')
            st.markdown(f"**Severity:** {severity_color} {severity.upper()}")
        with col2:
            if cog.get('distortions'):
                st.markdown("**Detected Patterns:**")
                for dist in cog['distortions']:
                    st.markdown(f"• **{dist['type'].replace('_', ' ').title()}**")
                    st.caption(f"  → {dist['description']}")
                    if dist.get('matched_phrase'):
                        st.code(f'"{dist["matched_phrase"]}"', language=None)
            else:
                st.success("✓ No cognitive distortions detected")
        st.markdown("**Why:** Identifies unhelpful thinking patterns that therapy can address")
        st.markdown("---")
        
        # STEP 4: Emotion Detection (GoEmotions)
        st.markdown("#### 😊 **Step 4: Emotion Detection using GoEmotions (28 emotions)**")
        st.markdown("**Model:** SamLowe/roberta-base-go_emotions (RoBERTa trained on 58k Reddit comments)")
        st.markdown("**How it works:** Transformer model analyzes context for 28 fine-grained emotions")
        
        col1, col2 = st.columns(2)
        with col1:
            emotion = analysis.get('primary_emotion', 'neutral')
            emotions_list = analysis.get('emotions', [])
            if emotions_list and isinstance(emotions_list[0], dict):
                top_emotion = emotions_list[0]
                confidence = top_emotion.get('confidence', 0.0)
            else:
                confidence = 0.0
            
            color = get_emotion_color(emotion)
            st.markdown(
                f'<div style="background-color: {color}; padding: 15px; border-radius: 10px; text-align: center;">'
                f'<h3 style="color: white; margin: 0;">PRIMARY: {emotion.upper()}</h3>'
                f'<p style="color: white; margin: 5px 0;">Confidence: {confidence:.1%}</p>'
                f'</div>',
                unsafe_allow_html=True
            )
            
            intensity = analysis.get('emotion_intensity', 'medium')
            st.markdown(f"**Intensity (VADER):** {intensity}")
            
        with col2:
            if emotions_list and len(emotions_list) > 1:
                st.markdown("**Top 5 Detected Emotions:**")
                for i, emo in enumerate(emotions_list[:5], 1):
                    if isinstance(emo, dict):
                        name = emo.get('emotion', 'unknown')
                        conf = emo.get('confidence', 0.0)
                        bar_width = int(conf * 100)
                        st.markdown(
                            f"{i}. **{name}**: "
                            f'<div style="background: linear-gradient(90deg, #1f77b4 {bar_width}%, #f0f0f0 {bar_width}%); '
                            f'padding: 5px; border-radius: 5px; margin: 5px 0;">{conf:.2%}</div>',
                            unsafe_allow_html=True
                        )
        
        st.markdown("**Why:** 28 emotions (vs traditional 6) capture nuanced mental states")
        st.markdown("---")
        
        # STEP 5: Sentiment Analysis (RoBERTa)
        st.markdown("#### 💭 **Step 5: Sentiment Analysis using RoBERTa**")
        st.markdown("**Model:** cardiffnlp/twitter-roberta-base-sentiment-latest")
        st.markdown("**How it works:** Contextual transformer trained on social media for positive/negative/neutral classification")
        
        sentiment = analysis.get('sentiment', 'NEUTRAL')
        sent_conf = analysis.get('sentiment_confidence', 0.5)
        
        col1, col2 = st.columns(2)
        with col1:
            if sentiment == 'POSITIVE':
                color = '#4CAF50'
                icon = '😊'
            elif sentiment == 'NEGATIVE':
                color = '#F44336'
                icon = '😔'
            else:
                color = '#9E9E9E'
                icon = '😐'
            
            st.markdown(
                f'<div style="background-color: {color}; padding: 15px; border-radius: 10px; text-align: center;">'
                f'<h3 style="color: white; margin: 0;">{icon} {sentiment}</h3>'
                f'<p style="color: white; margin: 5px 0;">Confidence: {sent_conf:.1%}</p>'
                f'</div>',
                unsafe_allow_html=True
            )
        with col2:
            vader_scores = analysis.get('vader_scores', {})
            if vader_scores:
                st.markdown("**VADER Intensity Breakdown:**")
                st.write(f"• Positive: {vader_scores.get('pos', 0):.2f}")
                st.write(f"• Negative: {vader_scores.get('neg', 0):.2f}")
                st.write(f"• Neutral: {vader_scores.get('neu', 0):.2f}")
                st.write(f"• Compound: {vader_scores.get('compound', 0):.2f}")
        
        st.markdown("**Why:** Contextual understanding catches sentiment that keyword methods miss")
        st.markdown("---")
        
        # STEP 6: Intent Classification (Zero-shot BART)
        st.markdown("#### 🎯 **Step 6: Intent Classification (Zero-Shot Learning)**")
        st.markdown("**Model:** facebook/bart-large-mnli (Zero-shot classifier)")
        st.markdown("**How it works:** No hardcoded examples! Semantic similarity matching against intent descriptions")
        
        intent = analysis.get('intent', 'GENERAL_CONVERSATION')
        intent_conf = analysis.get('intent_confidence', 0.0)
        
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(
                f'<div style="background-color: #1f77b4; padding: 15px; border-radius: 10px; text-align: center;">'
                f'<h3 style="color: white; margin: 0;">🎯 {intent}</h3>'
                f'<p style="color: white; margin: 5px 0;">Confidence: {intent_conf:.1%}</p>'
                f'</div>',
                unsafe_allow_html=True
            )
        with col2:
            intent_scores = analysis.get('intent_scores', {})
            if intent_scores:
                st.markdown("**All Intent Probabilities:**")
                for intent_name, score in sorted(intent_scores.items(), key=lambda x: x[1], reverse=True):
                    bar_width = int(score * 100)
                    st.markdown(
                        f"• **{intent_name}**: "
                        f'<div style="background: linear-gradient(90deg, #2196F3 {bar_width}%, #f0f0f0 {bar_width}%); '
                        f'padding: 5px; border-radius: 5px; margin: 5px 0;">{score:.2%}</div>',
                        unsafe_allow_html=True
                    )
        
        st.markdown("**Why:** Zero-shot = handles any intent without retraining, no hardcoded rules")
        st.markdown("---")
        
        # STEP 7: Sarcasm Detection (T5)
        st.markdown("#### 😏 **Step 7: Sarcasm Detection using T5**")
        st.markdown("**Model:** mrm8488/t5-base-finetuned-sarcasm-twitter")
        st.markdown("**How it works:** T5 sequence-to-sequence model trained on Twitter sarcasm dataset")
        
        sarcasm = analysis.get('sarcasm', {})
        is_sarcastic = sarcasm.get('is_sarcastic', False)
        sarcasm_conf = sarcasm.get('confidence', 0.0)
        
        if is_sarcastic:
            st.markdown(
                f'<div style="background-color: #FF9800; padding: 15px; border-radius: 10px; text-align: center;">'
                f'<h3 style="color: white; margin: 0;">⚠️ SARCASM DETECTED</h3>'
                f'<p style="color: white; margin: 5px 0;">Confidence: {sarcasm_conf:.1%}</p>'
                f'</div>',
                unsafe_allow_html=True
            )
            st.info("💡 User may be masking true feelings with sarcasm")
        else:
            st.success(f"✓ No sarcasm detected (confidence: {(1-sarcasm_conf):.1%})")
        
        st.markdown("**Why:** Sarcasm reverses sentiment - critical for understanding true emotions")
        st.markdown("---")
        
        # STEP 8: Risk Assessment
        st.markdown("#### ⚠️ **Step 8: Risk Assessment & Final Decision**")
        st.markdown("**What happens:** Combines all signals for overall mental health risk level")
        
        risk_level = analysis.get('risk_level', 'low')
        if risk_level == 'high':
            color = '#F44336'
            icon = '🔴'
        elif risk_level == 'medium':
            color = '#FF9800'
            icon = '🟡'
        else:
            color = '#4CAF50'
            icon = '🟢'
        
        st.markdown(
            f'<div style="background-color: {color}; padding: 15px; border-radius: 10px; text-align: center;">'
            f'<h3 style="color: white; margin: 0;">{icon} RISK LEVEL: {risk_level.upper()}</h3>'
            f'</div>',
            unsafe_allow_html=True
        )
        
        # Risk factors
        st.markdown("**Risk Factors Considered:**")
        col1, col2 = st.columns(2)
        with col1:
            st.write(f"• Intent: {intent}")
            st.write(f"• Primary Emotion: {emotion}")
            st.write(f"• Sentiment: {sentiment}")
        with col2:
            st.write(f"• Cognitive Distortions: {cog.get('count', 0)}")
            st.write(f"• Self-Focus: {ling.get('self_focus_score', 0):.1f}%")
            st.write(f"• Sarcasm: {'Yes' if is_sarcastic else 'No'}")
        
        st.markdown("**Why:** Holistic assessment prevents missing warning signs")
        
        st.markdown("---")
        st.success("✅ **Workflow Complete!** All 8 steps executed to generate transparent, explainable analysis")

def process_message(user_input):
    """Process user message through all agents"""
    try:
        # Agent 1: Analyze
        with st.spinner("🔍 Analyzing emotions and intent..."):
            analysis = st.session_state.agent1.analyze(user_input)
        
        # Check for inappropriate content
        if analysis.get('intent') == 'INAPPROPRIATE':
            response = """I appreciate you reaching out, but I'm designed to provide mental health and emotional support. I'm not able to engage with sexual or inappropriate content.

If you're experiencing concerns related to relationships, intimacy, or sexual health, I'd recommend speaking with:
- A licensed therapist or counselor
- A healthcare professional
- A relationship counselor

Is there something else related to your mental health or emotions that I can help you with today?"""
            return response, analysis
        
        # Check for crisis
        if analysis.get('intent') == 'CRISIS':
            st.markdown(
                '<div class="crisis-warning">'
                '⚠️ CRISIS DETECTED - Providing immediate support resources'
                '</div>',
                unsafe_allow_html=True
            )
            response = st.session_state.agent3.generate_crisis_response(
                user_input=user_input,
                analysis=analysis
            )
            return response, analysis
        
        # Agent 2: Retrieve knowledge
        with st.spinner("📚 Retrieving relevant knowledge..."):
            rag_context = st.session_state.agent2.retrieve(user_input, analysis)
        
        # Get conversation history
        history = st.session_state.memory.get_conversation_history(
            st.session_state.user_id, 
            limit=5
        )
        
        # Agent 3: Generate response
        with st.spinner("🤖 Generating therapeutic response..."):
            response = st.session_state.agent3.generate(
                user_input=user_input,
                analysis=analysis,
                rag_context=rag_context,
                conversation_history=history
            )
        
        # Save to memory
        st.session_state.memory.save_conversation(
            st.session_state.user_id,
            user_input,
            response,
            analysis,
            rag_context
        )
        
        st.session_state.conversation_count += 1
        
        return response, analysis
        
    except Exception as e:
        st.error(f"Error processing message: {e}")
        return "I apologize, but I encountered an error. Please try again.", {}

def main():
    """Main application"""
    
    # Initialize
    initialize_session_state()
    
    # Header
    st.markdown('<div class="main-header">🧠 TherapyBot SLP</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Your AI-powered mental health companion with advanced NLP</div>',
        unsafe_allow_html=True
    )
    
    # Sidebar
    with st.sidebar:
        st.header("💡 About")
        st.info(
            """
            **TherapyBot SLP** uses advanced AI to provide empathetic, 
            context-aware therapeutic support.
            
            **Features:**
            - 🎭 Multi-emotion detection (11 emotions)
            - 🎯 Intent classification
            - 😏 Sarcasm detection
            - 📚 Knowledge-based responses (2,612 documents)
            - 🧠 Conversation memory
            - ⚡ Powered by Groq Llama 3.3 70B
            """
        )
        
        st.header("📊 Session Info")
        st.metric("User ID", st.session_state.user_id)
        st.metric("Messages", st.session_state.conversation_count)
        
        st.header("⚙️ Settings")
        st.session_state.show_analysis = st.checkbox(
            "Show detailed analysis",
            value=True,
            help="Display emotion and intent analysis for each message"
        )
        
        if st.button("🗑️ Clear Conversation", use_container_width=True):
            st.session_state.messages = []
            st.session_state.conversation_count = 0
            st.rerun()
        
        st.markdown("---")
        st.caption("Built with ❤️ using Streamlit")
    
    # Initialize agents
    initialize_agents()
    
    # Main chat area
    st.markdown("### 💬 Conversation")
    
    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            
            # Show analysis for user messages
            if message["role"] == "user" and st.session_state.show_analysis:
                if "analysis" in message:
                    display_thinking_process(message["analysis"])
                    display_explanation(message["analysis"])
                    display_analysis(message["analysis"])
    
    # Chat input
    if prompt := st.chat_input("Share what's on your mind..."):
        # Add user message
        st.session_state.messages.append({
            "role": "user",
            "content": prompt,
            "timestamp": datetime.now()
        })
        
        # Display user message
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Process and get response
        response, analysis = process_message(prompt)
        
        # Update user message with analysis
        st.session_state.messages[-1]["analysis"] = analysis
        
        # Display AI thinking process and analysis
        if st.session_state.show_analysis:
            with st.chat_message("user"):
                # Show thinking process first (most transparent)
                display_thinking_process(analysis)
                # Then show explanation
                display_explanation(analysis)
                # Finally show detailed metrics
                display_analysis(analysis)
        
        # Add and display bot response
        st.session_state.messages.append({
            "role": "assistant",
            "content": response,
            "timestamp": datetime.now()
        })
        
        with st.chat_message("assistant"):
            st.markdown(response)
        
        # Rerun to update the interface
        st.rerun()

if __name__ == "__main__":
    main()
