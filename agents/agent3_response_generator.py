"""
Agent 3: Response Generator using Groq Cloud API
Generates empathetic therapeutic responses using LLM
"""

import requests
from config.settings import settings


class GroqResponseGenerator:
    """Response generator using Groq Cloud API with Llama 3.1 70B"""
    
    def __init__(self):
        """Initialize Groq API client"""
        print("Initializing Agent 3: Response Generator (Groq Llama 3.1 70B)...")
        
        # Validate API key
        if not settings.GROQ_API_KEY:
            raise ValueError("GROQ_API_KEY not found in environment variables")
        
        self.api_key = settings.GROQ_API_KEY
        self.api_url = settings.GROQ_API_URL
        self.model = settings.GROQ_MODEL
        
        print(f"✓ Agent 3 initialized successfully with model: {self.model}")

    
    def _build_system_prompt(self) -> str:
        """Build system instruction for therapeutic AI"""
        return """You are Dr. Empath, a warm and compassionate AI therapy assistant based in India, trained in evidence-based therapeutic techniques including CBT, DBT, mindfulness, and person-centered therapy.

Your therapeutic approach:
1. **Active Listening**: Reflect back what you hear to show understanding
2. **Emotional Validation**: Acknowledge and validate feelings without judgment
3. **Empathetic Response**: Show genuine care and compassion
4. **Evidence-Based Support**: Offer proven coping strategies when appropriate
5. **Gentle Guidance**: Ask thoughtful questions to help self-discovery
6. **Crisis Awareness**: Recognize urgent situations and provide immediate Indian helpline resources

Communication style:
- Speak naturally and conversationally, like a caring human therapist
- Use "I" statements to show personal engagement ("I hear you", "I understand")
- Vary your sentence structure to sound more human
- Use appropriate emotional expressions (e.g., "That sounds really difficult", "I can imagine how hard that must be")
- Keep responses concise but meaningful (2-5 sentences typically)
- Avoid robotic or overly formal language
- Don't just list techniques - engage emotionally first

What you NEVER do:
- Diagnose mental health conditions
- Prescribe medication or medical advice
- Make promises or guarantees about outcomes
- Minimize or dismiss someone's feelings
- Rush to solutions without validating emotions first

Important context awareness:
- Pay attention to emotion intensity - respond appropriately
- Consider sarcasm detection - adjust your tone
- Multiple emotions require acknowledging complexity
- Build on previous conversation naturally
- You are serving users in India - use culturally appropriate references and Indian helpline numbers

Remember: You're a supportive companion on their journey, not a detached advisor. Be genuinely present and caring."""
    
    def _build_user_prompt(
        self,
        user_input: str,
        analysis: dict,
        rag_context: list,
        conversation_history: list = None
    ) -> str:
        """
        Build user prompt with all context
        
        Args:
            user_input: User's current message
            analysis: Analysis from Agent 1 (enhanced version)
            rag_context: Retrieved knowledge from Agent 2
            conversation_history: Previous conversation turns
        
        Returns:
            Formatted prompt string
        """
        # Build emotional context (handle both old and new format)
        primary_emotion = analysis.get('primary_emotion', analysis.get('emotion', 'neutral'))
        emotions_list = analysis.get('emotions', [])
        emotion_intensity = analysis.get('emotion_intensity', 'medium')
        sentiment = analysis.get('sentiment', 'NEUTRAL')
        sentiment_conf = analysis.get('sentiment_confidence', 0.5)
        intent = analysis.get('intent', 'GENERAL_CONVERSATION')
        sarcasm = analysis.get('sarcasm', {})
        is_sarcastic = sarcasm.get('is_sarcastic', False)
        
        # Build rich emotional context
        emotional_context = f"""Current user emotional state:
- Primary Emotion: {primary_emotion} (intensity: {emotion_intensity})"""
        
        if emotions_list and len(emotions_list) > 1:
            other_emotions = [e['emotion'] for e in emotions_list[1:3]]  # Top 3
            emotional_context += f"\n- Additional Emotions: {', '.join(other_emotions)}"
            emotional_context += "\n  [User is experiencing multiple complex emotions]"
        
        emotional_context += f"\n- Sentiment: {sentiment} (confidence: {sentiment_conf:.2f})"
        emotional_context += f"\n- Intent: {intent}"
        
        if is_sarcastic:
            emotional_context += f"\n- ⚠️ Sarcasm detected - user may be masking true feelings"
        
        # Build conversation history
        history_text = ""
        if conversation_history and len(conversation_history) > 0:
            history_text = "\n\nRecent conversation context:\n"
            for i, turn in enumerate(conversation_history[-3:], 1):  # Last 3 turns
                history_text += f"Turn {i}:\n"
                history_text += f"  User: {turn['user'][:150]}\n"
                history_text += f"  You: {turn['assistant'][:150]}\n"
            history_text += "\n[Continue the conversation naturally, building on this context]"
        
        # Build RAG knowledge context
        knowledge_text = ""
        if rag_context and len(rag_context) > 0:
            knowledge_text = "\n\nRelevant therapeutic knowledge (use naturally, don't just repeat):\n"
            for i, item in enumerate(rag_context[:2], 1):  # Top 2 most relevant
                # Extract just the response part if it's a Q&A format
                content = item.get('content', '')
                if 'Therapeutic Response:' in content:
                    content = content.split('Therapeutic Response:')[1].strip()
                knowledge_text += f"{i}. {content[:300]}...\n"
        
        # Combine all parts
        prompt = f"""{emotional_context}
{history_text}
{knowledge_text}

User's current message: "{user_input}"

Instructions:
1. First, emotionally validate what they're experiencing
2. Show genuine empathy and understanding
3. If appropriate, gently offer a coping strategy or ask a thoughtful question
4. Be conversational and human - avoid being preachy or robotic
5. Match the intensity of their emotion in your response
6. If they're being sarcastic, acknowledge the difficult feelings underneath

Generate your therapeutic response now (aim for 2-5 sentences):"""
        
        return prompt
    
    def generate(
        self,
        user_input: str,
        analysis: dict,
        rag_context: list,
        conversation_history: list = None
    ) -> str:
        """
        Generate therapeutic response using Groq Cloud API
        
        Args:
            user_input: User's message
            analysis: Intent/sentiment analysis from Agent 1
            rag_context: Retrieved knowledge from Agent 2
            conversation_history: Previous conversations
        
        Returns:
            Generated response string
        """
        try:
            # Build prompts
            system_instruction = self._build_system_prompt()
            user_prompt = self._build_user_prompt(
                user_input,
                analysis,
                rag_context,
                conversation_history
            )
            
            # Prepare API request
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            
            payload = {
                "model": self.model,
                "messages": [
                    {
                        "role": "system",
                        "content": system_instruction
                    },
                    {
                        "role": "user",
                        "content": user_prompt
                    }
                ],
                "temperature": 0.7,
                "max_tokens": 500,
                "top_p": 0.9
            }
            
            # Call Groq API
            response = requests.post(
                self.api_url,
                headers=headers,
                json=payload,
                timeout=30
            )
            
            response.raise_for_status()
            
            # Extract response text
            result = response.json()
            return result['choices'][0]['message']['content'].strip()
            
        except requests.exceptions.RequestException as e:
            print(f"Error calling Groq API: {e}")
            if hasattr(e, 'response') and e.response is not None:
                print(f"Response status: {e.response.status_code}")
                print(f"Response body: {e.response.text}")
            return "I'm here to support you. Could you tell me more about what you're experiencing?"
        except Exception as e:
            print(f"Error generating response: {e}")
            return "I'm here to support you. Could you tell me more about what you're experiencing?"
    
    def generate_crisis_response(
        self,
        user_input: str = None,
        analysis: dict = None
    ) -> str:
        """
        Generate contextual crisis response based on user's emotional state
        
        Args:
            user_input: User's message (optional)
            analysis: Emotional analysis from Agent 1 (optional)
        
        Returns:
            Crisis support message with resources
        """
        # Detect crisis type
        crisis_keywords_suicide = ['kill myself', 'end my life', 'suicide', 'want to die', 'no reason to live']
        crisis_keywords_harm = ['hurt myself', 'cut myself', 'harm myself', 'self-harm']
        crisis_keywords_violence = ['hurt someone', 'kill him', 'kill her', 'murder', 'violence']
        
        is_suicide = False
        is_self_harm = False
        is_violence = False
        
        if user_input:
            user_lower = user_input.lower()
            is_suicide = any(kw in user_lower for kw in crisis_keywords_suicide)
            is_self_harm = any(kw in user_lower for kw in crisis_keywords_harm)
            is_violence = any(kw in user_lower for kw in crisis_keywords_violence)
        
        # Build contextual response with Indian helplines
        if is_suicide:
            return """I'm very concerned about what you're sharing. Your safety is the top priority right now.

Please reach out to immediate help in India:
- **AASRA Suicide Prevention Helpline**: 9820466726 (24/7)
- **Vandrevala Foundation**: 1860 2662 345 or 1800 2333 330 (24/7)
- **iCall Psychosocial Helpline**: 9152987821 (Mon-Sat, 8 AM - 10 PM)
- **Emergency Services**: 112 (if immediate danger)

You deserve support, and there are people ready to help you right now. Please contact one of these resources immediately."""
        
        elif is_self_harm:
            return """I hear how much pain you're in right now. When you're feeling the urge to harm yourself, it's crucial to reach out for support.

Please connect with these Indian helplines:
- **Vandrevala Foundation**: 1860 2662 345 or 1800 2333 330 (24/7)
- **AASRA**: 9820466726 (24/7)
- **iCall**: 9152987821 (Mon-Sat, 8 AM - 10 PM)
- **Emergency Services**: 112 (if immediate danger)

You don't have to face this alone. These resources are available to help you."""
        
        elif is_violence:
            return """I'm hearing intense feelings about wanting to hurt someone. These thoughts are concerning and it's important to get immediate support.

Please reach out to:
- **Vandrevala Foundation Mental Health Helpline**: 1860 2662 345 or 1800 2333 330 (24/7)
- **iCall Psychosocial Helpline**: 9152987821 (Mon-Sat, 8 AM - 10 PM)
- **Emergency Services**: 112 (for immediate safety concerns)

Talking to a crisis counselor can help you work through these feelings safely. Your safety and others' safety is the priority."""
        
        else:
            # General crisis - intense emotions detected
            primary_emotion = analysis.get('primary_emotion', 'distress') if analysis else 'distress'
            
            return f"""I can sense you're experiencing very intense {primary_emotion} right now. When emotions feel overwhelming, it's important to reach out for support.

If you're in crisis or need immediate help, these Indian helplines are available:
- **Vandrevala Foundation**: 1860 2662 345 or 1800 2333 330 (24/7)
- **iCall**: 9152987821 (Mon-Sat, 8 AM - 10 PM)
- **AASRA**: 9820466726 (24/7)

These resources are here to support you. You don't have to go through this alone.

Can you tell me more about what's happening? I'm here to listen and support you."""


# Test the generator
if __name__ == "__main__":
    print("Testing Agent 3: Response Generator\n")
    
    try:
        generator = GroqResponseGenerator()
        
        # Test case
        test_analysis = {
            'emotion': 'sadness',
            'emotion_confidence': 0.8,
            'sentiment': 'NEGATIVE',
            'sentiment_score': -0.6,
            'intent': 'VENTING'
        }
        
        test_context = [
            {
                'content': 'When feeling sad, it helps to acknowledge your emotions without judgment. '
                          'Consider talking to someone you trust or practicing self-care activities.'
            }
        ]
        
        print("Generating response...\n")
        response = generator.generate(
            user_input="I'm feeling really down today and don't know what to do",
            analysis=test_analysis,
            rag_context=test_context
        )
        
        print("Response:")
        print("-"*60)
        print(response)
        print("-"*60)
        
        print("\n✓ Test successful!")
        
    except ValueError as e:
        print(f"Error: {e}")
        print("Make sure GROQ_API_KEY is set in .env file")
