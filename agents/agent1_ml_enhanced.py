"""
Agent 1 ML-Enhanced: Advanced NLP with Modern ML Techniques
- Zero-shot intent classification (no hardcoded examples)
- 28-emotion detection (GoEmotions)
- ML-based sarcasm detection
- Novel: Linguistic feature extraction (LIWC-style)
- Novel: Cognitive distortion detection
- Novel: Psychological pattern analysis
- Comprehensive NLP preprocessing pipeline
"""

from transformers import pipeline
from sentence_transformers import SentenceTransformer
import spacy
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob
import numpy as np
from datetime import datetime
from collections import Counter
import re
import warnings
warnings.filterwarnings('ignore')


class MLEnhancedIntentSentimentAgent:
    """
    Next-generation Agent 1 with ML-first approach and novel NLP techniques
    """
    
    def __init__(self):
        print("\n" + "="*70)
        print("Initializing ML-Enhanced Agent 1")
        print("="*70)
        
        # 1. Multi-emotion detector (28 emotions)
        print("\n[1/7] Loading emotion detector (28 emotions)...")
        try:
            self.emotion_classifier = pipeline(
                "text-classification",
                model="SamLowe/roberta-base-go_emotions",
                top_k=None,
                device=-1
            )
            print("  ✓ GoEmotions loaded (28 emotions)")
        except Exception as e:
            print(f"  ⚠ Fallback to 7 emotions: {e}")
            self.emotion_classifier = pipeline(
                "text-classification",
                model="j-hartmann/emotion-english-distilroberta-base",
                top_k=None,
                device=-1
            )
        
        # 2. Zero-shot intent classifier (no hardcoding!)
        print("\n[2/7] Loading zero-shot intent classifier...")
        try:
            self.intent_classifier = pipeline(
                "zero-shot-classification",
                model="facebook/bart-large-mnli",
                device=-1
            )
            # Intent descriptions (semantic, not examples!)
            self.intent_labels = [
                "crisis or suicidal thoughts",
                "seeking advice or help",
                "venting or expressing emotions",
                "showing gratitude or appreciation",
                "general conversation or greeting",
                "asking questions about therapy",
                "sharing progress or improvement",
                "expressing frustration or anger"
            ]
            print("  ✓ Zero-shot classifier loaded (BART)")
        except Exception as e:
            print(f"  ⚠ Could not load zero-shot classifier: {e}")
            self.intent_classifier = None
        
        # 3. Sarcasm detector (ML-based)
        print("\n[3/7] Loading sarcasm detector...")
        try:
            self.sarcasm_detector = pipeline(
                "text-classification",
                model="mrm8488/t5-base-finetuned-sarcasm-twitter",
                device=-1
            )
            print("  ✓ Sarcasm detector loaded (T5)")
        except Exception as e:
            print(f"  ⚠ Could not load sarcasm detector: {e}")
            self.sarcasm_detector = None
        
        # 4. Contextual sentiment analyzer
        print("\n[4/7] Loading sentiment analyzer...")
        try:
            self.sentiment_classifier = pipeline(
                "sentiment-analysis",
                model="cardiffnlp/twitter-roberta-base-sentiment-latest",
                device=-1
            )
            print("  ✓ RoBERTa sentiment loaded")
        except Exception as e:
            print(f"  ⚠ Fallback sentiment: {e}")
            self.sentiment_classifier = None
        
        # 5. VADER for intensity
        print("\n[5/7] Loading VADER...")
        self.vader = SentimentIntensityAnalyzer()
        print("  ✓ VADER loaded")
        
        # 6. SpaCy for NLP preprocessing
        print("\n[6/7] Loading SpaCy NLP pipeline...")
        try:
            self.nlp = spacy.load("en_core_web_sm")
            print("  ✓ SpaCy loaded")
        except:
            print("  ⚠ SpaCy not found")
            self.nlp = None
        
        # 7. Sentence embeddings for semantic analysis
        print("\n[7/7] Loading sentence encoder...")
        try:
            self.sentence_encoder = SentenceTransformer('all-MiniLM-L6-v2')
            print("  ✓ Sentence encoder loaded")
        except Exception as e:
            print(f"  ⚠ Could not load encoder: {e}")
            self.sentence_encoder = None
        
        # Conversation tracking
        self.context_window = []
        self.emotion_history = []
        
        # LIWC-style categories (Linguistic Inquiry and Word Count)
        self._init_linguistic_categories()
        
        # Cognitive distortion patterns
        self._init_cognitive_patterns()
        
        print("\n" + "="*70)
        print("✓ ML-Enhanced Agent 1 Ready!")
        print("="*70 + "\n")
    
    def _init_linguistic_categories(self):
        """Initialize LIWC-style linguistic categories for psychological analysis"""
        self.linguistic_categories = {
            'first_person_singular': ['i', 'me', 'my', 'mine', 'myself'],
            'first_person_plural': ['we', 'us', 'our', 'ours', 'ourselves'],
            'second_person': ['you', 'your', 'yours', 'yourself', 'yourselves'],
            'third_person': ['he', 'she', 'they', 'them', 'their', 'his', 'her', 'him'],
            
            'negative_emotions': ['sad', 'angry', 'hurt', 'pain', 'upset', 'depressed', 
                                 'anxious', 'worried', 'scared', 'afraid', 'terrible'],
            'positive_emotions': ['happy', 'joy', 'love', 'peace', 'grateful', 'excited',
                                 'wonderful', 'amazing', 'great', 'good', 'better'],
            
            'cognitive_processes': ['think', 'know', 'understand', 'believe', 'consider',
                                   'realize', 'remember', 'forget', 'thought', 'idea'],
            
            'temporal_focus_past': ['was', 'were', 'had', 'did', 'ago', 'yesterday',
                                   'before', 'earlier', 'previous', 'used to'],
            'temporal_focus_present': ['am', 'is', 'are', 'now', 'today', 'currently',
                                      'right now', 'at the moment'],
            'temporal_focus_future': ['will', 'going to', 'gonna', 'tomorrow', 'next',
                                     'later', 'future', 'soon', 'eventually'],
            
            'absolutist_words': ['always', 'never', 'nothing', 'everything', 'completely',
                               'totally', 'absolutely', 'everyone', 'nobody', 'all', 'none'],
            
            'tentative_words': ['maybe', 'perhaps', 'possibly', 'might', 'could',
                               'probably', 'somewhat', 'kind of', 'sort of'],
            
            'certainty_words': ['definitely', 'certainly', 'obviously', 'clearly',
                              'surely', 'undoubtedly', 'must', 'have to'],
        }
    
    def _init_cognitive_patterns(self):
        """Initialize cognitive distortion detection patterns (Beck's cognitive therapy)"""
        self.cognitive_distortions = {
            'all_or_nothing': {
                'patterns': [r'\b(always|never|everyone|no one|everything|nothing)\b'],
                'description': 'Black and white thinking'
            },
            'overgeneralization': {
                'patterns': [r'\b(always happens|never works|every time|typical)\b'],
                'description': 'Drawing broad conclusions from single events'
            },
            'catastrophizing': {
                'patterns': [r'\b(disaster|catastrophe|terrible|awful|worst|end of the world)\b'],
                'description': 'Expecting the worst possible outcome'
            },
            'personalization': {
                'patterns': [r'\b(my fault|because of me|i caused|i made|i ruined)\b'],
                'description': 'Taking personal responsibility for external events'
            },
            'mind_reading': {
                'patterns': [r'\b(they think|he thinks|she thinks|they must think|probably think)\b'],
                'description': 'Assuming you know what others are thinking'
            },
            'should_statements': {
                'patterns': [r'\b(should|must|ought to|have to|supposed to)\b'],
                'description': 'Rigid expectations creating guilt or frustration'
            },
            'labeling': {
                'patterns': [r'\bi am (a |an )?(failure|loser|worthless|stupid|idiot)\b'],
                'description': 'Defining self or others with negative labels'
            },
            'emotional_reasoning': {
                'patterns': [r'\bi feel.*(so it must be|therefore|which means)\b'],
                'description': 'Assuming feelings reflect reality'
            }
        }
    
    # ==========================================
    # PREPROCESSING PIPELINE
    # ==========================================
    
    def preprocess_text(self, text: str) -> dict:
        """
        Comprehensive NLP preprocessing pipeline
        Returns preprocessed text and linguistic features
        """
        if not text or not text.strip():
            return {'error': 'Empty input'}
        
        # 1. Basic cleaning
        text_clean = text.strip()
        
        # 2. Spell correction (optional, can be slow)
        # blob = TextBlob(text_clean)
        # text_corrected = str(blob.correct())
        
        # 3. SpaCy processing
        if self.nlp:
            doc = self.nlp(text_clean)
            
            # Extract linguistic features
            tokens = [token.text for token in doc]
            lemmas = [token.lemma_ for token in doc]
            pos_tags = [token.pos_ for token in doc]
            dependencies = [(token.text, token.dep_, token.head.text) for token in doc]
            entities = [(ent.text, ent.label_) for ent in doc.ents]
            
            # Sentence segmentation
            sentences = [sent.text for sent in doc.sents]
            
            return {
                'original': text,
                'cleaned': text_clean,
                'tokens': tokens,
                'lemmas': lemmas,
                'pos_tags': pos_tags,
                'dependencies': dependencies,
                'entities': entities,
                'sentences': sentences,
                'word_count': len(tokens),
                'sentence_count': len(sentences),
                'avg_word_length': np.mean([len(t) for t in tokens]) if tokens else 0
            }
        else:
            # Fallback without SpaCy
            tokens = text_clean.split()
            return {
                'original': text,
                'cleaned': text_clean,
                'tokens': tokens,
                'word_count': len(tokens)
            }
    
    # ==========================================
    # NOVEL FEATURE: LINGUISTIC ANALYSIS
    # ==========================================
    
    def extract_linguistic_features(self, preprocessed: dict) -> dict:
        """
        Extract LIWC-style psychological linguistic features
        Novel technique for mental health assessment
        """
        text_lower = preprocessed['cleaned'].lower()
        tokens = [t.lower() for t in preprocessed.get('tokens', [])]
        word_count = preprocessed.get('word_count', 1)
        
        features = {}
        
        # Calculate category percentages
        for category, words in self.linguistic_categories.items():
            count = sum(1 for token in tokens if token in words)
            percentage = (count / word_count) * 100 if word_count > 0 else 0
            features[category] = {
                'count': count,
                'percentage': round(percentage, 2)
            }
        
        # Psychological insights
        insights = []
        
        # Self-focus analysis (high I/me usage = rumination indicator)
        i_usage = features['first_person_singular']['percentage']
        if i_usage > 10:  # More than 10% is significant
            insights.append({
                'type': 'high_self_focus',
                'severity': 'high' if i_usage > 15 else 'medium',
                'description': f'High self-referential language ({i_usage:.1f}%) suggests internal focus/rumination'
            })
        
        # Absolutist thinking (cognitive distortion)
        absolutist = features['absolutist_words']['percentage']
        if absolutist > 3:
            insights.append({
                'type': 'absolutist_thinking',
                'severity': 'high' if absolutist > 5 else 'medium',
                'description': f'Absolutist language ({absolutist:.1f}%) indicates black-and-white thinking'
            })
        
        # Temporal orientation
        past_focus = features['temporal_focus_past']['percentage']
        future_focus = features['temporal_focus_future']['percentage']
        present_focus = features['temporal_focus_present']['percentage']
        
        if past_focus > future_focus + present_focus:
            insights.append({
                'type': 'past_oriented',
                'severity': 'medium',
                'description': 'Strong past orientation may indicate rumination or unresolved issues'
            })
        
        # Certainty vs uncertainty
        certainty = features['certainty_words']['percentage']
        tentative = features['tentative_words']['percentage']
        
        if tentative > certainty * 2:
            insights.append({
                'type': 'high_uncertainty',
                'severity': 'medium',
                'description': 'Tentative language suggests low confidence or indecision'
            })
        
        return {
            'features': features,
            'insights': insights,
            'self_focus_score': i_usage,
            'absolutist_score': absolutist,
            'temporal_orientation': {
                'past': past_focus,
                'present': present_focus,
                'future': future_focus
            }
        }
    
    # ==========================================
    # NOVEL FEATURE: COGNITIVE DISTORTION DETECTION
    # ==========================================
    
    def detect_cognitive_distortions(self, text: str) -> dict:
        """
        Detect cognitive distortions using pattern matching
        Based on Aaron Beck's cognitive therapy framework
        """
        text_lower = text.lower()
        detected = []
        
        for distortion_type, info in self.cognitive_distortions.items():
            for pattern in info['patterns']:
                if re.search(pattern, text_lower):
                    detected.append({
                        'type': distortion_type,
                        'description': info['description'],
                        'severity': 'high' if distortion_type in ['catastrophizing', 'all_or_nothing'] else 'medium'
                    })
                    break  # One match per distortion type
        
        return {
            'has_distortions': len(detected) > 0,
            'distortions': detected,
            'count': len(detected),
            'severity': 'high' if len(detected) >= 3 else 'medium' if len(detected) >= 1 else 'low'
        }
    
    # ==========================================
    # ML-BASED EMOTION DETECTION
    # ==========================================
    
    def detect_emotions_ml(self, text: str) -> dict:
        """
        ML-based emotion detection with 28 emotions (GoEmotions)
        + VADER for intensity scoring
        """
        if not self.emotion_classifier:
            return {'emotions': [], 'primary': 'neutral'}
        
        try:
            # Get transformer predictions
            results = self.emotion_classifier(text[:512])[0]
            
            # Filter significant emotions (threshold: 0.1)
            emotions = [
                {
                    'emotion': item['label'],
                    'confidence': round(float(item['score']), 3)
                }
                for item in results if item['score'] > 0.1
            ]
            
            # Sort by confidence
            emotions.sort(key=lambda x: x['confidence'], reverse=True)
            
            # Get VADER intensity
            vader_scores = self.vader.polarity_scores(text)
            
            # Determine intensity based on VADER compound score
            compound = vader_scores['compound']
            if abs(compound) > 0.6:
                intensity = 'high'
            elif abs(compound) > 0.3:
                intensity = 'medium'
            else:
                intensity = 'low'
            
            return {
                'emotions': emotions[:5],  # Top 5
                'primary': emotions[0]['emotion'] if emotions else 'neutral',
                'primary_confidence': emotions[0]['confidence'] if emotions else 0.5,
                'intensity': intensity,
                'vader_scores': vader_scores
            }
        
        except Exception as e:
            print(f"Error in emotion detection: {e}")
            return {'emotions': [], 'primary': 'neutral', 'intensity': 'low'}
    
    # ==========================================
    # ZERO-SHOT INTENT CLASSIFICATION
    # ==========================================
    
    def classify_intent_ml(self, text: str) -> dict:
        """
        Zero-shot intent classification (NO HARDCODED EXAMPLES!)
        Uses semantic similarity to intent descriptions
        """
        if not self.intent_classifier:
            return {'intent': 'general_conversation', 'confidence': 0.5}
        
        try:
            result = self.intent_classifier(
                text,
                self.intent_labels,
                multi_label=False
            )
            
            # Map back to short labels
            intent_map = {
                'crisis or suicidal thoughts': 'CRISIS',
                'seeking advice or help': 'SEEKING_ADVICE',
                'venting or expressing emotions': 'VENTING',
                'showing gratitude or appreciation': 'GRATITUDE',
                'general conversation or greeting': 'GENERAL_CONVERSATION',
                'asking questions about therapy': 'ASKING_QUESTION',
                'sharing progress or improvement': 'PROGRESS_UPDATE',
                'expressing frustration or anger': 'FRUSTRATION'
            }
            
            top_label = result['labels'][0]
            top_score = result['scores'][0]
            
            return {
                'intent': intent_map.get(top_label, 'GENERAL_CONVERSATION'),
                'confidence': round(float(top_score), 3),
                'all_intents': [
                    {'intent': intent_map.get(label, label), 'score': round(float(score), 3)}
                    for label, score in zip(result['labels'][:3], result['scores'][:3])
                ]
            }
        
        except Exception as e:
            print(f"Error in intent classification: {e}")
            return {'intent': 'GENERAL_CONVERSATION', 'confidence': 0.5}
    
    # ==========================================
    # ML-BASED SARCASM DETECTION
    # ==========================================
    
    def detect_sarcasm_ml(self, text: str) -> dict:
        """
        ML-based sarcasm detection (NO HARDCODED PHRASES!)
        """
        if not self.sarcasm_detector:
            return {'is_sarcastic': False, 'confidence': 0.0}
        
        try:
            result = self.sarcasm_detector(text)[0]
            is_sarcastic = result['label'].lower() in ['sarcasm', 'sarcastic', 'label_1']
            confidence = float(result['score'])
            
            return {
                'is_sarcastic': is_sarcastic,
                'confidence': round(confidence, 3)
            }
        
        except Exception as e:
            print(f"Error in sarcasm detection: {e}")
            return {'is_sarcastic': False, 'confidence': 0.0}
    
    # ==========================================
    # CONTEXTUAL SENTIMENT ANALYSIS
    # ==========================================
    
    def analyze_sentiment_ml(self, text: str) -> dict:
        """
        Contextual sentiment analysis with RoBERTa
        """
        if not self.sentiment_classifier:
            vader_scores = self.vader.polarity_scores(text)
            compound = vader_scores['compound']
            if compound >= 0.05:
                return {'sentiment': 'POSITIVE', 'confidence': abs(compound)}
            elif compound <= -0.05:
                return {'sentiment': 'NEGATIVE', 'confidence': abs(compound)}
            else:
                return {'sentiment': 'NEUTRAL', 'confidence': 0.5}
        
        try:
            result = self.sentiment_classifier(text[:512])[0]
            
            # Map labels
            label_map = {
                'positive': 'POSITIVE',
                'negative': 'NEGATIVE',
                'neutral': 'NEUTRAL',
                'LABEL_0': 'NEGATIVE',
                'LABEL_1': 'NEUTRAL',
                'LABEL_2': 'POSITIVE'
            }
            
            sentiment = label_map.get(result['label'], 'NEUTRAL')
            confidence = float(result['score'])
            
            return {
                'sentiment': sentiment,
                'confidence': round(confidence, 3)
            }
        
        except Exception as e:
            print(f"Error in sentiment analysis: {e}")
            return {'sentiment': 'NEUTRAL', 'confidence': 0.5}
    
    # ==========================================
    # EXPLAINABILITY & TRANSPARENCY
    # ==========================================
    
    def generate_explanation(self, analysis: dict) -> dict:
        """
        Generate human-readable explanations for AI decisions
        Shows WHY emotions were detected, HOW patterns were identified
        """
        explanations = {
            'emotion_reasoning': [],
            'sentiment_reasoning': [],
            'intent_reasoning': [],
            'sarcasm_reasoning': [],
            'linguistic_reasoning': [],
            'cognitive_reasoning': [],
            'overall_assessment': ''
        }
        
        # Emotion reasoning
        if analysis.get('emotions'):
            primary = analysis['emotions'][0]
            explanations['emotion_reasoning'].append(
                f"Primary emotion '{primary['emotion']}' detected with {primary['confidence']:.1%} confidence"
            )
            
            if len(analysis['emotions']) > 1:
                other_emotions = ', '.join([e['emotion'] for e in analysis['emotions'][1:3]])
                explanations['emotion_reasoning'].append(
                    f"Also detecting: {other_emotions} (showing emotional complexity)"
                )
            
            # Explain intensity
            intensity = analysis.get('emotion_intensity', 'medium')
            vader = analysis.get('emotions', {})
            explanations['emotion_reasoning'].append(
                f"Emotional intensity assessed as '{intensity}' based on language strength and VADER scoring"
            )
        
        # Sentiment reasoning
        sentiment = analysis.get('sentiment', 'NEUTRAL')
        sent_conf = analysis.get('sentiment_confidence', 0)
        explanations['sentiment_reasoning'].append(
            f"Overall sentiment: {sentiment} (confidence: {sent_conf:.1%})"
        )
        explanations['sentiment_reasoning'].append(
            "Analyzed using contextual RoBERTa model trained on social media text"
        )
        
        # Intent reasoning
        intent = analysis.get('intent', 'GENERAL_CONVERSATION')
        intent_conf = analysis.get('intent_confidence', 0)
        explanations['intent_reasoning'].append(
            f"Detected intent: {intent} (confidence: {intent_conf:.1%})"
        )
        
        if analysis.get('intent_alternatives'):
            alt = analysis['intent_alternatives'][1] if len(analysis['intent_alternatives']) > 1 else None
            if alt:
                explanations['intent_reasoning'].append(
                    f"Alternative possibility: {alt['intent']} ({alt['score']:.1%})"
                )
        
        explanations['intent_reasoning'].append(
            "Using zero-shot classification - no hardcoded examples, purely semantic understanding"
        )
        
        # Sarcasm reasoning
        sarcasm = analysis.get('sarcasm', {})
        if sarcasm.get('is_sarcastic'):
            explanations['sarcasm_reasoning'].append(
                f"⚠️ Sarcasm detected ({sarcasm['confidence']:.1%} confidence)"
            )
            explanations['sarcasm_reasoning'].append(
                "This suggests the user may be masking their true feelings with humor"
            )
        else:
            explanations['sarcasm_reasoning'].append(
                "No sarcasm detected - communication appears straightforward"
            )
        
        # Linguistic reasoning
        ling = analysis.get('linguistic_features', {})
        if ling.get('insights'):
            explanations['linguistic_reasoning'].append(
                "Psychological language patterns detected:"
            )
            for insight in ling['insights'][:3]:  # Top 3
                explanations['linguistic_reasoning'].append(
                    f"  • {insight['description']}"
                )
            
            # Add scores
            if ling.get('self_focus_score', 0) > 0:
                explanations['linguistic_reasoning'].append(
                    f"Self-focus score: {ling['self_focus_score']:.1f}% (pronouns like 'I', 'me', 'my')"
                )
            
            if ling.get('absolutist_score', 0) > 0:
                explanations['linguistic_reasoning'].append(
                    f"Absolutist language: {ling['absolutist_score']:.1f}% (words like 'always', 'never')"
                )
        
        # Cognitive distortion reasoning
        cog = analysis.get('cognitive_distortions', {})
        if cog.get('has_distortions'):
            explanations['cognitive_reasoning'].append(
                f"Detected {cog['count']} cognitive distortion pattern(s):"
            )
            for dist in cog['distortions'][:3]:  # Top 3
                explanations['cognitive_reasoning'].append(
                    f"  • {dist['type'].replace('_', ' ').title()}: {dist['description']}"
                )
            explanations['cognitive_reasoning'].append(
                "These are thinking patterns that may benefit from gentle therapeutic reframing"
            )
        
        # Overall assessment
        risk_level = 'low'
        if intent == 'CRISIS':
            risk_level = 'high'
            explanations['overall_assessment'] = "🚨 CRISIS SITUATION: Immediate support needed. User expressing thoughts of self-harm or suicide."
        elif cog.get('count', 0) >= 3:
            risk_level = 'medium'
            explanations['overall_assessment'] = "⚠️ MODERATE CONCERN: Multiple cognitive distortions detected. User may benefit from supportive intervention."
        elif ling.get('self_focus_score', 0) > 15:
            risk_level = 'medium'
            explanations['overall_assessment'] = "⚠️ ELEVATED RUMINATION: High self-focus suggests user is stuck in negative thought patterns."
        elif sentiment == 'NEGATIVE' and sent_conf > 0.8:
            risk_level = 'medium'
            explanations['overall_assessment'] = "ℹ️ EMOTIONAL DISTRESS: User experiencing significant negative emotions. Supportive response recommended."
        else:
            explanations['overall_assessment'] = "✓ STANDARD CONVERSATION: No immediate concerns. User engaging in typical emotional expression."
        
        explanations['risk_level'] = risk_level
        
        return explanations
    
    # ==========================================
    # MAIN ANALYSIS FUNCTION
    # ==========================================
    
    def analyze(self, user_text: str) -> dict:
        """
        Complete ML-based analysis with novel NLP techniques
        + Explainability for transparency
        """
        if not user_text or not user_text.strip():
            return {'error': 'Empty input'}
        
        # Check inappropriate content (minimal hardcoding, can be replaced with classifier)
        inappropriate_keywords = ['horny', 'sex', 'fuck', 'sexual', 'nude', 'porn']
        if any(kw in user_text.lower() for kw in inappropriate_keywords):
            return {
                'text': user_text,
                'intent': 'INAPPROPRIATE',
                'is_inappropriate': True,
                'explanation': {
                    'overall_assessment': '⚠️ INAPPROPRIATE CONTENT: This falls outside therapeutic boundaries.'
                }
            }
        
        # Step 1: Preprocessing
        preprocessed = self.preprocess_text(user_text)
        
        # Step 2: Linguistic feature extraction (NOVEL)
        linguistic_features = self.extract_linguistic_features(preprocessed)
        
        # Step 3: Cognitive distortion detection (NOVEL)
        cognitive_distortions = self.detect_cognitive_distortions(user_text)
        
        # Step 4: ML-based emotion detection
        emotions = self.detect_emotions_ml(user_text)
        
        # Step 5: ML-based sentiment analysis
        sentiment = self.analyze_sentiment_ml(user_text)
        
        # Step 6: Zero-shot intent classification
        intent = self.classify_intent_ml(user_text)
        
        # Step 7: ML-based sarcasm detection
        sarcasm = self.detect_sarcasm_ml(user_text)
        
        # Compile comprehensive analysis
        analysis = {
            'text': user_text,
            'preprocessed': preprocessed,
            
            # Emotions
            'emotions': emotions['emotions'],
            'primary_emotion': emotions['primary'],
            'emotion_intensity': emotions['intensity'],
            'emotion_confidence': emotions['primary_confidence'],
            
            # Sentiment
            'sentiment': sentiment['sentiment'],
            'sentiment_confidence': sentiment['confidence'],
            
            # Intent
            'intent': intent['intent'],
            'intent_confidence': intent['confidence'],
            'intent_alternatives': intent.get('all_intents', []),
            
            # Sarcasm
            'sarcasm': sarcasm,
            
            # NOVEL: Linguistic features
            'linguistic_features': linguistic_features,
            
            # NOVEL: Cognitive distortions
            'cognitive_distortions': cognitive_distortions,
            
            # Metadata
            'word_count': preprocessed.get('word_count', 0),
            'sentence_count': preprocessed.get('sentence_count', 0),
            'entities': preprocessed.get('entities', []),
            
            # Analysis timestamp
            'timestamp': datetime.now().isoformat()
        }
        
        # Generate explanations for transparency
        analysis['explanation'] = self.generate_explanation(analysis)
        analysis['thinking_process'] = self._generate_thinking_process(analysis)
        
        return analysis
    
    def _generate_thinking_process(self, analysis: dict) -> list:
        """
        Generate step-by-step thinking process for complete transparency
        Shows the AI's decision-making journey
        """
        steps = []
        
        # Step 1: Text Understanding
        steps.append({
            'step': 1,
            'title': '📝 Text Understanding',
            'process': f"Received {analysis['word_count']} words in {analysis['sentence_count']} sentence(s)",
            'details': [
                f"Tokenized and lemmatized the text",
                f"Identified {len(analysis.get('entities', []))} named entities" if analysis.get('entities') else "No specific entities mentioned",
                "Performed linguistic preprocessing for analysis"
            ]
        })
        
        # Step 2: Emotion Detection
        emotions_detected = [e['emotion'] for e in analysis['emotions'][:3]]
        steps.append({
            'step': 2,
            'title': '😊 Emotion Detection',
            'process': f"Analyzed emotional content using GoEmotions (28-emotion model)",
            'details': [
                f"Primary emotion: {analysis['primary_emotion']} ({analysis['emotion_confidence']:.1%} confidence)",
                f"Additional emotions: {', '.join(emotions_detected[1:])}",
                f"Intensity level: {analysis['emotion_intensity']} (based on VADER scoring)",
                "Used transformer model trained on 58k Reddit comments"
            ]
        })
        
        # Step 3: Sentiment Analysis
        steps.append({
            'step': 3,
            'title': '💭 Sentiment Analysis',
            'process': f"Determined overall sentiment: {analysis['sentiment']}",
            'details': [
                f"Confidence: {analysis['sentiment_confidence']:.1%}",
                "Used RoBERTa model trained on social media",
                "Contextual understanding of positive/negative valence"
            ]
        })
        
        # Step 4: Intent Classification
        steps.append({
            'step': 4,
            'title': '🎯 Intent Classification',
            'process': f"Identified user intent: {analysis['intent']}",
            'details': [
                f"Confidence: {analysis['intent_confidence']:.1%}",
                "Used zero-shot classification (no hardcoded examples)",
                f"Semantic matching against {len(analysis.get('intent_alternatives', []))} possible intents",
                "This means the AI understands meaning, not just keywords"
            ]
        })
        
        # Step 5: Sarcasm Check
        sarcasm_status = "Detected" if analysis['sarcasm']['is_sarcastic'] else "Not detected"
        steps.append({
            'step': 5,
            'title': '😏 Sarcasm Detection',
            'process': f"Sarcasm: {sarcasm_status}",
            'details': [
                f"Confidence: {analysis['sarcasm']['confidence']:.1%}",
                "Used T5 model trained on Twitter sarcasm dataset",
                "Helps identify when user is masking true feelings" if analysis['sarcasm']['is_sarcastic'] else "Communication appears straightforward"
            ]
        })
        
        # Step 6: Linguistic Analysis
        ling = analysis['linguistic_features']
        insights_count = len(ling.get('insights', []))
        steps.append({
            'step': 6,
            'title': '🔬 Linguistic Analysis (NOVEL)',
            'process': f"Extracted psychological language patterns",
            'details': [
                f"Self-focus score: {ling.get('self_focus_score', 0):.1f}% (I/me/my usage)",
                f"Absolutist language: {ling.get('absolutist_score', 0):.1f}% (always/never)",
                f"Identified {insights_count} psychological insight(s)",
                "Based on LIWC (Linguistic Inquiry & Word Count) research"
            ]
        })
        
        # Step 7: Cognitive Distortions
        cog = analysis['cognitive_distortions']
        distortion_count = cog.get('count', 0)
        steps.append({
            'step': 7,
            'title': '🧠 Cognitive Pattern Analysis (NOVEL)',
            'process': f"Scanned for cognitive distortions: {distortion_count} found",
            'details': [
                f"Checked 8 distortion types from Beck's Cognitive Therapy",
                f"Severity: {cog.get('severity', 'low')}",
                ', '.join([d['type'].replace('_', ' ').title() for d in cog.get('distortions', [])[:3]]) if cog.get('distortions') else "No significant distortions detected",
                "These patterns help identify areas for therapeutic support"
            ]
        })
        
        # Step 8: Risk Assessment
        risk = analysis['explanation']['risk_level']
        risk_emoji = '🚨' if risk == 'high' else '⚠️' if risk == 'medium' else '✓'
        steps.append({
            'step': 8,
            'title': f'{risk_emoji} Risk Assessment',
            'process': f"Overall risk level: {risk.upper()}",
            'details': [
                analysis['explanation']['overall_assessment'],
                f"Intent: {analysis['intent']}",
                f"Cognitive distortions: {distortion_count}",
                f"Self-focus: {ling.get('self_focus_score', 0):.1f}%"
            ]
        })
        
        return steps
    
    def get_analysis_summary(self, analysis: dict) -> str:
        """
        Generate human-readable summary of analysis
        """
        summary = []
        summary.append(f"Primary Emotion: {analysis['primary_emotion']} ({analysis['emotion_intensity']} intensity)")
        summary.append(f"Sentiment: {analysis['sentiment']}")
        summary.append(f"Intent: {analysis['intent']}")
        
        if analysis['sarcasm']['is_sarcastic']:
            summary.append("⚠️ Sarcasm detected")
        
        if analysis['linguistic_features']['insights']:
            summary.append("\nPsychological Insights:")
            for insight in analysis['linguistic_features']['insights']:
                summary.append(f"  • {insight['description']}")
        
        if analysis['cognitive_distortions']['has_distortions']:
            summary.append("\nCognitive Patterns:")
            for distortion in analysis['cognitive_distortions']['distortions']:
                summary.append(f"  • {distortion['description']}")
        
        return "\n".join(summary)


# Test the ML-enhanced agent
if __name__ == "__main__":
    print("\n" + "="*70)
    print("Testing ML-Enhanced Agent 1")
    print("="*70)
    
    agent = MLEnhancedIntentSentimentAgent()
    
    test_cases = [
        "I feel like I'm always failing at everything. Nothing I do is ever good enough.",
        "I'm thinking about ending it all. There's just no point anymore.",
        "Yeah, I'm doing GREAT. Just lost my job, broke up with my partner, but sure, I'm fine.",
        "Thank you so much for listening to me. I really appreciate your support.",
        "I should have known better. It's my fault everything went wrong.",
    ]
    
    for i, text in enumerate(test_cases, 1):
        print(f"\n{'='*70}")
        print(f"Test {i}: {text}")
        print('='*70)
        
        analysis = agent.analyze(text)
        summary = agent.get_analysis_summary(analysis)
        print(f"\n{summary}")
    
    print("\n" + "="*70)
    print("✓ Testing Complete")
    print("="*70)
