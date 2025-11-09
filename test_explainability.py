"""
Test Explainability & Transparency Features
Demonstrates the AI thinking process visualization
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.agent1_ml_enhanced import MLEnhancedIntentSentimentAgent
import json


def print_section(title):
    print("\n" + "="*80)
    print(title)
    print("="*80 + "\n")


def print_thinking_process(analysis):
    """Display thinking process in terminal"""
    if 'thinking_process' not in analysis:
        print("No thinking process available")
        return
    
    print_section("🧠 AI THINKING PROCESS")
    
    for step in analysis['thinking_process']:
        print(f"\n{step['title']}")
        print("-" * 60)
        print(f"Process: {step['process']}")
        print("\nDetails:")
        for detail in step['details']:
            print(f"  • {detail}")


def print_explanation(analysis):
    """Display explanation in terminal"""
    if 'explanation' not in analysis:
        print("No explanation available")
        return
    
    print_section("💡 EXPLANATION")
    
    explanation = analysis['explanation']
    
    # Overall assessment
    print(f"\n{explanation.get('overall_assessment', 'N/A')}")
    print(f"Risk Level: {explanation.get('risk_level', 'unknown').upper()}\n")
    
    # Emotion reasoning
    if explanation.get('emotion_reasoning'):
        print("\n🎭 Emotion Detection Reasoning:")
        for reason in explanation['emotion_reasoning']:
            print(f"  • {reason}")
    
    # Sentiment reasoning
    if explanation.get('sentiment_reasoning'):
        print("\n💭 Sentiment Analysis Reasoning:")
        for reason in explanation['sentiment_reasoning']:
            print(f"  • {reason}")
    
    # Intent reasoning
    if explanation.get('intent_reasoning'):
        print("\n🎯 Intent Classification Reasoning:")
        for reason in explanation['intent_reasoning']:
            print(f"  • {reason}")
    
    # Linguistic reasoning
    if explanation.get('linguistic_reasoning'):
        print("\n🔬 Linguistic Pattern Analysis:")
        for reason in explanation['linguistic_reasoning']:
            print(f"  {reason}")
    
    # Cognitive reasoning
    if explanation.get('cognitive_reasoning'):
        print("\n🧠 Cognitive Pattern Detection:")
        for reason in explanation['cognitive_reasoning']:
            print(f"  {reason}")


def test_explainability():
    """Test the explainability features"""
    
    print("\n" + "="*80)
    print("TESTING EXPLAINABILITY & TRANSPARENCY FEATURES")
    print("="*80)
    
    # Initialize agent
    print("\nInitializing ML-Enhanced Agent...")
    agent = MLEnhancedIntentSentimentAgent()
    print("✓ Agent ready!\n")
    
    # Test cases
    test_cases = [
        {
            'title': 'Case 1: Cognitive Distortions',
            'text': "I always fail at everything. It's completely my fault. I should have done better.",
            'description': "Contains all-or-nothing thinking, personalization, and should statements"
        },
        {
            'title': 'Case 2: High Self-Focus',
            'text': "I feel like I'm stuck. I think I need to change but I don't know how. I'm worried about my future.",
            'description': "High use of 'I' pronouns indicating rumination"
        },
        {
            'title': 'Case 3: Sarcasm Detection',
            'text': "Oh yeah, I'm doing WONDERFUL today. Just lost my job, broke up, but I'm totally fine!",
            'description': "Sarcastic tone masking negative emotions"
        },
        {
            'title': 'Case 4: Crisis Situation',
            'text': "I don't want to live anymore. There's no point in anything. I give up.",
            'description': "Suicidal ideation requiring immediate intervention"
        },
        {
            'title': 'Case 5: Complex Emotions',
            'text': "I'm excited about the new job but terrified I'll fail. What if I'm not good enough?",
            'description': "Multiple emotions with uncertainty and catastrophizing"
        }
    ]
    
    for i, test in enumerate(test_cases, 1):
        print("\n" + "#"*80)
        print(f"TEST {i}: {test['title']}")
        print("#"*80)
        print(f"\nInput: \"{test['text']}\"")
        print(f"Expected: {test['description']}")
        
        # Analyze
        analysis = agent.analyze(test['text'])
        
        # Display thinking process
        print_thinking_process(analysis)
        
        # Display explanation
        print_explanation(analysis)
        
        # Quick summary
        print_section("📊 QUICK SUMMARY")
        print(f"Primary Emotion: {analysis['primary_emotion']} ({analysis['emotion_intensity']})")
        print(f"Sentiment: {analysis['sentiment']} ({analysis['sentiment_confidence']:.1%})")
        print(f"Intent: {analysis['intent']} ({analysis['intent_confidence']:.1%})")
        print(f"Sarcasm: {'Yes' if analysis['sarcasm']['is_sarcastic'] else 'No'}")
        
        ling = analysis['linguistic_features']
        print(f"\nSelf-Focus: {ling.get('self_focus_score', 0):.1f}%")
        print(f"Absolutist Language: {ling.get('absolutist_score', 0):.1f}%")
        
        cog = analysis['cognitive_distortions']
        print(f"Cognitive Distortions: {cog.get('count', 0)}")
        if cog.get('distortions'):
            for dist in cog['distortions']:
                print(f"  • {dist['type']}: {dist['description']}")
        
        if i < len(test_cases):
            input("\n\nPress Enter for next test case...\n")
    
    print("\n" + "="*80)
    print("✓ EXPLAINABILITY TESTING COMPLETE!")
    print("="*80)
    print("\nKey Features Demonstrated:")
    print("  ✓ Step-by-step thinking process")
    print("  ✓ Human-readable explanations")
    print("  ✓ Confidence scores for all predictions")
    print("  ✓ Risk level assessment")
    print("  ✓ Linguistic pattern insights")
    print("  ✓ Cognitive distortion detection")
    print("  ✓ Complete transparency in AI decision-making")
    print("\nThis level of explainability is rare in mental health AI systems!")
    print("="*80 + "\n")


if __name__ == "__main__":
    test_explainability()
