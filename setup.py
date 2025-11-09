"""
Setup Script: One-time setup to prepare the environment
Installs dependencies, downloads dataset, and creates vector store
"""

import os
import sys
import subprocess


def print_section(title):
    """Print section header"""
    print("\n" + "="*60)
    print(title)
    print("="*60)


def run_command(command, description):
    """Run shell command and check for errors"""
    print(f"\n{description}...")
    result = subprocess.run(command, shell=True, capture_output=True, text=True)
    
    if result.returncode != 0:
        print(f"❌ Error: {result.stderr}")
        return False
    else:
        print(f"✓ Success")
        if result.stdout:
            print(result.stdout)
        return True


def main():
    """Main setup function"""
    print_section("TherapyBot SLP - Setup Script")
    
    # Check Python version
    print(f"\nPython version: {sys.version}")
    
    # Step 1: Check .env file
    print_section("Step 1: Checking Environment Variables")
    if not os.path.exists('.env'):
        print("❌ .env file not found!")
        print("Please copy .env.example to .env and add your GOOGLE_API_KEY")
        return False
    else:
        print("✓ .env file found")
        
        # Check if API key is set
        with open('.env', 'r') as f:
            content = f.read()
            if 'your_google_gemini_api_key_here' in content:
                print("⚠️  Warning: Please update GOOGLE_API_KEY in .env file")
                print("   Get your key from: https://aistudio.google.com/app/apikey")
    
    # Step 2: Install SpaCy model
    print_section("Step 2: Installing SpaCy Model")
    run_command(
        "python -m spacy download en_core_web_sm",
        "Downloading SpaCy English model"
    )
    
    # Step 3: Download and prepare dataset
    print_section("Step 3: Downloading Mental Health Dataset")
    print("This may take several minutes...")
    
    from utils.data_loader import DatasetLoader
    try:
        loader = DatasetLoader()
        df = loader.load_and_prepare()
        documents = loader.prepare_for_rag(df)
        print(f"✓ Prepared {len(documents)} documents")
    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
        return False
    
    # Step 4: Create vector store
    print_section("Step 4: Creating RAG Vector Store")
    print("This will take 5-10 minutes...")
    print("Creating embeddings for all documents...")
    
    from agents.agent2_rag_retriever import LocalRAGRetriever
    try:
        rag = LocalRAGRetriever()
        rag.load_and_index_documents()
        print("✓ Vector store created successfully")
    except Exception as e:
        print(f"❌ Error creating vector store: {e}")
        return False
    
    # Step 5: Test agents
    print_section("Step 5: Testing Agents")
    
    # Test Agent 1
    print("\nTesting Agent 1 (Intent & Sentiment)...")
    from agents.agent1_intent_sentiment import CustomIntentSentimentAgent
    try:
        agent1 = CustomIntentSentimentAgent()
        result = agent1.analyze("I'm feeling anxious")
        print(f"✓ Agent 1 working: Detected emotion '{result['emotion']}'")
    except Exception as e:
        print(f"❌ Agent 1 error: {e}")
    
    # Test Agent 3
    print("\nTesting Agent 3 (Gemini)...")
    from agents.agent3_response_generator import GeminiResponseGenerator
    try:
        agent3 = GeminiResponseGenerator()
        print("✓ Agent 3 initialized (Gemini API connected)")
    except Exception as e:
        print(f"❌ Agent 3 error: {e}")
        print("   Make sure GOOGLE_API_KEY is set in .env file")
    
    # Step 6: Initialize database
    print_section("Step 6: Initializing Database")
    from utils.memory_manager import MemoryManager
    try:
        memory = MemoryManager()
        print("✓ Database initialized")
    except Exception as e:
        print(f"❌ Database error: {e}")
    
    # Done
    print_section("Setup Complete! 🎉")
    print("""
Next steps:
1. Start the API server:
   python -m uvicorn api.main:app --reload

2. In another terminal, start the frontend:
   streamlit run frontend/app.py

3. Open your browser:
   - API: http://localhost:8000/docs
   - Frontend: http://localhost:8501

Happy chatting! 🧠💬
""")
    
    return True


if __name__ == "__main__":
    try:
        success = main()
        if not success:
            sys.exit(1)
    except KeyboardInterrupt:
        print("\n\nSetup cancelled by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Unexpected error: {e}")
        sys.exit(1)
