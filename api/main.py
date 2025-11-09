"""
FastAPI Main Application
Orchestrates all 3 agents and provides REST API endpoints
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import uuid

from agents.agent1_ml_enhanced import MLEnhancedIntentSentimentAgent
from agents.agent2_rag_retriever import LocalRAGRetriever
from agents.agent3_response_generator import GroqResponseGenerator
from utils.memory_manager import MemoryManager

# Initialize FastAPI app
app = FastAPI(
    title="TherapyBot SLP API",
    description="AI-powered therapy chatbot with multi-agent architecture",
    version="1.0.0"
)

# Add CORS middleware for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins (restrict in production)
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize agents and memory (will be done on startup)
agent1 = None
agent2 = None
agent3 = None
memory = None


# Request/Response models
class ChatRequest(BaseModel):
    """Chat request model"""
    message: str
    user_id: Optional[str] = None


class ChatResponse(BaseModel):
    """Chat response model"""
    response: str
    emotions: list  # Changed to list for multi-emotion
    primary_emotion: str
    emotion_intensity: str
    sentiment: str
    sentiment_confidence: float
    sarcasm_detected: bool
    intent: str
    intent_confidence: float
    user_id: str


class HistoryResponse(BaseModel):
    """History response model"""
    user_id: str
    history: list
    stats: dict


@app.on_event("startup")
async def startup_event():
    """Initialize agents on startup"""
    global agent1, agent2, agent3, memory
    
    print("\n" + "="*60)
    print("Starting TherapyBot SLP API")
    print("="*60)
    
    # Initialize Agent 1 (ML-Enhanced with 28 emotions, Zero-shot Intent, LIWC, Cognitive Distortions)
    agent1 = MLEnhancedIntentSentimentAgent()
    
    # Initialize Agent 2
    agent2 = LocalRAGRetriever()
    agent2.load_existing_vectorstore()
    
    # Initialize Agent 3
    agent3 = GroqResponseGenerator()
    
    # Initialize Memory Manager
    memory = MemoryManager()
    
    print("="*60)
    print("✓ All agents initialized successfully")
    print("API ready at http://localhost:8000")
    print("API docs at http://localhost:8000/docs")
    print("="*60 + "\n")


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "TherapyBot SLP API",
        "status": "running",
        "version": "1.0.0",
        "docs": "/docs"
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "agents": {
            "agent1_intent_sentiment": "active" if agent1 else "not_initialized",
            "agent2_rag_retriever": "active" if agent2 and agent2.vectorstore else "not_initialized",
            "agent3_response_generator": "active" if agent3 else "not_initialized"
        },
        "memory": "active" if memory else "not_initialized"
    }


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Main chat endpoint
    Orchestrates all 3 agents to generate response
    """
    # Generate or use provided user_id
    user_id = request.user_id or str(uuid.uuid4())
    
    try:
        # STEP 1: Analyze intent and sentiment (Agent 1)
        print(f"\n[Agent 1] Analyzing: {request.message[:50]}...")
        analysis = agent1.analyze(request.message)
        print(f"[Agent 1] Intent: {analysis['intent']}, Primary Emotion: {analysis['primary_emotion']}")
        print(f"[Agent 1] All Emotions: {[e['emotion'] for e in analysis.get('emotions', [])]}")
        print(f"[Agent 1] Sarcasm: {analysis.get('sarcasm', {}).get('is_sarcastic', False)}")
        
        # STEP 2: Check for inappropriate content
        if analysis.get('intent') == 'INAPPROPRIATE':
            print("[BOUNDARY] Inappropriate content detected")
            boundary_response = """I appreciate you reaching out, but I'm designed to provide mental health and emotional support. I'm not able to engage with sexual or inappropriate content.

If you're experiencing concerns related to relationships, intimacy, or sexual health, I'd recommend speaking with:
- A licensed therapist or counselor
- A healthcare professional
- A relationship counselor

Is there something else related to your mental health or emotions that I can help you with today?"""
            
            # Save to memory
            memory.save_conversation(
                user_id=user_id,
                user_message=request.message,
                bot_response=boundary_response,
                analysis=analysis,
                rag_context=[]
            )
            
            return ChatResponse(
                response=boundary_response,
                emotions=analysis.get('emotions', []),
                primary_emotion=analysis['primary_emotion'],
                emotion_intensity=analysis.get('emotion_intensity', 'low'),
                sentiment=analysis['sentiment'],
                sentiment_confidence=analysis.get('sentiment_confidence', 1.0),
                sarcasm_detected=analysis.get('sarcasm', {}).get('is_sarcastic', False),
                intent=analysis['intent'],
                intent_confidence=analysis.get('intent_confidence', 1.0),
                user_id=user_id
            )
        
        # STEP 3: Crisis detection
        if analysis['intent'] == "CRISIS":
            print("[CRISIS] Detected crisis situation")
            crisis_response = agent3.generate_crisis_response(
                user_input=request.message,
                analysis=analysis
            )
            
            # Save to memory
            memory.save_conversation(
                user_id=user_id,
                user_message=request.message,
                bot_response=crisis_response,
                analysis=analysis,
                rag_context=[]
            )
            
            return ChatResponse(
                response=crisis_response,
                emotions=analysis.get('emotions', []),
                primary_emotion=analysis['primary_emotion'],
                emotion_intensity=analysis.get('emotion_intensity', 'high'),
                sentiment=analysis['sentiment'],
                sentiment_confidence=analysis.get('sentiment_confidence', 1.0),
                sarcasm_detected=analysis.get('sarcasm', {}).get('is_sarcastic', False),
                intent=analysis['intent'],
                intent_confidence=analysis.get('intent_confidence', 1.0),
                user_id=user_id
            )
        
        # STEP 3: Retrieve relevant knowledge (Agent 2)
        print(f"[Agent 2] Retrieving relevant knowledge...")
        rag_results = []
        if agent2.vectorstore:
            rag_results = agent2.retrieve(
                query=request.message,
                intent=analysis['intent'],
                emotion=analysis['primary_emotion'],  # Use primary emotion
                k=3
            )
            print(f"[Agent 2] Retrieved {len(rag_results)} relevant documents")
        else:
            print("[Agent 2] Vector store not loaded, skipping RAG")
        
        # STEP 4: Get conversation history
        print(f"[Memory] Retrieving conversation history...")
        conversation_history = memory.get_conversation_history(user_id, limit=5)
        print(f"[Memory] Found {len(conversation_history)} previous turns")
        
        # STEP 5: Generate response (Agent 3)
        print(f"[Agent 3] Generating response...")
        response_text = agent3.generate(
            user_input=request.message,
            analysis=analysis,
            rag_context=rag_results,
            conversation_history=conversation_history
        )
        print(f"[Agent 3] Response generated")
        
        # STEP 6: Save to memory
        print(f"[Memory] Saving conversation...")
        memory.save_conversation(
            user_id=user_id,
            user_message=request.message,
            bot_response=response_text,
            analysis=analysis,
            rag_context=rag_results
        )
        
        print(f"✓ Chat completed for user: {user_id[:8]}...")
        
        return ChatResponse(
            response=response_text,
            emotions=analysis.get('emotions', []),
            primary_emotion=analysis['primary_emotion'],
            emotion_intensity=analysis.get('emotion_intensity', 'medium'),
            sentiment=analysis['sentiment'],
            sentiment_confidence=analysis.get('sentiment_confidence', 0.5),
            sarcasm_detected=analysis.get('sarcasm', {}).get('is_sarcastic', False),
            intent=analysis['intent'],
            intent_confidence=analysis.get('intent_confidence', 0.5),
            user_id=user_id
        )
    
    except Exception as e:
        print(f"Error processing chat: {e}")
        raise HTTPException(status_code=500, detail=f"Error processing request: {str(e)}")


@app.get("/history/{user_id}", response_model=HistoryResponse)
async def get_history(user_id: str, limit: int = 10):
    """Get conversation history for a user"""
    
    history = memory.get_conversation_history(user_id, limit)
    stats = memory.get_user_stats(user_id)
    
    if not stats:
        raise HTTPException(status_code=404, detail="User not found")
    
    return HistoryResponse(
        user_id=user_id,
        history=history,
        stats=stats
    )


@app.delete("/history/{user_id}")
async def clear_history(user_id: str):
    """Clear conversation history for a user"""
    
    try:
        memory.clear_user_history(user_id)
        return {"message": f"History cleared for user {user_id}"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/users")
async def get_users():
    """Get list of all users"""
    
    try:
        users = memory.get_all_users()
        return {
            "total_users": len(users),
            "users": users
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# Run with: uvicorn api.main:app --reload
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
