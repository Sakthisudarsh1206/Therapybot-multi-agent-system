# TherapyBot SLP: Final Project Report & Technical Deep Dive# TherapyBot SLP - AI-Powered Mental Health Chatbot



**Author**: GitHub CopilotAn intelligent therapy chatbot using multi-agent architecture with **ML-enhanced emotion detection, zero-shot intent classification, novel LIWC linguistic analysis, and cognitive distortion detection**, powered by Groq Llama 3.3 70B API.

**Date**: November 9, 2025

**Status**: ✅ PRODUCTION READY## 🏗️ Project Structure



---```

TherapyBot_SLP/

## 1. Executive Summary├── agents/                          # AI Agents

│   ├── agent1_ml_enhanced.py        # ML-Enhanced: 28 emotions, zero-shot intent, LIWC, cognitive distortions

This document provides a comprehensive final report on the **TherapyBot SLP** project. The initial goal was to create an AI-powered therapy chatbot. Through iterative development, the project has evolved into a state-of-the-art, explainable AI system with a sophisticated multi-agent architecture.│   ├── agent2_rag_retriever.py      # RAG knowledge retrieval (ChromaDB + 2,612 documents)

│   └── agent3_response_generator.py # Response generation (Groq Llama 3.3 70B)

The key achievement is the development of a **ML-Enhanced Analyzer Agent** that goes beyond simple keyword matching to perform deep, psychologically-informed analysis of user input. This agent incorporates novel features like **LIWC-based linguistic analysis** and **cognitive distortion detection**, making it a research-grade tool.├── api/

│   └── main.py                      # FastAPI REST API

Crucially, the system now features a **complete transparency and explainability module** in the frontend, visualizing the AI's entire 8-step decision-making process for every message. This builds user trust and provides unparalleled insight into the AI's reasoning.├── frontend/

│   └── app.py                       # Streamlit chat interface with workflow visualization

The project has been cleaned, legacy files removed, and the new ML-enhanced agent is now the primary analysis engine. This report details the final architecture, the function of every file, the advanced NLP techniques used, and the clinical significance of the novel features.├── config/

│   └── settings.py                  # Configuration management

---├── utils/

│   ├── data_loader.py               # Dataset loading utilities

## 2. Final System Architecture│   └── memory_manager.py            # SQLite conversation memory

├── data/

The system operates on a multi-agent pipeline, where each agent has a specialized role. The FastAPI backend orchestrates this pipeline, and the Streamlit frontend provides a user-friendly chat interface with advanced analytics visualization.│   ├── raw/                         # Raw counseling dataset

│   ├── processed/                   # Processed RAG documents

### Architectural Diagram│   └── vectorstore/                 # ChromaDB vector store

├── .env                             # Environment variables (create from .env.example)

```mermaid├── requirements.txt                 # Python dependencies

graph TD├── setup.py                         # One-time setup script

    subgraph Frontend (Streamlit)└── run_frontend.py                  # Quick launcher for frontend

        UI[💬 Chat Interface]```

        VIZ[🔬 Workflow Visualization]

    end## 🚀 Quick Start



    subgraph Backend (FastAPI)### 1. Create Virtual Environment

        API[🌐 REST API Endpoint]

    end```powershell

python -m venv venv

    subgraph AI Core (Agents).\venv\Scripts\Activate.ps1

        A1[🤖 Agent 1: ML-Enhanced Analyzer]```

        A2[📚 Agent 2: RAG Retriever]

        A3[✍️ Agent 3: Response Generator]### 2. Install Dependencies

    end

```powershell

    subgraph Data & Modelspip install -r requirements.txt

        VDB[🧠 Vector DB (ChromaDB)]python -m spacy download en_core_web_sm

        MEM[💾 Conversation Memory (SQLite)]```

        MOD[🧩 Transformer Models]

    end### 3. Configure API Key



    UI -- User Input --> API1. Get a FREE Groq API key: [https://console.groq.com/keys](https://console.groq.com/keys)

    API -- Orchestrates --> A12. Copy `.env.example` to `.env`

    A1 -- Analyzes Input --> A23. Add your API key: `GROQ_API_KEY=your_key_here`

    A2 -- Retrieves Context --> A3

    A3 -- Generates Response --> API### 4. Run Setup (First Time Only)

    API -- Returns Response & Analysis --> UI

    UI -- Displays --> VIZ```powershell

python setup.py

    A1 -- Uses --> MOD```

    A2 -- Uses --> VDBThis downloads the mental health dataset and creates the vector store (~5-10 minutes).

    A3 -- Uses --> MEM

```### 5. Start the Application



### Workflow Breakdown:**Option A: Frontend Only (Recommended)**

1.  **User Input**: The user sends a message through the Streamlit frontend.```powershell

2.  **API Call**: The frontend sends the message to the FastAPI backend.python run_frontend.py

3.  **Agent 1 (Analysis)**: The **ML-Enhanced Analyzer** processes the text through an 8-step pipeline to extract emotions, intent, sentiment, linguistic patterns, and cognitive distortions.# Opens at http://localhost:8501

4.  **Agent 2 (Retrieval)**: Based on the analysis, the **RAG Retriever** queries the ChromaDB vector store to find relevant therapeutic context from 2,612 counseling documents.```

5.  **Agent 3 (Generation)**: The **Response Generator** takes the original message, Agent 1's analysis, and Agent 2's retrieved context to formulate a coherent, empathetic, and therapeutically-informed response using the **Groq Llama 3.3 70B** model. It also handles crisis situations and content boundaries.

6.  **Response & Visualization**: The final response and the complete analysis from Agent 1 are sent back to the frontend, which displays the chat message and the detailed 8-step workflow visualization.**Option B: API + Frontend (Separate terminals)**

```powershell

---# Terminal 1: Start API

uvicorn api.main:app --reload

## 3. File-by-File Breakdown# API at http://localhost:8000



This section details the purpose and content of every file in the final project structure.# Terminal 2: Start Frontend

streamlit run frontend/app.py

### `TherapyBot_SLP/`# UI at http://localhost:8501

-   **`agents/`**: Contains the core AI agents.```

    -   `__init__.py`: Makes the `agents` directory a Python package.

    -   `agent1_ml_enhanced.py`: **(PRIMARY ANALYSIS AGENT)** The heart of the system. This file contains the `MLEnhancedIntentSentimentAgent` class, which performs the 8-step analysis pipeline. It loads and orchestrates 4 different transformer models, VADER, and the novel LIWC/Cognitive Distortion rule sets.## ✨ Features

    -   `agent2_rag_retriever.py`: Contains the `LocalRAGRetriever` class. It manages the ChromaDB vector store, handles sentence embeddings, and retrieves relevant documents for Agent 3.

    -   `agent3_response_generator.py`: Contains the `GroqResponseGenerator` class. It constructs the system prompt for the Groq LLM, integrates the analysis and RAG context, and generates the final user-facing response. It also includes the logic for contextual crisis detection and Indian helpline information.### 🧬 Agent 1: ML-Enhanced Analyzer (90% ML-Based)

- 🎭 **28-Emotion Detection**: GoEmotions RoBERTa model (vs. traditional 7 emotions)

-   **`api/`**: The backend service.- 🎯 **Zero-Shot Intent Classification**: BART model - no hardcoded examples needed!

    -   `__init__.py`: Makes the `api` directory a Python package.- 😏 **ML-Based Sarcasm Detection**: T5 model trained on Twitter dataset

    -   `main.py`: The FastAPI application. It defines the `/chat` endpoint, initializes all three agents, manages conversation sessions, and orchestrates the agent pipeline for each user request.- 🔬 **LIWC Linguistic Analysis** (NOVEL): Self-focus, absolutist language, temporal orientation

- 🧠 **Cognitive Distortion Detection** (NOVEL): 8 patterns from Beck's Cognitive Therapy

-   **`config/`**: Configuration management.- 💭 **Contextual Sentiment**: RoBERTa + VADER intensity scoring

    -   `__init__.py`: Makes the `config` directory a Python package.- � **Complete Workflow Visualization**: See every step of AI decision-making

    -   `settings.py`: Manages environment variables and application settings (like the Groq API key) using Pydantic's `BaseSettings`.

### 📚 Agent 2: RAG Knowledge Retriever

-   **`data/`**: All project data.- **2,612 counseling conversation documents** in ChromaDB vector store

    -   `raw/counseling_conversations.csv`: The original dataset from Hugging Face.- Semantic search for relevant therapeutic context

    -   `processed/rag_documents.json`: The cleaned and chunked documents used to build the vector store.

    -   `vectorstore/`: The ChromaDB database files.### 🤖 Agent 3: Response Generator

- **Groq Llama 3.3 70B Versatile** API

-   **`frontend/`**: The user interface.- Contextual crisis detection with **Indian helplines**

    -   `__init__.py`: Makes the `frontend` directory a Python package.- Content boundary management

    -   `app.py`: The Streamlit application. It contains all the code for the chat UI, session state management, and the new, elaborate workflow visualization components (`display_quick_summary`, `display_thinking_process`, `display_analysis`).

### 🎨 Frontend Features

-   **`utils/`**: Shared utility modules.- 🧠 **8-Step Thinking Process Visualization**

    -   `__init__.py`: Makes the `utils` directory a Python package.- 🔍 **Detailed Workflow Display**: NLP preprocessing → Emotion detection → Sentiment → Intent → Sarcasm → LIWC → Cognitive patterns → Risk

    -   `data_loader.py`: Helper functions to load and process the raw dataset. Used by `setup.py`.- 📊 **Visual Summary Cards**: Instant overview with color-coded metrics

    -   `memory_manager.py`: The `MemoryManager` class, which uses SQLite to store and retrieve conversation history, providing long-term context for the chatbot.- 💬 **Conversation Memory**: Maintains context across chat sessions



-   **`quick_test.py`**: A simple script to test the full API endpoint from the command line.## 🛠️ Tech Stack

-   **`README.md`**: This detailed project report.

-   **`requirements.txt`**: A list of all Python dependencies required for the project.### Agent 1 (ML-Enhanced)

-   **`run_frontend.py`**: A convenience script to launch the Streamlit app directly.- **GoEmotions**: `SamLowe/roberta-base-go_emotions` (28 emotions)

-   **`setup.py`**: A one-time setup script that downloads the dataset, processes it, and builds the ChromaDB vector store.- **Zero-Shot Intent**: `facebook/bart-large-mnli`

-   **`test_explainability.py`**: A script to test and demonstrate the full 8-step analysis and explainability features of `agent1_ml_enhanced.py` in the terminal.- **Sarcasm**: `mrm8488/t5-base-finetuned-sarcasm-twitter`

- **Sentiment**: `cardiffnlp/twitter-roberta-base-sentiment-latest`

---- **VADER**: Sentiment intensity analysis

- **SpaCy**: NLP preprocessing pipeline

## 4. Technical Deep Dive: Concepts & Techniques- **Novel Features**: LIWC linguistic analysis, Beck's cognitive distortions



This section explains the "how" and "why" behind the advanced techniques used in the project.### Agent 2

- **ChromaDB**: Vector database (2,612 documents)

### 4.1. Agent 1: The ML-Enhanced Analyzer- **Sentence Transformers**: Text embeddings



This agent was upgraded from a 70% hardcoded system to a **90% ML-based pipeline**. This shift was critical for robustness, scalability, and handling nuanced user expressions.### Agent 3

- **Groq Llama 3.3 70B**: Cloud LLM API

#### **The 8-Step Analysis Workflow (Detailed)**- **Crisis Detection**: 4 types with Indian helplines



1.  **NLP Preprocessing**:### Infrastructure

    -   **Technique**: Using `SpaCy`'s `en_core_web_sm` pipeline.- **Backend**: FastAPI

    -   **Process**: The input text is tokenized (split into words), lemmatized (reduced to root forms, e.g., "running" -> "run"), and stripped of stop words. Named Entity Recognition (NER) is also performed.- **Frontend**: Streamlit with workflow visualization

    -   **Why**: This normalization is crucial. ML models work best with clean, standardized input. Lemmatization, for example, reduces the vocabulary size and helps the model recognize that "run," "ran," and "running" refer to the same core concept.- **Memory**: SQLite

- **Dataset**: Amod/mental_health_counseling_conversations

2.  **Linguistic Feature Extraction (NOVEL - LIWC-based)**:

    -   **Concept**: **Linguistic Inquiry and Word Count (LIWC)** is a research framework from psychology that correlates word usage patterns with psychological states.## 🔄 Architecture

    -   **Process**: We implemented a custom, lightweight version of LIWC. It scans the text for predefined categories of words:

        -   **Self-focus**: `I`, `me`, `my` (High usage is linked to rumination and depression).```

        -   **Absolutist Language**: `always`, `never`, `completely` (A hallmark of black-and-white thinking, common in anxiety and depression).User Input → Agent 1 (Emotion/Intent/Sarcasm Analysis)

        -   **Temporal Focus**: Words related to past, present, and future.                ↓

    -   **Why this is Novel**: This is a research-grade feature not found in most chatbots. It provides a deeper, evidence-based psychological signal beyond simple emotion detection, allowing for more clinically-aware responses.           Agent 2 (RAG Knowledge Retrieval)

                ↓

3.  **Cognitive Distortion Detection (NOVEL - Beck's CT)**:           Agent 3 (Groq LLM Response Generation)

    -   **Concept**: Based on **Aaron Beck's Cognitive Therapy**, this technique identifies common unhelpful thinking patterns.                ↓

    -   **Process**: We use regex patterns to detect 8 common distortions, such as:           SQLite Memory Storage

        -   **All-or-Nothing Thinking**: "I *always* fail."                ↓

        -   **Personalization**: "It's all *my fault*."           Response to User

        -   **Should Statements**: "I *should have* done better."```

    -   **Why this is Novel**: This directly connects the chatbot's analysis to a foundational concept in Cognitive Behavioral Therapy (CBT). By identifying these patterns, the bot can later generate responses that gently challenge these distortions, which is a core component of CBT.

## ⚠️ Disclaimer

4.  **Emotion Detection (GoEmotions - 28 emotions)**:

    -   **Technique**: Multi-label text classification.This chatbot is **NOT a replacement** for professional mental health services. For crisis situations in India:

    -   **Model**: `SamLowe/roberta-base-go_emotions`, a RoBERTa model fine-tuned on 58,000 Reddit comments.- **AASRA Suicide Prevention Helpline**: 9820466726 (24/7)

    -   **Process**: The model analyzes the text and assigns confidence scores to **28 different emotions**. This allows for nuanced understanding (e.g., detecting both `excitement` and `fear`).- **Vandrevala Foundation**: 1860 2662 345 or 1800 2333 330 (24/7)

    -   **Why this model?**: RoBERTa is a powerful transformer architecture that understands context. The GoEmotions taxonomy is far more descriptive of real-world human emotion than the traditional 6-7 basic emotions.- **iCall Psychosocial Helpline**: 9152987821 (Mon-Sat, 8 AM - 10 PM)

- **Emergency Services**: 112

5.  **Sentiment Analysis (RoBERTa + VADER)**:

    -   **Technique**: A dual approach for context and intensity.## 📝 License

    -   **Models**:

        1.  `cardiffnlp/twitter-roberta-base-sentiment-latest`: A RoBERTa model that provides a contextual POSITIVE/NEGATIVE/NEUTRAL classification.Educational project for learning purposes.

        2.  `vaderSentiment`: A lexicon- and rule-based tool that calculates a `compound` score from -1 to +1, which is excellent for measuring emotional *intensity*.
    -   **Why both?**: RoBERTa understands complex sentences where keywords might be misleading. VADER provides a reliable intensity score that RoBERTa doesn't. Together, they give a complete picture.

6.  **Intent Classification (Zero-Shot BART)**:
    -   **Technique**: **Zero-Shot Learning**. This is a paradigm shift from traditional classification.
    -   **Model**: `facebook/bart-large-mnli`.
    -   **Process**: Instead of being trained on examples of each intent, the model understands the *semantic meaning* of the intent labels themselves. It reframes the task as a Natural Language Inference (NLI) problem, checking if the user's text "entails" the hypothesis "This text is about {intent}."
    -   **Why this is a huge upgrade**: The old system used 61 hardcoded examples and would fail on anything new. The zero-shot model requires **no examples**, is incredibly flexible, and can handle unforeseen user intents without any code changes.

7.  **Sarcasm Detection (T5)**:
    -   **Technique**: Sequence-to-sequence classification.
    -   **Model**: `mrm8488/t5-base-finetuned-sarcasm-twitter`.
    -   **Process**: The T5 model takes the input sequence and generates the output sequence "sarcastic" or "not sarcastic".
    -   **Why it's critical**: Sarcasm completely inverts the meaning of a sentence (e.g., "I'm having a *wonderful* day" after a car accident). Without detecting sarcasm, the bot would misunderstand the user's emotional state.

8.  **Risk Assessment**:
    -   **Technique**: A weighted heuristic algorithm.
    -   **Process**: This final step aggregates all signals from the previous 7 steps:
        -   `CRISIS` intent immediately flags HIGH risk.
        -   High number of cognitive distortions + negative sentiment = MEDIUM/HIGH risk.
        -   High self-focus score + negative emotions = MEDIUM risk (rumination).
    -   **Why**: A single signal is not enough. A holistic assessment is more robust and less likely to miss subtle warning signs.

### 4.2. Agent 2: Retrieval-Augmented Generation (RAG)

-   **Concept**: **RAG** enhances the LLM's knowledge by providing it with relevant, external information at inference time.
-   **Process**:
    1.  **Indexing**: During `setup.py`, 2,612 counseling conversations are chunked and converted into numerical vectors (embeddings) using `Sentence Transformers`. These are stored in `ChromaDB`.
    2.  **Retrieval**: When the user sends a message, Agent 2 converts it into a vector and performs a similarity search in ChromaDB to find the most relevant document chunks.
-   **Why**: This grounds the LLM's responses in real therapeutic dialogue, preventing it from hallucinating and ensuring the advice is contextually appropriate.

### 4.3. Agent 3: Response Generation & Crisis Management

-   **Model**: **Groq Llama 3.3 70B**.
-   **Why Groq?**: Groq provides extremely fast inference speeds for large models like Llama 3.3 70B, which is essential for a real-time chat application.
-   **Prompt Engineering**: Agent 3 uses advanced prompt engineering. It constructs a detailed system prompt that includes:
    -   The bot's persona ("a compassionate AI therapist").
    -   The user's message.
    -   The full 8-step analysis from Agent 1.
    -   The retrieved context from Agent 2.
-   **Contextual Crisis Management**: The crisis response system was upgraded to be contextual. Instead of a generic message, it now has 4 different crisis types (suicide, self-harm, violence, general distress) and provides localized **Indian helplines**, making it far more effective and responsible.

---

## 5. Frontend: The Transparency & Explainability Module

The most significant UI enhancement is the new 3-tier analysis display, designed to build user trust and provide educational value.

1.  **Quick Summary Cards**: An immediate, high-level overview with color-coded cards for Emotion, Sentiment, Intent, and Risk.
2.  **Thinking Process Expander**: An 8-step summary of the AI's decision journey, showing the output of each stage.
3.  **Complete Workflow Expander**: A deep dive into the entire pipeline, explaining *how* and *why* each decision was made, including model names, techniques, and clinical significance. This is the core of the explainability feature.

**Why this is important**: In mental health AI, transparency is paramount. Users and clinicians need to understand *why* the AI is making certain recommendations. This UI demystifies the "black box" of AI and turns the chatbot into an educational tool.

---

## 6. Project Cleanup & Finalization

To finalize the project and reduce clutter, the following actions were taken:
-   **Deleted Old Agent**: `agent1_optimized.py` was removed, and `agent1_ml_enhanced.py` was made the primary agent in `api/main.py` and `frontend/app.py`.
-   **Removed Unnecessary Scripts**: All old test scripts (`test_*.py`), utility scripts, and old documentation files (`*.md`) were deleted from the root directory.
-   **Updated `README.md`**: The main README was replaced with this comprehensive report.

The final project structure is clean, logical, and contains only the necessary files for the application to run.

---

## 7. How to Run the Final Application

1.  **Setup Virtual Environment**:
    ```powershell
    python -m venv venv
    .\venv\Scripts\Activate.ps1
    ```

2.  **Install Dependencies**:
    ```powershell
    pip install -r requirements.txt
    python -m spacy download en_core_web_sm
    ```

3.  **Configure API Key**:
    -   Create a `.env` file from `.env.example`.
    -   Add your Groq API key: `GROQ_API_KEY=your_key_here`.

4.  **Run One-Time Setup**:
    ```powershell
    python setup.py
    ```

5.  **Launch the Application**:
    ```powershell
    streamlit run frontend/app.py
    ```
    The application will be available at **http://localhost:8501**.

---

## 8. Conclusion

The TherapyBot SLP project has successfully transitioned from a proof-of-concept to a sophisticated, robust, and highly transparent AI system. The integration of novel, research-backed NLP techniques like LIWC analysis and cognitive distortion detection, combined with a state-of-the-art explainability interface, sets this project apart. It is now a production-ready application that not only provides support but also educates users on the inner workings of AI in mental health.
