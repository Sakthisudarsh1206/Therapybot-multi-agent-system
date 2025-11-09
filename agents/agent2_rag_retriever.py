"""
Agent 2: RAG (Retrieval-Augmented Generation) Retriever
Uses local embeddings and ChromaDB vector store for knowledge retrieval
"""

import os
import json
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from config.settings import settings


class LocalRAGRetriever:
    """Local RAG system using HuggingFace embeddings and ChromaDB"""
    
    def __init__(self):
        """Initialize RAG retriever with local embeddings"""
        print("Initializing Agent 2: RAG Retriever...")
        
        # Initialize embeddings (runs locally on CPU)
        self.embeddings = HuggingFaceEmbeddings(
            model_name=settings.EMBEDDING_MODEL,
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        
        self.vectorstore_path = settings.VECTORSTORE_PATH
        self.vectorstore = None
        
        print("✓ Agent 2 initialized successfully")
    
    def load_and_index_documents(self, json_path: str = './data/processed/rag_documents.json'):
        """
        Load documents from JSON and create vector store
        
        Args:
            json_path: Path to processed documents JSON file
        
        Returns:
            Chroma vector store instance
        """
        print("\n" + "="*60)
        print("Creating Vector Store for RAG")
        print("="*60)
        
        if not os.path.exists(json_path):
            raise FileNotFoundError(f"Document file not found: {json_path}")
        
        # Load documents
        print("Loading documents...")
        with open(json_path, 'r', encoding='utf-8') as f:
            docs_data = json.load(f)
        
        # Convert to LangChain Document objects
        documents = []
        for doc_data in docs_data:
            doc = Document(
                page_content=doc_data['content'],
                metadata=doc_data['metadata']
            )
            documents.append(doc)
        
        print(f"✓ Loaded {len(documents)} documents")
        
        # Split documents into smaller chunks for better retrieval
        print("Splitting documents into chunks...")
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,  # Characters per chunk
            chunk_overlap=50,  # Overlap to maintain context
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        
        splits = text_splitter.split_documents(documents)
        print(f"✓ Split into {len(splits)} chunks")
        
        # Create vector store with embeddings
        print("Creating vector store (this may take several minutes)...")
        print("Embedding documents using sentence-transformers...")
        
        self.vectorstore = Chroma.from_documents(
            documents=splits,
            embedding=self.embeddings,
            persist_directory=self.vectorstore_path
        )
        
        print(f"✓ Vector store created and persisted to: {self.vectorstore_path}")
        print("="*60)
        
        return self.vectorstore
    
    def load_existing_vectorstore(self):
        """
        Load existing vector store from disk
        
        Returns:
            True if successful, False otherwise
        """
        try:
            if not os.path.exists(self.vectorstore_path):
                print(f"Vector store not found at: {self.vectorstore_path}")
                return False
            
            print("Loading existing vector store...")
            self.vectorstore = Chroma(
                persist_directory=self.vectorstore_path,
                embedding_function=self.embeddings
            )
            print("✓ Vector store loaded successfully")
            return True
            
        except Exception as e:
            print(f"Error loading vector store: {e}")
            return False
    
    def retrieve(
        self,
        query: str,
        intent: str = None,
        emotion: str = None,
        k: int = 3
    ) -> list:
        """
        Retrieve relevant documents based on query and context
        
        Args:
            query: User's message/question
            intent: User's intent (from Agent 1)
            emotion: User's emotion (from Agent 1)
            k: Number of documents to retrieve
        
        Returns:
            List of relevant document dictionaries
        """
        if self.vectorstore is None:
            if not self.load_existing_vectorstore():
                raise ValueError(
                    "Vector store not initialized. "
                    "Run load_and_index_documents() first."
                )
        
        # Enhance query with emotional context
        enhanced_query = query
        if emotion and emotion != 'neutral':
            enhanced_query = f"User is feeling {emotion}. {enhanced_query}"
        if intent and intent not in ['GENERAL_CONVERSATION', 'GRATITUDE']:
            enhanced_query = f"Intent: {intent}. {enhanced_query}"
        
        # Retrieve similar documents
        try:
            results = self.vectorstore.similarity_search_with_score(
                enhanced_query,
                k=k
            )
            
            # Format results
            formatted_results = []
            for doc, score in results:
                formatted_results.append({
                    'content': doc.page_content,
                    'metadata': doc.metadata,
                    'relevance_score': round(float(score), 3)
                })
            
            return formatted_results
            
        except Exception as e:
            print(f"Error retrieving documents: {e}")
            return []
    
    def search(self, query: str, k: int = 5) -> list:
        """
        Simple search without context enhancement
        
        Args:
            query: Search query
            k: Number of results
        
        Returns:
            List of relevant documents
        """
        return self.retrieve(query=query, k=k)


# Test the RAG retriever
if __name__ == "__main__":
    print("Testing Agent 2: RAG Retriever\n")
    
    rag = LocalRAGRetriever()
    
    # Check if vector store exists
    if not rag.load_existing_vectorstore():
        print("\nVector store not found.")
        print("Creating new vector store from documents...")
        
        # Create vector store
        try:
            rag.load_and_index_documents()
        except FileNotFoundError:
            print("\nError: Documents not found.")
            print("Run utils/data_loader.py first to download the dataset.")
            exit(1)
    
    # Test retrieval
    print("\n" + "="*60)
    print("Testing Retrieval")
    print("="*60)
    
    test_queries = [
        "How do I deal with anxiety?",
        "I'm feeling depressed",
        "Tips for managing stress"
    ]
    
    for query in test_queries:
        print(f"\nQuery: {query}")
        print("-"*60)
        
        results = rag.retrieve(
            query=query,
            emotion="fear",
            intent="SEEKING_ADVICE",
            k=2
        )
        
        for i, result in enumerate(results, 1):
            print(f"\nResult {i} (Score: {result['relevance_score']}):")
            print(f"{result['content'][:200]}...")
