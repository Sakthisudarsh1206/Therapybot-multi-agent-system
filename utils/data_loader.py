"""
Data Loader: Load mental health counseling dataset from HuggingFace
Prepares documents for RAG system
"""

import os
import json
import pandas as pd
from datasets import load_dataset
from config.settings import settings


class DatasetLoader:
    """Load and prepare mental health counseling dataset for RAG"""
    
    def __init__(self):
        """Initialize dataset loader"""
        self.dataset_name = settings.DATASET_NAME
        self.raw_path = "./data/raw"
        self.processed_path = "./data/processed"
        
        # Create directories if they don't exist
        os.makedirs(self.raw_path, exist_ok=True)
        os.makedirs(self.processed_path, exist_ok=True)
    
    def load_and_prepare(self):
        """
        Load dataset from HuggingFace and save to local storage
        Returns: pandas DataFrame
        """
        print(f"Loading dataset: {self.dataset_name}")
        print("This may take a few minutes on first run...")
        
        try:
            # Load dataset from HuggingFace
            dataset = load_dataset(self.dataset_name)
            
            # Convert to pandas DataFrame
            df = pd.DataFrame(dataset['train'])
            
            print(f"✓ Loaded {len(df)} conversations")
            print(f"✓ Columns: {list(df.columns)}")
            
            # Save raw data as CSV
            csv_path = os.path.join(self.raw_path, 'counseling_conversations.csv')
            df.to_csv(csv_path, index=False)
            print(f"✓ Saved raw data to: {csv_path}")
            
            return df
            
        except Exception as e:
            print(f"Error loading dataset: {e}")
            raise
    
    def prepare_for_rag(self, df: pd.DataFrame):
        """
        Prepare documents for RAG system
        Combines context and response into knowledge chunks
        
        Args:
            df: DataFrame with mental health conversations
        
        Returns:
            List of document dictionaries
        """
        print("\nPreparing documents for RAG...")
        
        documents = []
        
        for idx, row in df.iterrows():
            # Get context (user question/concern) and response (therapist answer)
            # Column names might vary, so we'll check what's available
            if 'Context' in row and 'Response' in row:
                context = row['Context']
                response = row['Response']
            elif 'questionText' in row and 'answerText' in row:
                context = row['questionText']
                response = row['answerText']
            else:
                # Try to use first two columns
                context = row.iloc[0] if len(row) > 0 else ""
                response = row.iloc[1] if len(row) > 1 else ""
            
            # Convert to string and handle None values
            context = str(context) if context is not None else ""
            response = str(response) if response is not None else ""
            
            # Skip empty entries
            if not context or not response or context == "nan" or response == "nan":
                continue
            
            # Create document combining question and therapeutic response
            doc = {
                'id': idx,
                'content': f"Question: {context}\n\nTherapeutic Response: {response}",
                'metadata': {
                    'source': 'mental_health_counseling',
                    'conversation_id': idx,
                    'context': context[:100],  # First 100 chars for reference
                    'response_preview': response[:100]
                }
            }
            documents.append(doc)
        
        # Save processed documents as JSON
        json_path = os.path.join(self.processed_path, 'rag_documents.json')
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(documents, f, indent=2, ensure_ascii=False)
        
        print(f"✓ Prepared {len(documents)} documents for RAG")
        print(f"✓ Saved to: {json_path}")
        
        return documents
    
    def load_existing_processed_data(self):
        """
        Load previously processed documents
        Returns: List of document dictionaries
        """
        json_path = os.path.join(self.processed_path, 'rag_documents.json')
        
        if not os.path.exists(json_path):
            print("No processed data found. Run load_and_prepare() first.")
            return None
        
        with open(json_path, 'r', encoding='utf-8') as f:
            documents = json.load(f)
        
        print(f"✓ Loaded {len(documents)} processed documents")
        return documents
    
    def get_sample_documents(self, n=5):
        """
        Get sample documents for testing
        
        Args:
            n: Number of samples to return
        
        Returns:
            List of sample documents
        """
        documents = self.load_existing_processed_data()
        
        if documents:
            return documents[:n]
        return None


# Run this script to download and prepare the dataset
if __name__ == "__main__":
    print("="*60)
    print("Mental Health Counseling Dataset Loader")
    print("="*60)
    
    loader = DatasetLoader()
    
    # Load dataset from HuggingFace
    df = loader.load_and_prepare()
    
    # Prepare for RAG
    documents = loader.prepare_for_rag(df)
    
    # Show sample
    print("\n" + "="*60)
    print("Sample Document:")
    print("="*60)
    if documents:
        sample = documents[0]
        print(f"ID: {sample['id']}")
        print(f"Content Preview:\n{sample['content'][:300]}...")
        print(f"\nMetadata: {sample['metadata']}")
    
    print("\n✓ Dataset preparation complete!")
    print("Ready for RAG vector store creation.")
