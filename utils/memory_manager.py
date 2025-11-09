"""
Memory Manager: SQLite-based conversation storage and retrieval
Stores conversation history locally for context and analytics
"""

import sqlite3
import json
from datetime import datetime
from config.settings import settings


class MemoryManager:
    """Manages conversation memory using SQLite database"""
    
    def __init__(self, db_path: str = None):
        """
        Initialize memory manager
        
        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = db_path or settings.DATABASE_PATH
        self.init_database()
        print("✓ Memory Manager initialized")
    
    def init_database(self):
        """Create database tables if they don't exist"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Create conversations table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                user_message TEXT NOT NULL,
                bot_response TEXT NOT NULL,
                analysis TEXT,
                rag_context TEXT
            )
        ''')
        
        # Create users table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS users (
                user_id TEXT PRIMARY KEY,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                last_active DATETIME,
                total_conversations INTEGER DEFAULT 0
            )
        ''')
        
        # Create index for faster queries
        cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_user_timestamp 
            ON conversations(user_id, timestamp)
        ''')
        
        conn.commit()
        conn.close()
    
    def save_conversation(
        self,
        user_id: str,
        user_message: str,
        bot_response: str,
        analysis: dict,
        rag_context: list
    ):
        """
        Save a conversation turn to database
        
        Args:
            user_id: Unique user identifier
            user_message: User's message
            bot_response: Bot's response
            analysis: Analysis dict from Agent 1
            rag_context: Retrieved context from Agent 2
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            # Insert conversation
            cursor.execute('''
                INSERT INTO conversations 
                (user_id, user_message, bot_response, analysis, rag_context)
                VALUES (?, ?, ?, ?, ?)
            ''', (
                user_id,
                user_message,
                bot_response,
                json.dumps(analysis),
                json.dumps(rag_context)
            ))
            
            # Update user stats
            cursor.execute('''
                INSERT INTO users (user_id, last_active, total_conversations)
                VALUES (?, ?, 1)
                ON CONFLICT(user_id) DO UPDATE SET
                    last_active = ?,
                    total_conversations = total_conversations + 1
            ''', (user_id, datetime.now(), datetime.now()))
            
            conn.commit()
            
        except Exception as e:
            print(f"Error saving conversation: {e}")
            conn.rollback()
            raise
        finally:
            conn.close()
    
    def get_conversation_history(self, user_id: str, limit: int = 10) -> list:
        """
        Retrieve conversation history for a user
        
        Args:
            user_id: User identifier
            limit: Maximum number of conversation turns to retrieve
        
        Returns:
            List of conversation dictionaries
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT user_message, bot_response, timestamp, analysis
            FROM conversations
            WHERE user_id = ?
            ORDER BY timestamp DESC
            LIMIT ?
        ''', (user_id, limit))
        
        rows = cursor.fetchall()
        conn.close()
        
        # Format results (reverse to get chronological order)
        history = []
        for row in reversed(rows):
            history.append({
                'user': row[0],
                'assistant': row[1],
                'timestamp': row[2],
                'analysis': json.loads(row[3]) if row[3] else {}
            })
        
        return history
    
    def get_user_stats(self, user_id: str) -> dict:
        """
        Get statistics for a user
        
        Args:
            user_id: User identifier
        
        Returns:
            Dictionary with user statistics
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT created_at, last_active, total_conversations
            FROM users
            WHERE user_id = ?
        ''', (user_id,))
        
        row = cursor.fetchone()
        conn.close()
        
        if row:
            return {
                'user_id': user_id,
                'created_at': row[0],
                'last_active': row[1],
                'total_conversations': row[2]
            }
        return None
    
    def clear_user_history(self, user_id: str):
        """
        Clear conversation history for a user
        
        Args:
            user_id: User identifier
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            cursor.execute('DELETE FROM conversations WHERE user_id = ?', (user_id,))
            cursor.execute('DELETE FROM users WHERE user_id = ?', (user_id,))
            conn.commit()
            print(f"✓ Cleared history for user: {user_id}")
        except Exception as e:
            print(f"Error clearing history: {e}")
            conn.rollback()
        finally:
            conn.close()
    
    def get_all_users(self) -> list:
        """
        Get list of all users
        
        Returns:
            List of user IDs
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('SELECT user_id, total_conversations FROM users ORDER BY last_active DESC')
        rows = cursor.fetchall()
        conn.close()
        
        return [{'user_id': row[0], 'total_conversations': row[1]} for row in rows]


# Test memory manager
if __name__ == "__main__":
    print("Testing Memory Manager\n")
    
    memory = MemoryManager()
    
    # Test save
    print("Saving test conversation...")
    memory.save_conversation(
        user_id="test_user_123",
        user_message="I'm feeling anxious about my exams",
        bot_response="I understand that exam anxiety can be overwhelming. Let's work through this together.",
        analysis={'emotion': 'fear', 'sentiment': 'NEGATIVE', 'intent': 'VENTING'},
        rag_context=[{'content': 'Test context', 'score': 0.9}]
    )
    print("✓ Conversation saved")
    
    # Test retrieve
    print("\nRetrieving conversation history...")
    history = memory.get_conversation_history("test_user_123", limit=5)
    print(f"✓ Retrieved {len(history)} conversations")
    
    for i, turn in enumerate(history, 1):
        print(f"\n{i}. User: {turn['user'][:50]}...")
        print(f"   Bot: {turn['assistant'][:50]}...")
    
    # Test stats
    print("\nGetting user stats...")
    stats = memory.get_user_stats("test_user_123")
    print(f"✓ Stats: {stats}")
    
    # Test get all users
    print("\nGetting all users...")
    users = memory.get_all_users()
    print(f"✓ Total users: {len(users)}")
    
    print("\n✓ All tests passed!")
