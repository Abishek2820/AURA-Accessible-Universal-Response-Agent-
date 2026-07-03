"""
Central Context Database for AURA
All tabs read/write here for cross-tab intelligence.
"""
import os
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
import numpy as np
from datetime import datetime
import json

DB_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "knowledge_base")

class ContextDB:
    """Shared vector database + key-value store for all AURA agents."""
    
    def __init__(self):
        # FIX: New ChromaDB client API
        os.makedirs(DB_PATH, exist_ok=True)
        
        self.client = chromadb.PersistentClient(path=DB_PATH)
        self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Collections for different data types
        self.sign_vocab = self.client.get_or_create_collection("sign_vocabulary")
        self.scene_memory = self.client.get_or_create_collection("scene_descriptions")
        self.voice_profiles = self.client.get_or_create_collection("voice_profiles")
        self.lessons = self.client.get_or_create_collection("lessons")
        self.conversations = self.client.get_or_create_collection("conversations")
        self.user_profile = self.client.get_or_create_collection("user_profile")
        
        self._load_profile()
    
    def _load_profile(self):
        """Initialize or load user profile."""
        try:
            results = self.user_profile.get(ids=["main_profile"])
            if results['ids']:
                self.profile = json.loads(results['documents'][0])
            else:
                self.profile = {
                    "name": "User",
                    "primary_language": "en",
                    "sign_language": "asl",
                    "vision_level": "low",
                    "hearing_level": "normal",
                    "mobility_level": "normal",
                    "learning_style": "visual",
                    "interests": [],
                    "created_at": datetime.now().isoformat()
                }
                self._save_profile()
        except:
            self.profile = {"name": "User", "primary_language": "en"}
    
    def _save_profile(self):
        self.user_profile.upsert(
            ids=["main_profile"],
            documents=[json.dumps(self.profile)],
            metadatas=[{"type": "profile", "updated": datetime.now().isoformat()}]
        )
    
    def add_sign_gesture(self, gesture_name: str, embedding: np.ndarray, metadata: dict):
        """Add learned sign gesture to shared vocabulary."""
        self.sign_vocab.add(
            ids=[f"sign_{gesture_name}_{datetime.now().timestamp()}"],
            embeddings=[embedding.tolist()],
            documents=[gesture_name],
            metadatas=[metadata]
        )
    
    def find_similar_sign(self, query_embedding: np.ndarray, top_k: int = 5):
        """Find similar signs for recognition."""
        return self.sign_vocab.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k
        )
    
    def log_scene(self, description: str, objects: list, mood: str):
        """Log visual scene for cross-tab context."""
        embedding = self.embedder.encode(description)
        self.scene_memory.add(
            ids=[f"scene_{datetime.now().timestamp()}"],
            embeddings=[embedding.tolist()],
            documents=[description],
            metadatas=[{
                "objects": json.dumps(objects),
                "mood": mood,
                "timestamp": datetime.now().isoformat()
            }]
        )
    
    def get_recent_scenes(self, n: int = 5):
        """Get recent scenes for context."""
        return self.scene_memory.peek(limit=n)
    
    def add_voice_profile(self, user_id: str, embedding: np.ndarray, traits: dict):
        """Store voice characteristics for personalization."""
        self.voice_profiles.upsert(
            ids=[f"voice_{user_id}"],
            embeddings=[embedding.tolist()],
            documents=[json.dumps(traits)],
            metadatas=[{"user_id": user_id, "updated": datetime.now().isoformat()}]
        )
    
    def log_lesson(self, topic: str, score: float, duration: int, modality: str):
        """Track learning progress across tabs."""
        self.lessons.add(
            ids=[f"lesson_{datetime.now().timestamp()}"],
            embeddings=[self.embedder.encode(topic).tolist()],
            documents=[topic],
            metadatas=[{
                "score": score,
                "duration_seconds": duration,
                "modality": modality,
                "timestamp": datetime.now().isoformat()
            }]
        )
    
    def get_learning_stats(self):
        """Aggregate learning data for adaptive pacing."""
        all_lessons = self.lessons.get()
        if not all_lessons['ids']:
            return {"total_lessons": 0, "avg_score": 0, "preferred_modality": "visual"}
        
        scores = [m['score'] for m in all_lessons['metadatas']]
        modalities = [m['modality'] for m in all_lessons['metadatas']]
        
        from collections import Counter
        return {
            "total_lessons": len(scores),
            "avg_score": sum(scores) / len(scores),
            "preferred_modality": Counter(modalities).most_common(1)[0][0],
            "recent_weak_areas": self._find_weak_areas(all_lessons)
        }
    
    def _find_weak_areas(self, lessons, threshold: float = 0.6):
        """Find topics with consistently low scores."""
        weak = []
        for doc, meta in zip(lessons['documents'], lessons['metadatas']):
            if meta['score'] < threshold:
                weak.append(doc)
        return weak[:5]
    
    def log_conversation(self, tab: str, role: str, message: str, sentiment: str = "neutral"):
        """Log multi-tab conversations for Connect agent."""
        self.conversations.add(
            ids=[f"chat_{datetime.now().timestamp()}"],
            embeddings=[self.embedder.encode(message).tolist()],
            documents=[message],
            metadatas=[{
                "tab": tab,
                "role": role,
                "sentiment": sentiment,
                "timestamp": datetime.now().isoformat()
            }]
        )
    
    def get_conversation_context(self, query: str, n: int = 10):
        """Retrieve relevant conversation history."""
        embedding = self.embedder.encode(query)
        return self.conversations.query(
            query_embeddings=[embedding.tolist()],
            n_results=n
        )
    
    def update_profile(self, updates: dict):
        """Update user profile and propagate to all tabs."""
        self.profile.update(updates)
        self._save_profile()
    
    def get_profile(self):
        return self.profile

# Singleton instance
context_db = ContextDB()