"""
Shared NLP utilities for AURA
Used by: All tabs via local LLM (Ollama)
"""
import os
import json
import requests
import logging
from typing import Optional, List

logger = logging.getLogger("AURA.NLP")

class NLPToolkit:
    """Local LLM interface via Ollama with robust fallbacks."""
    
    def __init__(self, model: str = "llama3.2", base_url: str = "http://localhost:11434"):
        self.model = model
        self.base_url = base_url
        self.system_prompts = {
            "sign": "You are a sign language expert. Explain gestures clearly and suggest practice tips.",
            "see": "You are a visual assistant for blind users. Describe scenes vividly and concisely.",
            "speak": "You are a speech therapist. Help users improve pronunciation and communication.",
            "learn": "You are an adaptive tutor. Adjust explanations based on user progress and style.",
            "connect": "You are a social facilitator. Help bridge communication gaps between people."
        }
        self._available = self._check_ollama()
    
    def _check_ollama(self) -> bool:
        """Check if Ollama is running and model is available."""
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if resp.status_code == 200:
                models = [m["name"] for m in resp.json().get("models", [])]
                if self.model not in models:
                    # Try fallback models
                    for fallback in ["llama3.2:3b", "phi3", "gemma2:2b", "mistral"]:
                        if fallback in models:
                            logger.warning(f"Model {self.model} not found, using {fallback}")
                            self.model = fallback
                            return True
                    logger.error(f"No suitable model found. Available: {models}")
                    return False
                return True
            return False
        except Exception as e:
            logger.warning(f"Ollama not available: {e}")
            return False
    
    def generate(self, prompt: str, context: str = "general", 
                 temperature: float = 0.7, max_tokens: int = 500) -> str:
        """Generate text using local Ollama LLM with fallback."""
        if not self._available:
            return self._fallback_generate(prompt, context)
        
        system = self.system_prompts.get(context, "You are a helpful assistant.")
        
        try:
            response = requests.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "system": system,
                    "stream": False,
                    "options": {
                        "temperature": temperature,
                        "num_predict": max_tokens
                    }
                },
                timeout=120  # Increased from 30s for slower hardware
            )
            response.raise_for_status()
            return response.json().get("response", "")
        except requests.exceptions.Timeout:
            logger.error("Ollama timed out after 120s - model may be too large for hardware")
            return self._fallback_generate(prompt, context)
        except Exception as e:
            logger.error(f"LLM generation failed: {e}")
            self._available = False  # Mark as unavailable for future calls
            return self._fallback_generate(prompt, context)
    
    def _fallback_generate(self, prompt: str, context: str) -> str:
        """Rule-based fallback when LLM is unavailable."""
        logger.info("Using rule-based fallback for NLP")
        
        # Simple keyword-based responses for common contexts
        prompt_lower = prompt.lower()
        
        if context == "sign":
            if "mean" in prompt_lower or "what does" in prompt_lower:
                return "This sign appears to be a common gesture. In ASL, similar handshapes often represent letters or basic concepts."
            return "Practice this sign by repeating the handshape 5 times. Focus on clear, deliberate movements."
        
        elif context == "see":
            if "describe" in prompt_lower:
                return "I see a scene with various objects. The lighting appears normal and the space seems accessible."
            return "The scene contains multiple items that could be relevant for navigation."
        
        elif context == "speak":
            return "Speak clearly and at a moderate pace. Take your time to form each word carefully."
        
        elif context == "learn":
            return "Let's break this down into simple steps. First, understand the core concept, then practice with examples."
        
        elif context == "connect":
            return "Communication is about understanding. Let's find the best way to express this clearly."
        
        # Sentiment analysis fallback
        if "sentiment" in prompt_lower or "classify" in prompt_lower:
            if any(w in prompt_lower for w in ["happy", "good", "great", "love", "excited"]):
                return "happy"
            elif any(w in prompt_lower for w in ["sad", "bad", "upset", "sorry", "cry"]):
                return "sad"
            elif any(w in prompt_lower for w in ["angry", "frustrated", "mad", "hate", "annoyed"]):
                return "frustrated"
            elif any(w in prompt_lower for w in ["confused", "lost", "unclear", "don't understand"]):
                return "confused"
            return "neutral"
        
        return "I'm currently running in offline mode. The full AI features will be available when Ollama is running."
    
    def summarize(self, text: str, max_length: int = 100) -> str:
        """Summarize text for accessibility."""
        if not self._available:
            # Simple extractive summary fallback
            sentences = text.split('.')[:2]
            return '. '.join(sentences) + '.'
        
        prompt = f"Summarize this in {max_length} words or less for someone with cognitive accessibility needs:\n\n{text}"
        return self.generate(prompt, context="see")
    
    def simplify(self, text: str, reading_level: str = "grade_5") -> str:
        """Simplify complex text."""
        if not self._available:
            # Basic simplification: shorter sentences, simpler words
            return text.replace("utilize", "use").replace("implement", "do").replace("approximately", "about")
        
        prompt = f"Rewrite this at {reading_level} reading level. Keep all key information:\n\n{text}"
        return self.generate(prompt, context="learn")
    
    def translate_sign_description(self, gesture_description: str, target: str = "text") -> str:
        """Convert between sign descriptions and spoken language."""
        if not self._available:
            if target == "text":
                return f"The sign '{gesture_description}' typically means the corresponding letter or word in ASL."
            return f"To sign '{gesture_description}', use the appropriate handshape and movement."
        
        if target == "text":
            prompt = f"A person is making this sign: '{gesture_description}'. What does it mean in English?"
        else:
            prompt = f"How would you express '{gesture_description}' in American Sign Language? Describe the handshape, movement, and location."
        return self.generate(prompt, context="sign")
    
    def generate_lesson_plan(self, topic: str, user_profile: dict) -> dict:
        """Generate personalized lesson based on user profile."""
        if not self._available:
            return {
                "objective": f"Learn {topic}",
                "activities": ["Watch demonstration", "Practice with feedback", "Apply in context"],
                "assessment": "Self-check quiz"
            }
        
        style = user_profile.get("learning_style", "visual")
        pace = user_profile.get("learning_pace", "normal")
        
        prompt = f"""Create a {style}-focused lesson on "{topic}" for a {pace}-paced learner.
        Include: 1) Objective, 2) 3 activities, 3) Assessment method.
        Format as JSON with keys: objective, activities (list), assessment."""
        
        response = self.generate(prompt, context="learn", temperature=0.5)
        try:
            return json.loads(response)
        except:
            return {
                "objective": f"Learn {topic}",
                "activities": ["Watch demonstration", "Practice with feedback", "Apply in context"],
                "assessment": "Self-check quiz"
            }
    
    def analyze_sentiment(self, text: str) -> str:
        """Simple sentiment for adaptive responses."""
        if not self._available:
            # Rule-based sentiment
            text_lower = text.lower()
            if any(w in text_lower for w in ["happy", "good", "great", "love", "excited", "awesome", "fantastic"]):
                return "happy"
            elif any(w in text_lower for w in ["sad", "bad", "upset", "sorry", "cry", "depressed", "unhappy"]):
                return "sad"
            elif any(w in text_lower for w in ["angry", "frustrated", "mad", "hate", "annoyed", "furious", "pissed"]):
                return "frustrated"
            elif any(w in text_lower for w in ["confused", "lost", "unclear", "don't understand", "what", "huh", "?", "confusing"]):
                return "confused"
            return "neutral"
        
        prompt = f"Classify sentiment as happy, sad, frustrated, confused, or neutral: '{text}'"
        result = self.generate(prompt, context="connect", temperature=0.3, max_tokens=20)
        return result.strip().lower()

nlp_toolkit = NLPToolkit()