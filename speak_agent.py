"""
AURA Voice Interface Agent (Tab 3)
STT for deaf, TTS for mute, real-time translation, emotion detection
"""
import os
import tempfile
import numpy as np
import streamlit as st
from datetime import datetime

from .context_db import context_db
from .voice_utils import voice_toolkit
from .nlp_utils import nlp_toolkit
from .agents import event_bus


class SpeakAgent:
    """Voice processing and communication agent."""
    
    def __init__(self):
        self.conversation_history = []
        self.user_emotion = "neutral"
        self.voice_profile = None
    
    def transcribe_audio(self, audio_file) -> dict:
        """Convert audio to text."""
        # Save uploaded file temporarily
        temp_path = os.path.join(tempfile.gettempdir(), "uploaded_audio.wav")
        with open(temp_path, "wb") as f:
            f.write(audio_file.getvalue())
        
        result = voice_toolkit.transcribe(temp_path)
        
        # Analyze emotion from text
        emotion = nlp_toolkit.analyze_sentiment(result['text'])
        self.user_emotion = emotion
        
        # Publish emotion event
        event_bus.publish("emotion_detected", {
            "emotion": emotion,
            "text": result['text'],
            "confidence": result.get('confidence', 0)
        })
        
        return {
            "text": result['text'],
            "emotion": emotion,
            "language": result['language'],
            "confidence": result['confidence']
        }
    
    def speak_text(self, text: str, emotion: str = "neutral") -> str:
        """Convert text to speech with emotional tone."""
        # Adjust TTS based on emotion
        if emotion == "urgent":
            # Faster, louder
            pass
        
        audio_path = voice_toolkit.text_to_speech(text)
        return audio_path
    
    def translate_speech(self, audio_file, source_lang: str = "en", target_lang: str = "es") -> dict:
        """Speech-to-speech translation."""
        # Step 1: Transcribe
        transcription = self.transcribe_audio(audio_file)
        
        # Step 2: Translate text
        prompt = f"Translate from {source_lang} to {target_lang}:\n\n{transcription['text']}"
        translated = nlp_toolkit.generate(prompt, context="connect")
        
        # Step 3: Synthesize in target language
        # Note: Would need multi-language Piper voice
        audio_path = voice_toolkit.text_to_speech(translated)
        
        return {
            "original": transcription['text'],
            "translated": translated,
            "audio_path": audio_path
        }
    
    def create_voice_profile(self, audio_samples: list) -> dict:
        """Create personalized voice profile."""
        embeddings = []
        for sample in audio_samples:
            emb = voice_toolkit.extract_voice_embedding(sample)
            embeddings.append(emb)
        
        profile = {
            "embedding": np.mean(embeddings, axis=0).tolist(),
            "created": datetime.now().isoformat()
        }
        
        context_db.add_voice_profile("user", np.mean(embeddings, axis=0), profile)
        return profile
    
    def render_tab(self):
        """Streamlit UI for Speak tab."""
        st.header("🗣️ Voice Interface")
        
        mode = st.radio("Mode", [
            "Speech to Text (for Deaf/HoH)",
            "Text to Speech (for Mute)",
            "Voice Translation",
            "Emotion Analysis",
            "Voice Profile"
        ])
        
        if mode == "Speech to Text (for Deaf/HoH)":
            st.info("Upload audio or use microphone")
            
            audio_file = st.file_uploader("Upload audio", type=['wav', 'mp3', 'm4a'])
            
            if audio_file:
                with st.spinner("Transcribing..."):
                    result = self.transcribe_audio(audio_file)
                
                st.subheader("Transcription")
                st.write(f"**{result['text']}**")
                
                col1, col2 = st.columns(2)
                col1.metric("Detected Language", result['language'].upper())
                col2.metric("Confidence", f"{result['confidence']:.0%}")
                
                if result['emotion'] != "neutral":
                    st.info(f"Detected emotion: **{result['emotion']}**")
                
                # Visual waveform placeholder
                st.markdown("---")
                st.caption("Real-time transcription would show live text here")
        
        elif mode == "Text to Speech (for Mute)":
            text = st.text_area("Enter text to speak", height=100)
            
            if text:
                col1, col2 = st.columns(2)
                with col1:
                    if st.button("🔊 Generate Speech"):
                        audio = self.speak_text(text)
                        st.audio(audio)
                
                with col2:
                    emotion = st.selectbox("Tone", ["neutral", "happy", "sad", "urgent", "calm"])
                    if st.button(f"🔊 Speak {emotion}"):
                        audio = self.speak_text(text, emotion)
                        st.audio(audio)
        
        elif mode == "Voice Translation":
            st.info("Upload audio in one language, get speech in another")
            # Implementation similar to transcribe + translate + TTS
        
        elif mode == "Emotion Analysis":
            text = st.text_area("Analyze emotion in text", height=100)
            if text:
                emotion = nlp_toolkit.analyze_sentiment(text)
                st.write(f"Detected emotion: **{emotion}**")
                
                # Show all emotions from context
                recent = context_db.conversations.peek(limit=10)
                if recent['metadatas']:
                    emotions = [m['sentiment'] for m in recent['metadatas']]
                    from collections import Counter
                    st.write("Recent emotion distribution:", Counter(emotions))
        
        elif mode == "Voice Profile":
            st.info("Upload 3-5 voice samples to create your profile")
            # File uploader for multiple samples
            # Create profile button


speak_agent = SpeakAgent()