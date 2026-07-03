"""
AURA Sign Language Agent (Tab 1)
Bidirectional: Sign→Voice and Voice→Sign(3D avatar)
"""
import os
import cv2
import numpy as np
import pickle
import tempfile

import logging
from typing import List, Dict, Tuple
from PIL import Image
import streamlit as st
from datetime import datetime

logger = logging.getLogger("AURA.Sign")

from .context_db import context_db
from .vision_utils import vision_toolkit
from .voice_utils import voice_toolkit
from .nlp_utils import nlp_toolkit
from .agents import event_bus

class SignAgent:
    """Sign language translation and learning agent."""
    
    def __init__(self):
        self.model_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "models", "sign_classifier.pkl"
        )
        self.classifier = None
        self.label_map = self._load_label_map()
        self.gesture_buffer = []
        self.buffer_size = 30  # 1 second at 30fps
        self.load_classifier()
    
    def _load_label_map(self) -> dict:
        """Map class indices to sign meanings for ASL MNIST."""
        # ASL MNIST has 24 classes: A-Y (no J, Z because they require motion)
        letters = list("ABCDEFGHIKLMNOPQRSTUVWXY")  # Note: no J, no Z
        return {i: label for i, label in enumerate(letters)}
    
    def load_classifier(self):
        """Load trained sign classifier or train on first run."""
        if os.path.exists(self.model_path):
            try:
                with open(self.model_path, 'rb') as f:
                    self.classifier = pickle.load(f)
                logger.info("Loaded sign classifier from disk")
            except Exception as e:
                logger.warning(f"Could not load classifier: {e}")
                self.classifier = None
        else:
            logger.info("No classifier found, will use demo mode")
            self.classifier = None
    
    def recognize_frame(self, image: np.ndarray) -> dict:
        """Recognize sign from video frame with hand detection."""
        landmarks = vision_toolkit.extract_hand_landmarks(image)
        
        if not landmarks:
            return {
                "gesture": "no_hand",
                "confidence": 0,
                "landmarks": None,
                "buffer_size": 0,
                "hand_detected": False
            }
        
        # Hand detected - use first hand
        hand = landmarks[0]
        self.gesture_buffer.append(hand)
        if len(self.gesture_buffer) > self.buffer_size:
            self.gesture_buffer.pop(0)
        
        # If classifier available, use it
        if self.classifier is not None:
            features = hand.flatten().reshape(1, -1)
            try:
                prediction = self.classifier.predict(features)[0]
                confidence = np.max(self.classifier.predict_proba(features))
                gesture = self.label_map.get(prediction, "unknown")
            except Exception as e:
                logger.warning(f"Classifier prediction failed: {e}")
                gesture = "unknown"
                confidence = 0.5
        else:
            # Demo mode: show hand is detected but can't classify
            gesture = "hand_detected"
            confidence = 0.95
        
        return {
            "gesture": gesture,
            "confidence": confidence,
            "landmarks": hand.tolist(),
            "buffer_size": len(self.gesture_buffer),
            "hand_detected": True
        }
    
    def gesture_to_speech(self, gesture: str) -> str:
        """Convert recognized sign to spoken text."""
        if gesture in ["no_hand", "unknown", "unclear", "NOTHING", "hand_detected"]:
            return ""
        
        # Convert sign label to word
        word = gesture if gesture == "SPACE" else gesture.lower()
        
        # Use NLP to form proper sentence
        if len(word) == 1 and word.isalpha():
            # Single letter - might be spelling
            return word
        else:
            return word
    
    def render_tab(self):
        """Streamlit UI for Sign tab."""
        st.header("✋ Sign Language Translator")
        
        # Check MediaPipe status
        if vision_toolkit.hands is None:
            st.error("⚠️ MediaPipe not initialized. Hand detection unavailable.")
            st.info("**Fix:** Run `pip install mediapipe==0.10.11` or check your installation.")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.subheader("Camera Feed")
            camera_input = st.camera_input("Show a sign gesture")
            
            if camera_input:
                image = Image.open(camera_input)
                img_array = np.array(image)
                
                # Convert RGB to BGR for OpenCV
                cv_image = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
                
                # Recognize
                result = self.recognize_frame(cv_image)
                
                # Draw landmarks if hand detected
                # In sign_agent.py, in the render_tab method, REPLACE this block:

                # Draw landmarks if hand detected
                if result['hand_detected']:
                    landmarks_list = vision_toolkit.extract_hand_landmarks(cv_image)
                    if landmarks_list:
                        # REMOVE THESE LINES:
                        # import mediapipe as mp
                        # mp_hands = mp.solutions.hands
                        # hand_landmarks = mp_hands.HandLandmark
                        
                        # Keep only this manual drawing:
                        annotated = cv_image.copy()
                        h, w = annotated.shape[:2]
                        for lm in landmarks_list[0]:
                            cx, cy = int(lm[0] * w), int(lm[1] * h)
                            cv2.circle(annotated, (cx, cy), 5, (0, 255, 0), -1)
                        st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), 
                                caption=f"Detected: {result['gesture']} ({result['confidence']:.2f})")
                else:
                    st.image(image, caption="No hand detected - show your hand to the camera")
                
                st.metric("Recognized Sign", result['gesture'])
                st.metric("Confidence", f"{result['confidence']:.2%}")
                
                if not result['hand_detected']:
                    st.warning("👋 No hand detected. Make sure your hand is clearly visible and well-lit.")
        
        with col2:
            st.subheader("Translation Output")
            
            if camera_input and result['hand_detected'] and result['gesture'] not in ["no_hand", "unknown", "hand_detected"]:
                word = self.gesture_to_speech(result['gesture'])
                st.success(f"**{word}**")
                
                # Text-to-speech
                if st.button("🔊 Speak This"):
                    with st.spinner("Generating speech..."):
                        audio_path = voice_toolkit.text_to_speech(word)
                        if audio_path:
                            st.audio(audio_path)
                        else:
                            st.error("TTS failed. Check voice model installation.")
                
                # Log to context
                try:
                    context_db.add_sign_gesture(
                        gesture_name=result['gesture'],
                        embedding=context_db.embedder.encode(word),
                        metadata={
                            "confidence": result['confidence'],
                            "source": "camera",
                            "timestamp": datetime.now().isoformat()
                        }
                    )
                    
                    # Publish event
                    event_bus.publish("gesture_learned", {
                        "gesture": result['gesture'],
                        "word": word
                    })
                except Exception as e:
                    logger.warning(f"Context logging failed: {e}")
            
            elif camera_input and result['gesture'] == "hand_detected":
                st.info("✋ Hand detected! Install ASL classifier model for letter recognition.")
            
            st.markdown("---")
            st.subheader("Learn Signs")
            
            # Show signs from context DB
            try:
                recent = context_db.sign_vocab.peek(limit=5)
                if recent['documents']:
                    st.write("Recently learned:")
                    for doc, meta in zip(recent['documents'], recent['metadatas']):
                        st.write(f"• {doc} (from {meta.get('source', 'unknown')})")
            except Exception:
                st.write("No signs learned yet.")
            
            # Practice mode
            practice_sign = st.selectbox("Practice this sign:", list(self.label_map.values())[:10])
            if practice_sign:
                try:
                    desc = nlp_toolkit.translate_sign_description(practice_sign, target="text")
                    st.info(desc)
                except Exception as e:
                    st.info(f"Practice the sign for '{practice_sign}'. Handshape: open palm, location: neutral space.")


sign_agent = SignAgent()