"""
AURA Visual Assistant Agent (Tab 2)
Real-time scene description for blind/low-vision users
"""
import os
import cv2
import numpy as np
from PIL import Image
import streamlit as st
from datetime import datetime

from .context_db import context_db
from .vision_utils import vision_toolkit
from .voice_utils import voice_toolkit
from .nlp_utils import nlp_toolkit
from .agents import event_bus


class SeeAgent:
    """Visual scene understanding and description."""
    
    def __init__(self):
        self.yolo = None  # Lazy load
        self.depth_model = None  # Lazy load
        self.last_description = ""
        self.description_interval = 5  # seconds between auto-descriptions
    
    def load_yolo(self):
        """Lazy-load YOLO for object detection."""
        if self.yolo is None:
            from ultralytics import YOLO
            self.yolo = YOLO('yolov8n.pt')
        return self.yolo
    
    def describe_scene(self, image: np.ndarray, detail_level: str = "standard") -> dict:
        """Generate rich scene description."""
        # Object detection
        yolo = self.load_yolo()
        results = yolo(image, verbose=False)
        
        objects = []
        person_count = 0
        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                name = yolo.names[cls]
                if conf > 0.5:
                    objects.append({
                        "name": name,
                        "confidence": conf,
                        "position": self._describe_position(box.xyxy[0], image.shape)
                    })
                    if name == "person":
                        person_count += 1
        
        # Get dominant colors for mood
        colors = vision_toolkit.get_dominant_colors(image)
        mood = self._infer_mood_from_colors(colors)
        
        # Attention check
        attention = vision_toolkit.detect_attention(image)
        
        # Generate natural description via LLM
        object_list = ", ".join([o['name'] for o in objects[:8]])
        prompt = f"""Describe this scene for a blind person. Objects detected: {object_list}. 
        {person_count} people present. Mood appears {mood}.
        Keep it concise (2-3 sentences), vivid, and actionable."""
        
        description = nlp_toolkit.generate(prompt, context="see")
        
        # Log to context
        context_db.log_scene(description, objects, mood)
        
        # Publish events for other tabs
        for obj in objects:
            event_bus.publish("object_detected", {
                "object": obj['name'],
                "confidence": obj['confidence'],
                "position": obj['position']
            })
        
        return {
            "description": description,
            "objects": objects,
            "person_count": person_count,
            "mood": mood,
            "attention": attention,
            "timestamp": datetime.now().isoformat()
        }
    
    def _describe_position(self, bbox, img_shape) -> str:
        """Convert bounding box to relative position description."""
        h, w = img_shape[:2]
        x1, y1, x2, y2 = bbox
        center_x = (x1 + x2) / 2 / w
        center_y = (y1 + y2) / 2 / h
        
        h_pos = "left" if center_x < 0.33 else "center" if center_x < 0.66 else "right"
        v_pos = "top" if center_y < 0.33 else "middle" if center_y < 0.66 else "bottom"
        
        return f"{v_pos} {h_pos}"
    
    def _infer_mood_from_colors(self, colors: list) -> str:
        """Simple mood from dominant colors."""
        # Placeholder - would use proper color psychology model
        return "neutral"
    
    def read_text_in_scene(self, image: np.ndarray) -> list:
        """OCR for reading signs, labels, etc."""
        try:
            import easyocr
            reader = easyocr.Reader(['en'], gpu=False, verbose=False)
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = reader.readtext(rgb)
            
            texts = []
            for (bbox, text, conf) in results:
                if conf > 0.4:
                    texts.append({
                        "text": text,
                        "confidence": conf,
                        "position": self._describe_position(bbox[0], image.shape)
                    })
            return texts
        except Exception as e:
            return [{"text": f"OCR error: {e}", "confidence": 0}]
    
    def render_tab(self):
        """Streamlit UI for See tab."""
        st.header("👁️ Visual Assistant")
        
        mode = st.radio("Mode", ["Describe Scene", "Read Text", "Navigation Aid", "Attention Check"])
        
        camera_input = st.camera_input("Point camera at scene")
        
        if camera_input:
            image = Image.open(camera_input)
            img_array = np.array(image)
            cv_image = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
            
            if mode == "Describe Scene":
                with st.spinner("Analyzing scene..."):
                    result = self.describe_scene(cv_image)
                
                st.subheader("Scene Description")
                st.write(result['description'])
                
                col1, col2, col3 = st.columns(3)
                col1.metric("People", result['person_count'])
                col2.metric("Objects", len(result['objects']))
                col3.metric("Mood", result['mood'])
                
                # Text-to-speech
                if st.button("🔊 Read Description Aloud"):
                    audio = voice_toolkit.text_to_speech(result['description'])
                    st.audio(audio)
                
                # Show detected objects
                with st.expander("Detected Objects"):
                    for obj in result['objects']:
                        st.write(f"• {obj['name']} ({obj['confidence']:.2f}) - {obj['position']}")
            
            elif mode == "Read Text":
                with st.spinner("Reading text..."):
                    texts = self.read_text_in_scene(cv_image)
                
                if texts:
                    st.subheader("Text Found")
                    for t in texts:
                        st.write(f"• **{t['text']}** (at {t['position']})")
                    
                    all_text = " ".join([t['text'] for t in texts])
                    if st.button("🔊 Read All Text"):
                        audio = voice_toolkit.text_to_speech(all_text)
                        st.audio(audio)
                else:
                    st.info("No text detected")
            
            elif mode == "Navigation Aid":
                st.info("Navigation mode: Describe obstacles and paths")
                # Would use depth estimation + obstacle detection
                # Placeholder for MiDaS integration
            
            elif mode == "Attention Check":
                attention = vision_toolkit.detect_attention(cv_image)
                if attention['looking_at_screen']:
                    st.success(f"✅ Looking at screen ({attention['confidence']:.0%} confidence)")
                else:
                    st.warning("⚠️ Attention not detected on screen")


see_agent = SeeAgent()