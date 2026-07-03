"""
AURA Adaptive Education Agent (Tab 4)
Personalized lessons using vision + voice + sign progress
"""
import os
import json
import time
import streamlit as st
from datetime import datetime

from .context_db import context_db
from .vision_utils import vision_toolkit
from .voice_utils import voice_toolkit
from .nlp_utils import nlp_toolkit
from .agents import event_bus

class LearnAgent:
    """Adaptive learning with multi-modal assessment."""
    
    def __init__(self):
        self.current_lesson = None
        self.lesson_start_time = None
        self.assessment_results = []
    
    def create_lesson(self, topic: str, modality: str = "adaptive") -> dict:
        """Generate personalized lesson plan."""
        profile = context_db.get_profile()
        learning_style = profile.get("learning_style", "visual")
        pace = profile.get("learning_pace", "normal")
        
        # Get weak areas from context
        stats = context_db.get_learning_stats()
        weak_areas = stats.get("recent_weak_areas", [])
        
        # Generate lesson via LLM
        lesson = nlp_toolkit.generate_lesson_plan(topic, profile)
        
        # Adapt based on weak areas
        if topic in weak_areas:
            lesson['difficulty'] = "remedial"
            lesson['extra_practice'] = True
        
        self.current_lesson = lesson
        self.lesson_start_time = time.time()
        
        return lesson
    
    def assess_sign_knowledge(self, target_gesture: str, camera_input) -> float:
        """Test if user can perform a sign correctly."""
        # Would use sign agent's recognition
        # Placeholder: manual confirmation
        return 0.8  # Placeholder score
    
    def assess_voice_knowledge(self, target_word: str, audio_input) -> float:
        """Test pronunciation via STT accuracy."""
        result = voice_toolkit.transcribe(audio_input)
        similarity = self._text_similarity(result['text'], target_word)
        return similarity
    
    def _text_similarity(self, a: str, b: str) -> float:
        """Simple text similarity."""
        from difflib import SequenceMatcher
        return SequenceMatcher(None, a.lower(), b.lower()).ratio()
    
    def assess_visual_attention(self, camera_input) -> float:
        """Check if user is paying attention via See agent."""
        # Would use attention detection
        return 0.9  # Placeholder
    
    def complete_lesson(self, scores: dict) -> dict:
        """Finish lesson and log results."""
        duration = time.time() - self.lesson_start_time if self.lesson_start_time else 0
        
        avg_score = sum(scores.values()) / len(scores) if scores else 0
        
        context_db.log_lesson(
            topic=self.current_lesson.get('objective', 'unknown'),
            score=avg_score,
            duration=int(duration),
            modality="mixed"
        )
        
        # Check for struggle
        if avg_score < 0.6:
            event_bus.publish("learning_struggle", {
                "topic": self.current_lesson.get('objective'),
                "score": avg_score
            })
        
        return {
            "score": avg_score,
            "duration": duration,
            "passed": avg_score > 0.7,
            "next_steps": self._suggest_next_steps(avg_score)
        }
    
    def _suggest_next_steps(self, score: float) -> list:
        """Suggest follow-up based on performance."""
        if score > 0.9:
            return ["Advance to next topic", "Try teaching someone else"]
        elif score > 0.7:
            return ["Practice weak areas", "Review key concepts"]
        else:
            return ["Repeat lesson at slower pace", "Try different learning modality"]
    
    def render_tab(self):
        """Streamlit UI for Learn tab."""
        st.header("📚 Adaptive Education")
        
        # Show learning stats
        stats = context_db.get_learning_stats()
        col1, col2, col3 = st.columns(3)
        col1.metric("Lessons Completed", stats['total_lessons'])
        col2.metric("Average Score", f"{stats['avg_score']:.0%}")
        col3.metric("Preferred Style", stats['preferred_modality'].title())
        
        st.markdown("---")
        
        # Lesson creation
        topic = st.text_input("What do you want to learn?")
        modality = st.selectbox("Preferred modality", 
                               ["adaptive", "visual", "auditory", "kinesthetic", "text"])
        
        if st.button("Generate Lesson") and topic:
            lesson = self.create_lesson(topic, modality)
            
            st.subheader(f"Lesson: {lesson['objective']}")
            st.write("**Activities:**")
            for i, activity in enumerate(lesson['activities'], 1):
                st.write(f"{i}. {activity}")
            
            st.write(f"**Assessment:** {lesson['assessment']}")
            
            # Interactive lesson flow
            st.markdown("---")
            st.subheader("Lesson Progress")
            
            # Activity 1: Visual (See tab integration)
            if st.checkbox("✅ Activity 1: Watch demonstration"):
                st.info("Would show video or activate See tab for live demo")
            
            # Activity 2: Practice (Sign tab integration)
            if st.checkbox("✅ Activity 2: Practice gesture"):
                st.info("Would activate camera for sign practice")
                # camera_input = st.camera_input("Show the sign")
                # if camera_input:
                #     score = self.assess_sign_knowledge("A", camera_input)
            
            # Activity 3: Apply (Speak tab integration)
            if st.checkbox("✅ Activity 3: Say it aloud"):
                st.info("Would record and assess pronunciation")
            
            # Completion
            if st.button("Complete Lesson"):
                scores = {"visual": 0.9, "practice": 0.8, "speaking": 0.7}  # Placeholder
                result = self.complete_lesson(scores)
                
                if result['passed']:
                    st.success(f"🎉 Lesson passed! Score: {result['score']:.0%}")
                else:
                    st.warning(f"Lesson needs review. Score: {result['score']:.0%}")
                
                st.write("**Next steps:**")
                for step in result['next_steps']:
                    st.write(f"• {step}")

learn_agent = LearnAgent()