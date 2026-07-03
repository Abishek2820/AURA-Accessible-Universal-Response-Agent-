"""
AURA Social Accessibility Agent (Tab 5)
Break communication barriers in group settings
"""
import os
import json
import streamlit as st
from datetime import datetime

from .context_db import context_db
from .vision_utils import vision_toolkit
from .voice_utils import voice_toolkit
from .nlp_utils import nlp_toolkit
from .agents import event_bus

class ConnectAgent:
    """Multi-person accessible communication facilitator."""
    
    def __init__(self):
        self.participants = []
        self.active_modes = {
            "sign_interpreter": False,
            "live_captions": False,
            "voice_translation": False,
            "emotion_awareness": False
        }
    
    def add_participant(self, name: str, abilities: dict) -> dict:
        """Register someone with their accessibility needs."""
        profile = {
            "name": name,
            "can_hear": abilities.get("hear", True),
            "can_speak": abilities.get("speak", True),
            "can_see": abilities.get("see", True),
            "knows_sign": abilities.get("sign", False),
            "preferred_language": abilities.get("language", "en"),
            "joined_at": datetime.now().isoformat()
        }
        self.participants.append(profile)
        return profile
    
    def generate_accessibility_matrix(self) -> dict:
        """Determine what bridges each pair needs."""
        matrix = {}
        for i, p1 in enumerate(self.participants):
            for j, p2 in enumerate(self.participants):
                if i >= j:
                    continue
                
                needs = []
                if not p1['can_hear'] and p2['can_speak']:
                    needs.append("captions_for_p1")
                if not p2['can_hear'] and p1['can_speak']:
                    needs.append("captions_for_p2")
                if not p1['can_speak'] and p2['can_hear']:
                    needs.append("tts_for_p1")
                if not p2['can_speak'] and p1['can_hear']:
                    needs.append("tts_for_p2")
                if p1['knows_sign'] and not p2['knows_sign']:
                    needs.append("sign_interpret_p1_to_p2")
                
                matrix[f"{p1['name']} ↔ {p2['name']}"] = needs
        
        return matrix
    
    def facilitate_conversation(self, message: str, sender: str, modality: str) -> list:
        """Convert message into all needed formats."""
        outputs = []
        
        # Get sender profile
        sender_profile = next((p for p in self.participants if p['name'] == sender), None)
        if not sender_profile:
            return []
        
        # Determine who needs what
        for participant in self.participants:
            if participant['name'] == sender:
                continue
            
            needs = []
            
            # Hearing impairment: provide text
            if not participant['can_hear']:
                needs.append({
                    "to": participant['name'],
                    "format": "text",
                    "content": message
                })
            
            # Visual impairment: provide audio
            if not participant['can_see'] and modality == "text":
                audio = voice_toolkit.text_to_speech(message)
                needs.append({
                    "to": participant['name'],
                    "format": "audio",
                    "content": audio
                })
            
            # Language barrier: translate
            if participant['preferred_language'] != sender_profile.get('preferred_language', 'en'):
                prompt = f"Translate to {participant['preferred_language']}:\n\n{message}"
                translated = nlp_toolkit.generate(prompt, context="connect")
                needs.append({
                    "to": participant['name'],
                    "format": f"text_{participant['preferred_language']}",
                    "content": translated
                })
            
            # Sign language user: convert to sign description
            if participant['knows_sign'] and not participant['can_hear']:
                sign_desc = nlp_toolkit.translate_sign_description(message, target="sign")
                needs.append({
                    "to": participant['name'],
                    "format": "sign_description",
                    "content": sign_desc
                })
            
            outputs.extend(needs)
        
        # Log conversation
        context_db.log_conversation(
            tab="connect",
            role=sender,
            message=message,
            sentiment=nlp_toolkit.analyze_sentiment(message)
        )
        
        return outputs
    
    def render_tab(self):
        """Streamlit UI for Connect tab."""
        st.header("🤝 Social Accessibility")
        
        # Participant setup
        st.subheader("Participants")
        
        with st.expander("Add Participant"):
            name = st.text_input("Name")
            col1, col2, col3, col4 = st.columns(4)
            can_hear = col1.checkbox("Can Hear", value=True)
            can_speak = col2.checkbox("Can Speak", value=True)
            can_see = col3.checkbox("Can See", value=True)
            knows_sign = col4.checkbox("Knows Sign Language")
            language = st.selectbox("Preferred Language", ["en", "es", "fr", "de", "zh"])
            
            if st.button("Add") and name:
                self.add_participant(name, {
                    "hear": can_hear,
                    "speak": can_speak,
                    "see": can_see,
                    "sign": knows_sign,
                    "language": language
                })
                st.success(f"Added {name}")
        
        # Show participants
        if self.participants:
            st.write("**Current participants:**")
            for p in self.participants:
                abilities = []
                if p['can_hear']: abilities.append("👂")
                if p['can_speak']: abilities.append("🗣️")
                if p['can_see']: abilities.append("👁️")
                if p['knows_sign']: abilities.append("✋")
                st.write(f"• {p['name']} ({p['preferred_language']}) {' '.join(abilities)}")
            
            # Accessibility matrix
            st.subheader("Required Accessibility Bridges")
            matrix = self.generate_accessibility_matrix()
            for pair, needs in matrix.items():
                if needs:
                    st.write(f"**{pair}:**")
                    for need in needs:
                        st.write(f"  → {need.replace('_', ' ').title()}")
                else:
                    st.write(f"**{pair}:** No barriers! ✅")
            
            # Conversation simulation
            st.markdown("---")
            st.subheader("Simulate Conversation")
            
            sender = st.selectbox("From", [p['name'] for p in self.participants])
            message = st.text_input("Message")
            modality = st.selectbox("Sent via", ["text", "voice", "sign"])
            
            if st.button("Send") and message:
                outputs = self.facilitate_conversation(message, sender, modality)
                
                st.subheader("Accessibility Outputs")
                for out in outputs:
                    with st.container():
                        st.write(f"**To {out['to']}** via {out['format']}")
                        if out['format'] == 'audio':
                            st.audio(out['content'])
                        else:
                            st.write(out['content'])
            
            # Real-time session
            st.markdown("---")
            st.subheader("Start Accessible Session")
            st.info("This would activate all agents simultaneously:")
            st.write("• Sign tab watches for sign language")
            st.write("• Speak tab transcribes speech")
            st.write("• See tab monitors attention")
            st.write("• All outputs routed to appropriate participants")

connect_agent = ConnectAgent()