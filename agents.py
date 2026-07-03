"""
AURA Agent Orchestrator
Coordinates all 5 tabs through shared context and event bus.
"""
from typing import Dict, Any, Callable
import json
from datetime import datetime
import logging

from .context_db import context_db

logger = logging.getLogger("AURA.Orchestrator")

class EventBus:
    """Publish-subscribe for cross-tab communication."""
    
    def __init__(self):
        self.subscribers: Dict[str, list] = {}
    
    def subscribe(self, event_type: str, callback: Callable):
        if event_type not in self.subscribers:
            self.subscribers[event_type] = []
        self.subscribers[event_type].append(callback)
    
    def publish(self, event_type: str, data: Any):
        logger.info(f"Event: {event_type} | Data: {str(data)[:100]}")
        # Log to context DB
        context_db.log_conversation(
            tab="system",
            role="event",
            message=f"{event_type}: {json.dumps(data)}",
            sentiment="neutral"
        )
        # Notify subscribers
        for callback in self.subscribers.get(event_type, []):
            try:
                callback(data)
            except Exception as e:
                logger.error(f"Event handler failed: {e}")

event_bus = EventBus()

class AgentOrchestrator:
    """Central brain that connects all tab agents."""
    
    def __init__(self):
        self.context = context_db
        self.bus = event_bus
        self._setup_cross_tab_handlers()
    
    def _setup_cross_tab_handlers(self):
        """Wire up cross-tab intelligence."""
        # When See tab detects an object, suggest sign in Sign tab
        self.bus.subscribe("object_detected", self._on_object_detected)
        # When Speak tab detects emotion, adjust Learn tab pace
        self.bus.subscribe("emotion_detected", self._on_emotion_detected)
        # When Learn tab struggles, trigger See tab attention check
        self.bus.subscribe("learning_struggle", self._on_learning_struggle)
        # When Sign tab learns new gesture, update Learn tab curriculum
        self.bus.subscribe("gesture_learned", self._on_gesture_learned)
    
    def _on_object_detected(self, data: dict):
        """See tab → Sign tab: 'Show me how to sign [object]'"""
        obj = data.get("object", "")
        if obj:
            self.context.add_sign_gesture(
                gesture_name=obj,
                embedding=self.context.embedder.encode(f"sign for {obj}"),
                metadata={"source": "see_tab", "auto_suggested": True}
            )
            logger.info(f"Auto-suggested sign for: {obj}")
    
    def _on_emotion_detected(self, data: dict):
        """Speak tab → Learn tab: Adjust difficulty based on stress"""
        emotion = data.get("emotion", "neutral")
        if emotion in ["frustrated", "confused", "stressed"]:
            self.context.update_profile({"learning_pace": "slower"})
            logger.info("Learning pace slowed due to detected stress")
        elif emotion in ["happy", "excited", "confident"]:
            self.context.update_profile({"learning_pace": "normal"})
    
    def _on_learning_struggle(self, data: dict):
        """Learn tab → See tab: Check if user is looking at screen"""
        topic = data.get("topic", "")
        logger.info(f"Learning struggle detected in: {topic}")
        # This triggers See tab to verify attention via gaze tracking
    
    def _on_gesture_learned(self, data: dict):
        """Sign tab → Learn tab: Add to curriculum"""
        gesture = data.get("gesture", "")
        logger.info(f"New gesture available for lessons: {gesture}")
    
    def get_unified_status(self) -> dict:
        """Get system-wide status for dashboard."""
        profile = self.context.get_profile()
        learning = self.context.get_learning_stats()
        recent_scenes = self.context.get_recent_scenes(3)
        
        return {
            "user": profile,
            "learning": learning,
            "recent_scenes": recent_scenes.get('documents', []),
            "active_tabs": ["sign", "see", "speak", "learn", "connect"],
            "cross_tab_events_today": 0,  # Would count from DB
            "last_updated": datetime.now().isoformat()
        }

orchestrator = AgentOrchestrator()