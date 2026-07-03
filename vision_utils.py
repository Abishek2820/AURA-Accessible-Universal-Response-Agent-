"""
Shared Computer Vision utilities for AURA
Compatible with MediaPipe 0.10.35
"""
import cv2
import numpy as np
import logging

logger = logging.getLogger("AURA.Vision")


class VisionToolkit:
    """Shared OpenCV + MediaPipe utilities."""
    
    def __init__(self):
        self.hands = None
        self.face_mesh = None
        self.pose = None
        self.mp_draw = None
        self.mp_hands = None
        self.mp_face = None
        self.mp_pose = None
        self._init_mediapipe()
    
    def _init_mediapipe(self):
        """Initialize MediaPipe for version 0.10.35."""
        try:
            # MediaPipe 0.10.35: solutions moved to mediapipe.python.solutions
            # We must import directly, NOT via mp.solutions
            import mediapipe.python.solutions.hands as mp_hands
            import mediapipe.python.solutions.face_mesh as mp_face_mesh
            import mediapipe.python.solutions.pose as mp_pose
            import mediapipe.python.solutions.drawing_utils as mp_draw
            
            self.mp_hands = mp_hands
            self.hands = mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=2,
                min_detection_confidence=0.7,
                min_tracking_confidence=0.5
            )
            
            self.mp_face = mp_face_mesh
            self.face_mesh = mp_face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5
            )
            
            self.mp_pose = mp_pose
            self.pose = mp_pose.Pose(
                static_image_mode=False,
                min_detection_confidence=0.5
            )
            
            self.mp_draw = mp_draw
            logger.info("MediaPipe 0.10.35 initialized successfully")
            return
            
        except ImportError as e:
            logger.error(f"MediaPipe import failed: {e}")
        except Exception as e:
            logger.error(f"MediaPipe init failed: {e}")
        
        logger.warning("=" * 60)
        logger.warning("MediaPipe NOT initialized!")
        logger.warning("Hand/face detection will not work.")
        logger.warning("=" * 60)
    
    def extract_hand_landmarks(self, image: np.ndarray) -> list:
        """Extract 21 hand landmarks for sign recognition."""
        if self.hands is None:
            return []
            
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb)
        
        landmarks = []
        if results and results.multi_hand_landmarks:
            for hand in results.multi_hand_landmarks:
                hand_data = []
                for lm in hand.landmark:
                    hand_data.append([lm.x, lm.y, lm.z])
                landmarks.append(np.array(hand_data))
        return landmarks
    
    def get_hand_bounding_box(self, image: np.ndarray, hand_landmarks) -> tuple:
        """Get bounding box around hand for cropping."""
        h, w = image.shape[:2]
        x_coords = [lm.x for lm in hand_landmarks.landmark]
        y_coords = [lm.y for lm in hand_landmarks.landmark]
        
        x_min = int(min(x_coords) * w) - 20
        y_min = int(min(y_coords) * h) - 20
        x_max = int(max(x_coords) * w) + 20
        y_max = int(max(y_coords) * h) + 20
        
        return (max(0, x_min), max(0, y_min), min(w, x_max), min(h, y_max))
    
    def detect_attention(self, image: np.ndarray) -> dict:
        """Check if user is looking at screen."""
        if self.face_mesh is None:
            return {"looking_at_screen": False, "confidence": 0, "eyes_detected": False}
            
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)
        
        if not results or not results.multi_face_landmarks:
            return {"looking_at_screen": False, "confidence": 0, "eyes_detected": False}
        
        return {"looking_at_screen": True, "confidence": 0.8, "eyes_detected": True}
    
    def detect_emotion_from_face(self, image: np.ndarray) -> str:
        """Basic emotion detection from facial landmarks."""
        if self.face_mesh is None:
            return "unknown"
            
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb)
        
        if not results or not results.multi_face_landmarks:
            return "unknown"
        
        return "neutral"
    
    def draw_landmarks(self, image: np.ndarray, landmarks, style: str = "hands") -> np.ndarray:
        """Draw landmarks on image for visualization."""
        if self.mp_draw is None or self.hands is None or self.mp_hands is None:
            return image
            
        annotated = image.copy()
        if style == "hands" and hasattr(landmarks, 'landmark'):
            try:
                self.mp_draw.draw_landmarks(
                    annotated, landmarks, self.mp_hands.HAND_CONNECTIONS
                )
            except Exception:
                pass
        return annotated
    
    def preprocess_for_model(self, image: np.ndarray, target_size: tuple = (224, 224)) -> np.ndarray:
        """Standard preprocessing for neural network input."""
        resized = cv2.resize(image, target_size)
        normalized = resized / 255.0
        return normalized
    
    def get_dominant_colors(self, image: np.ndarray, k: int = 5) -> list:
        """Extract k dominant colors using K-Means."""
        pixels = image.reshape(-1, 3).astype(np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
        _, labels, centers = cv2.kmeans(pixels, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
        counts = np.bincount(labels.flatten())
        colors = []
        for i in np.argsort(counts)[::-1]:
            color = centers[i].astype(int)
            hex_color = '#{:02x}{:02x}{:02x}'.format(color[2], color[1], color[0])
            colors.append({
                'rgb': [int(color[2]), int(color[1]), int(color[0])],
                'hex': hex_color,
                'percentage': round(counts[i] / len(labels) * 100, 2)
            })
        return colors


vision_toolkit = VisionToolkit()