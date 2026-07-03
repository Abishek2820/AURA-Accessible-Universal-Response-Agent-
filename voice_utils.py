"""
Shared Voice Processing utilities for AURA
Used by: Sign, Speak, Learn, Connect tabs
"""
import os
import numpy as np
import logging
from typing import Optional

logger = logging.getLogger("AURA.Voice")


class VoiceToolkit:
    """Shared Whisper + Piper utilities with robust TTS fallbacks."""
    
    def __init__(self):
        self.sample_rate = 16000
        self.whisper_model = None  # Lazy load
        self.piper_model = None    # Lazy load
        self.voice_profiles_dir = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), 
            "data", "voice_profiles"
        )
        os.makedirs(self.voice_profiles_dir, exist_ok=True)
        self._tts_available = None  # Cache TTS availability check
    
    def load_whisper(self, model_size: str = "base"):
        """Lazy-load Whisper model."""
        if self.whisper_model is None:
            import whisper
            logger.info(f"Loading Whisper {model_size}...")
            self.whisper_model = whisper.load_model(model_size)
        return self.whisper_model
    
    def transcribe(self, audio_path: str, language: str = "en") -> dict:
        """Speech-to-text using local Whisper."""
        import whisper
        
        model = self.load_whisper()
        audio = whisper.load_audio(audio_path)
        audio = whisper.pad_or_trim(audio)
        
        mel = whisper.log_mel_spectrogram(audio).to(model.device)
        
        # Detect language
        _, probs = model.detect_language(mel)
        detected_lang = max(probs, key=probs.get)
        
        # Decode
        options = whisper.DecodingOptions(language=language)
        result = whisper.decode(model, mel, options)
        
        return {
            "text": result.text,
            "language": detected_lang,
            "confidence": result.avg_logprob
        }
    
    def transcribe_from_microphone(self, duration: int = 5) -> dict:
        """Record from mic and transcribe."""
        import sounddevice as sd
        import soundfile as sf
        import tempfile
        
        logger.info(f"Recording for {duration} seconds...")
        audio = sd.rec(int(duration * self.sample_rate), 
                      samplerate=self.sample_rate, 
                      channels=1, 
                      dtype=np.float32)
        sd.wait()
        
        # Save to temp file
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            sf.write(f.name, audio, self.sample_rate)
            temp_path = f.name
        
        result = self.transcribe(temp_path)
        os.remove(temp_path)
        return result
    
    def text_to_speech(self, text: str, voice_id: str = "default", output_path: Optional[str] = None) -> str:
        """Text-to-speech with multiple fallback strategies."""
        if not text or not text.strip():
            logger.warning("Empty text provided to TTS")
            return ""
        
        if output_path is None:
            import tempfile
            output_path = os.path.join(tempfile.gettempdir(), "aura_tts.wav")
        
        # Try Piper first (best quality, local)
        try:
            return self._piper_tts(text, output_path)
        except Exception as e:
            logger.warning(f"Piper TTS failed: {e}")
        
        # Try gTTS (Google, requires internet)
        try:
            return self._gtts_tts(text, output_path)
        except Exception as e:
            logger.warning(f"gTTS failed: {e}")
        
        # Try pyttsx3 (system voices)
        try:
            return self._pyttsx3_tts(text, output_path)
        except Exception as e:
            logger.warning(f"pyttsx3 failed: {e}")
        
        # Last resort: create silent/placeholder audio
        logger.error("All TTS methods failed")
        return self._silent_placeholder(output_path)
    
    def _piper_tts(self, text: str, output_path: str) -> str:
        """Piper TTS - high quality local synthesis."""
        from piper import PiperVoice
        
        if self.piper_model is None:
            # Look for voice models in multiple locations
            model_paths = [
                os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "piper-voices", "en_US-lessac-medium.onnx"),
                os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "piper-voices", "en_US-lessac-low.onnx"),
                os.path.join(os.path.expanduser("~"), ".local", "share", "piper", "en_US-lessac-medium.onnx"),
                "/usr/share/piper-voices/en_US-lessac-medium.onnx",
            ]
            
            model_path = None
            for path in model_paths:
                if os.path.exists(path):
                    model_path = path
                    break
            
            if model_path is None:
                raise FileNotFoundError("No Piper voice model found. Run: python -m piper.download --voice en_US-lessac-medium")
            
            config_path = model_path.replace(".onnx", ".onnx.json")
            self.piper_model = PiperVoice.load(model_path, config_path)
        
        with open(output_path, "wb") as f:
            self.piper_model.synthesize(text, f)
        
        return output_path
    
    def _gtts_tts(self, text: str, output_path: str) -> str:
        """Google Text-to-Speech fallback."""
        from gtts import gTTS
        tts = gTTS(text=text, lang='en', slow=False)
        tts.save(output_path)
        return output_path
    
    def _pyttsx3_tts(self, text: str, output_path: str) -> str:
        """System TTS fallback using pyttsx3."""
        import pyttsx3
        import tempfile
        
        engine = pyttsx3.init()
        engine.setProperty('rate', 150)  # Speed
        engine.setProperty('volume', 1.0)  # Volume
        
        # Try to use a better voice if available
        voices = engine.getProperty('voices')
        for voice in voices:
            if 'english' in voice.name.lower() or 'en' in voice.id.lower():
                engine.setProperty('voice', voice.id)
                break
        
        engine.save_to_file(text, output_path)
        engine.runAndWait()
        return output_path
    
    def _silent_placeholder(self, output_path: str) -> str:
        """Create a silent audio file as last resort."""
        import soundfile as sf
        import numpy as np
        
        # 1 second of silence
        silence = np.zeros(self.sample_rate, dtype=np.float32)
        sf.write(output_path, silence, self.sample_rate)
        return output_path
    
    def extract_voice_embedding(self, audio_path: str) -> np.ndarray:
        """Extract speaker embedding for voice profiling."""
        import whisper
        import torch
        
        model = self.load_whisper()
        audio = whisper.load_audio(audio_path)
        audio = whisper.pad_or_trim(audio)
        
        mel = whisper.log_mel_spectrogram(audio).to(model.device)
        with torch.no_grad():
            features = model.encoder(mel)
        
        # Average pool to get utterance-level embedding
        embedding = features.mean(dim=(0, 1)).cpu().numpy()
        return embedding
    
    def play_audio(self, audio_path: str):
        """Play audio file."""
        import sounddevice as sd
        import soundfile as sf
        
        data, sr = sf.read(audio_path)
        sd.play(data, sr)
        sd.wait()


voice_toolkit = VoiceToolkit()