"""
Load and validate AURA configuration
"""
import os
import yaml
from typing import Dict, Any

CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "config.yaml"
)

class Config:
    """Singleton configuration loader."""
    
    _instance = None
    _config = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._load()
        return cls._instance
    
    def _load(self):
        """Load config from YAML."""
        if os.path.exists(CONFIG_PATH):
            with open(CONFIG_PATH, 'r') as f:
                self._config = yaml.safe_load(f)
        else:
            self._config = self._default_config()
    
    def _default_config(self) -> Dict[str, Any]:
        """Default configuration if file missing."""
        return {
            "app": {"name": "AURA", "theme": "light"},
            "models": {"llm": {"model": "llama3.2"}},
            "features": {k: {"enabled": True} for k in [
                "sign_language", "visual_assistant", "voice_interface",
                "adaptive_learning", "social_connect"
            ]},
            "privacy": {"local_only": True}
        }
    
    def get(self, path: str, default=None):
        """Get config value by dot path: 'models.llm.model'."""
        keys = path.split('.')
        value = self._config
        
        for key in keys:
            if isinstance(value, dict) and key in value:
                value = value[key]
            else:
                return default
        
        return value
    
    def is_enabled(self, feature: str) -> bool:
        """Check if a feature is enabled."""
        return self.get(f"features.{feature}.enabled", False)
    
    def get_model_path(self, model_name: str) -> str:
        """Get full path for a model."""
        base = self.get("paths.models", "./models")
        return os.path.join(base, model_name)

config = Config()