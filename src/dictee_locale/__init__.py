"""Offline dictation for macOS: Silero VAD + Parakeet TDT 0.6B v3 on MLX."""
from .engine import DictationError, Engine, Transcript, read_wav, script_of
from .models import ModelError, install, status

__all__ = ["DictationError", "Engine", "ModelError", "Transcript", "install", "read_wav",
           "script_of", "status"]
__version__ = "0.1.0"
