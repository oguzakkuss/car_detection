"""Audio warning engine with tones and text-to-speech"""

import numpy as np
import logging
from typing import Optional
import threading
import queue

logger = logging.getLogger(__name__)


class AudioEngine:
    """Audio warning engine"""
    
    def __init__(self, config: dict):
        """
        Initialize audio engine
        
        Args:
            config: Audio configuration dictionary
        """
        self.enabled = config['enabled']
        self.volume = config['volume']
        self.sample_rate = config['sample_rate']
        self.warnings = config['warnings']
        
        self.audio_queue = queue.Queue()
        self.is_running = False
        self.playback_thread = None
        
        # Try to initialize audio backend
        self.audio_backend = None
        self._initialize_backend()
        
        if self.enabled and self.audio_backend:
            self._start_playback_thread()
        
        logger.info(f"AudioEngine initialized - Enabled: {self.enabled}, Backend: {self.audio_backend}")
    
    def _initialize_backend(self):
        """Initialize audio backend"""
        try:
            import sounddevice as sd
            self.audio_backend = 'sounddevice'
            self.sd = sd
            logger.info("Using sounddevice backend")
        except ImportError:
            try:
                import pyaudio
                self.audio_backend = 'pyaudio'
                self.pa = pyaudio.PyAudio()
                logger.info("Using pyaudio backend")
            except ImportError:
                logger.warning("No audio backend available. Install sounddevice or pyaudio for audio warnings.")
                self.audio_backend = None
    
    def _generate_tone(self, frequency: float, duration_ms: int) -> np.ndarray:
        """
        Generate a tone
        
        Args:
            frequency: Frequency in Hz
            duration_ms: Duration in milliseconds
            
        Returns:
            Audio samples
        """
        duration_s = duration_ms / 1000.0
        t = np.linspace(0, duration_s, int(self.sample_rate * duration_s), False)
        
        # Generate sine wave
        tone = np.sin(2 * np.pi * frequency * t)
        
        # Apply envelope to avoid clicks
        envelope_len = int(0.01 * self.sample_rate)  # 10ms fade
        envelope = np.ones_like(tone)
        envelope[:envelope_len] = np.linspace(0, 1, envelope_len)
        envelope[-envelope_len:] = np.linspace(1, 0, envelope_len)
        
        tone *= envelope
        tone *= self.volume
        
        return tone.astype(np.float32)
    
    def _play_audio(self, audio_data: np.ndarray):
        """Play audio data"""
        if not self.enabled or self.audio_backend is None:
            return
        
        try:
            if self.audio_backend == 'sounddevice':
                self.sd.play(audio_data, self.sample_rate)
                self.sd.wait()
            elif self.audio_backend == 'pyaudio':
                stream = self.pa.open(
                    format=pyaudio.paFloat32,
                    channels=1,
                    rate=self.sample_rate,
                    output=True
                )
                stream.write(audio_data.tobytes())
                stream.stop_stream()
                stream.close()
        except Exception as e:
            logger.error(f"Failed to play audio: {e}")
    
    def _playback_worker(self):
        """Worker thread for audio playback"""
        while self.is_running:
            try:
                audio_data = self.audio_queue.get(timeout=0.1)
                if audio_data is not None:
                    self._play_audio(audio_data)
            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"Error in playback worker: {e}")
    
    def _start_playback_thread(self):
        """Start playback thread"""
        self.is_running = True
        self.playback_thread = threading.Thread(target=self._playback_worker, daemon=True)
        self.playback_thread.start()
    
    def play_warning(self, risk_level: str):
        """
        Play warning for risk level
        
        Args:
            risk_level: Risk level (near, close, critical)
        """
        if not self.enabled or self.audio_backend is None:
            return
        
        if risk_level not in self.warnings:
            logger.warning(f"Unknown risk level: {risk_level}")
            return
        
        warning_config = self.warnings[risk_level]
        
        # Generate tone
        tone = self._generate_tone(
            warning_config['tone_freq'],
            warning_config['duration_ms']
        )
        
        # Queue for playback
        try:
            self.audio_queue.put_nowait(tone)
            logger.debug(f"Queued {risk_level} warning")
        except queue.Full:
            logger.warning("Audio queue full, dropping warning")
    
    def play_phrase(self, risk_level: str):
        """
        Play voice phrase for risk level (stub for TTS)
        
        Args:
            risk_level: Risk level (near, close, critical)
        """
        # This is a stub - TTS implementation would go here
        # For now, just log the phrase
        if risk_level in self.warnings:
            phrase = self.warnings[risk_level]['phrase']
            logger.info(f"Voice: {phrase}")
    
    def stop(self):
        """Stop audio engine"""
        self.is_running = False
        if self.playback_thread:
            self.playback_thread.join(timeout=1.0)
        
        if self.audio_backend == 'pyaudio':
            self.pa.terminate()
    
    def set_volume(self, volume: float):
        """Set volume (0.0 to 1.0)"""
        self.volume = max(0.0, min(1.0, volume))
    
    def toggle_enabled(self) -> bool:
        """Toggle audio enabled state"""
        self.enabled = not self.enabled
        logger.info(f"Audio {'enabled' if self.enabled else 'disabled'}")
        return self.enabled

