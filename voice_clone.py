"""
Voice cloning pipeline: Mic audio → faster-whisper STT → Chatterbox TTS → cloned audio.

Fixes in this version
---------------------
- True Speech-to-Speech (V2V) using OpenVoice ToneColorConverter
- Minimum duration check (≥1.5 s)
- Proper exception propagation
"""

import io
import os
import logging
import tempfile
import threading
from typing import Optional, Dict, Any

import numpy as np
import soundfile as sf
import torch

logger = logging.getLogger(__name__)

MIN_AUDIO_SECONDS = 1.5    # clips shorter than this can't be transcribed well


class VoiceCloner:
    """Real-time voice cloning with Chatterbox TTS + faster-whisper."""

    def __init__(self, device: str = "cuda"):
        cuda_ok = torch.cuda.is_available()
        self.device = device if cuda_ok else "cpu"
        self.tts_model = None
        self.tone_color_converter = None
        self.target_se = None
        self.source_se = None
        self.reference_audio_path: Optional[str] = None
        self.sample_rate: int = 24000
        self._loaded = False
        self.lock = threading.Lock()
        logger.info("VoiceCloner created (device=%s, cuda_available=%s)", self.device, cuda_ok)
        if not cuda_ok:
            logger.warning("⚠ CUDA not available — voice cloning will be SLOW on CPU.")

    # ------------------------------------------------------------------
    def load_models(self):
        if self._loaded:
            return

        logger.info("Loading Chatterbox Multilingual TTS (for manual generation) …")
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS, SUPPORTED_LANGUAGES
        self.tts_model = ChatterboxMultilingualTTS.from_pretrained(device=self.device)
        self.supported_langs = SUPPORTED_LANGUAGES
        self.sample_rate = self.tts_model.sr
        logger.info("Chatterbox TTS ready  (sr=%d, device=%s)", self.sample_rate, self.device)

        logger.info("Loading OpenVoice ToneColorConverter …")
        import sys
        ov_path = os.path.join(os.getcwd(), "OpenVoice")
        if ov_path not in sys.path:
            sys.path.insert(0, ov_path)
            
        from openvoice.api import ToneColorConverter
        config_path = os.path.join(ov_path, "checkpoints", "converter", "config.json")
        ckpt_path = os.path.join(ov_path, "checkpoints", "converter", "checkpoint.pth")
        
        self.tone_color_converter = ToneColorConverter(config_path, device=self.device, enable_watermark=False)
        self.tone_color_converter.load_ckpt(ckpt_path)
        logger.info("OpenVoice ToneColorConverter ready")

        self._loaded = True

    # ------------------------------------------------------------------
    def set_voice(self, audio_bytes: bytes) -> bool:
        """Accept raw audio bytes (any format soundfile can read) as reference voice."""
        try:
            data, sr = sf.read(io.BytesIO(audio_bytes))
            if data.ndim > 1:
                data = data.mean(axis=1)

            duration = len(data) / sr
            logger.info("Reference audio: %.2fs @ %d Hz", duration, sr)

            if duration < 1.0:
                logger.warning("Reference audio too short (%.2fs); at least 3s recommended", duration)
                # Still save it — let Chatterbox try

            tmp = tempfile.mkdtemp()
            path = os.path.join(tmp, "ref.wav")
            sf.write(path, data, sr)
            self.reference_audio_path = path
            
            # Extract target speaker embedding for Voice Conversion
            if self._loaded and self.tone_color_converter:
                logger.info("Extracting target speaker embedding...")
                self.target_se = self.tone_color_converter.extract_se(self.reference_audio_path)
                
            return True

        except Exception as exc:
            logger.exception("set_voice failed: %s", exc)
            return False

    # ------------------------------------------------------------------
    def _stt(self, pcm: np.ndarray, sr: int = 16000) -> str:
        """Speech-to-text using faster-whisper. Returns transcript string."""
        tmp = tempfile.mktemp(suffix=".wav")
        try:
            sf.write(tmp, pcm, sr)
            segs, info = self.stt_model.transcribe(
                tmp,
                language=None,       # auto-detect Hindi / English / etc.
                vad_filter=False,    # OFF — VAD was stripping real speech as silence
                beam_size=5,
                best_of=5,
                temperature=0.0,
                condition_on_previous_text=False,
            )
            text = " ".join(s.text for s in segs).strip()
            lang = info.language
            if not hasattr(self, 'supported_langs') or lang not in self.supported_langs:
                lang = "en"
            logger.info("STT [%s]: %r", lang, text[:120])
            return text, lang
        finally:
            try:
                os.unlink(tmp)
            except OSError:
                pass

    # ------------------------------------------------------------------
    def clone(self, raw: bytes, in_sr: int = 16000) -> Dict[str, Any]:
        """
        Clone voice for the given PCM float32 bytes.

        Returns a dict with one of:
            {"status": "ok",         "audio": bytes}       — PCM float32
            {"status": "too_short",  "seconds": float}
            {"status": "no_speech"}
            {"status": "not_ready"}
            {"status": "error",      "message": str}
        """
        if not self._loaded or not self.reference_audio_path:
            return {"status": "not_ready"}

        with self.lock:
            try:
                pcm = np.frombuffer(raw, dtype=np.float32)
                if pcm.size == 0:
                    return {"status": "too_short", "seconds": 0.0}

                duration = pcm.size / in_sr
                if duration < MIN_AUDIO_SECONDS:
                    logger.info("Audio too short: %.2fs (need %.1fs)", duration, MIN_AUDIO_SECONDS)
                    return {"status": "too_short", "seconds": round(duration, 2)}

                # If target_se was not extracted during set_voice (e.g. models loaded after set_voice)
                if self.target_se is None:
                    self.target_se = self.tone_color_converter.extract_se(self.reference_audio_path)
                
                # Write live mic chunk to temp file for processing
                tmp_src = tempfile.mktemp(suffix=".wav")
                sf.write(tmp_src, pcm, in_sr)
                
                try:
                    # Extract source embedding once
                    if self.source_se is None:
                        logger.info("Extracting live source embedding...")
                        self.source_se = self.tone_color_converter.extract_se(tmp_src)
                        
                    # OpenVoice convert() returns the converted audio as numpy array if output_path is None
                    # We increase `tau` (temperature) from 0.3 to 0.8 to preserve the natural 
                    # intonation and expressiveness of the live speech, which helps significantly with Hindi.
                    out = self.tone_color_converter.convert(
                        audio_src_path=tmp_src,
                        src_se=self.source_se,
                        tgt_se=self.target_se,
                        tau=0.8,
                        output_path=None
                    )
                finally:
                    try:
                        os.unlink(tmp_src)
                    except OSError:
                        pass
                
                # Ensure float32
                if not isinstance(out, np.ndarray):
                    out = np.asarray(out, dtype=np.float32)
                
                out = out.squeeze()
                
                # Resample OpenVoice output (22050 Hz) to match frontend playback sample rate (24000 Hz)
                import librosa
                ov_sr = self.tone_color_converter.hps.data.sampling_rate
                if ov_sr != self.sample_rate:
                    out = librosa.resample(out, orig_sr=ov_sr, target_sr=self.sample_rate)

                # Normalize to prevent the live playback from being too quiet to hear
                mx = float(np.abs(out).max())
                if mx > 1e-6:
                    out = out / mx * 0.9

                logger.info("V2V output: %.2fs @ %d Hz", len(out) / self.sample_rate, self.sample_rate)
                return {"status": "ok", "audio": out.tobytes()}

            except Exception as exc:
                logger.exception("clone error: %s", exc)
                return {"status": "error", "message": str(exc)}

    # ------------------------------------------------------------------
    def generate_wav(self, text: str) -> Optional[bytes]:
        """Generate cloned speech from text, returning WAV bytes."""
        if not self._loaded or not self.reference_audio_path:
            return None
        
        logger.info("Direct TTS generating for: %r …", text[:80])
        with self.lock:
            try:
                wav = self.tts_model.generate(
                    text=text,
                    language_id="en", # Defaulting to en for manual text generation
                    audio_prompt_path=self.reference_audio_path,
                    exaggeration=0.2,
                    cfg_weight=0.8,
                    temperature=0.6,
                )
                
                if isinstance(wav, torch.Tensor):
                    out = wav.squeeze().cpu().float().numpy()
                else:
                    out = np.asarray(wav, dtype=np.float32).squeeze()
                    
                mx = float(np.abs(out).max())
                if mx > 1e-6:
                    out = out / mx * 0.9
                    
                buf = io.BytesIO()
                sf.write(buf, out, self.sample_rate, format='WAV')
                wav_bytes = buf.getvalue()
                
                logger.info("Direct TTS output: %.2fs @ %d Hz", len(out) / self.sample_rate, self.sample_rate)
                return wav_bytes
            except Exception as exc:
                logger.exception("generate_wav error: %s", exc)
                return None

    # ------------------------------------------------------------------
    def get_sample_rate(self) -> int:
        return self.sample_rate

    # ------------------------------------------------------------------
    def close(self):
        if self.reference_audio_path and os.path.exists(self.reference_audio_path):
            try:
                os.unlink(self.reference_audio_path)
            except OSError:
                pass
        self.tts_model = None
        self.tone_color_converter = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
