"""
Voice cloning pipeline: Mic audio → faster-whisper STT → Chatterbox TTS → cloned audio.

Fixes in this version
---------------------
- Minimum duration check (≥1.5 s) → returns {too_short: True} instead of None
- Proper exception propagation so callers get meaningful errors
- Normalisation guard (avoids divide-by-zero on silent clips)
- Auto-detect multilingual (Hindi / English / etc.)
"""

import io
import os
import logging
import tempfile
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
        self.stt_model = None
        self.reference_audio_path: Optional[str] = None
        self.sample_rate: int = 24000
        self._loaded = False
        logger.info("VoiceCloner created (device=%s, cuda_available=%s)", self.device, cuda_ok)
        if not cuda_ok:
            logger.warning(
                "⚠ CUDA not available — voice cloning will be SLOW on CPU. "
                "Install: pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124"
            )

    # ------------------------------------------------------------------
    def load_models(self):
        if self._loaded:
            return

        logger.info("Loading Chatterbox TTS …")
        from chatterbox.tts import ChatterboxTTS
        self.tts_model = ChatterboxTTS.from_pretrained(device=self.device)
        self.sample_rate = self.tts_model.sr
        logger.info("Chatterbox TTS ready  (sr=%d, device=%s)", self.sample_rate, self.device)

        logger.info("Loading faster-whisper (small, cpu, int8) …")
        from faster_whisper import WhisperModel
        self.stt_model = WhisperModel("small", device="cpu", compute_type="int8")
        logger.info("faster-whisper ready")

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
            logger.info("STT [%s]: %r", info.language, text[:120])
            return text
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

        try:
            pcm = np.frombuffer(raw, dtype=np.float32)
            if pcm.size == 0:
                return {"status": "too_short", "seconds": 0.0}

            duration = pcm.size / in_sr
            if duration < MIN_AUDIO_SECONDS:
                logger.info("Audio too short: %.2fs (need %.1fs)", duration, MIN_AUDIO_SECONDS)
                return {"status": "too_short", "seconds": round(duration, 2)}

            # 1) STT
            text = self._stt(pcm, in_sr)
            if not text:
                return {"status": "no_speech"}

            # 2) TTS with cloned voice
            logger.info("TTS generating for: %r …", text[:80])
            wav = self.tts_model.generate(
                text=text,
                audio_prompt_path=self.reference_audio_path,
                exaggeration=0.5,
            )

            # Tensor → float32 numpy
            if isinstance(wav, torch.Tensor):
                out = wav.squeeze().cpu().float().numpy()
            else:
                out = np.asarray(wav, dtype=np.float32).squeeze()

            # Normalise
            mx = float(np.abs(out).max())
            if mx > 1e-6:
                out = out / mx * 0.9
            else:
                logger.warning("TTS output is near-silent — skipping")
                return {"status": "no_speech"}

            logger.info("TTS output: %.2fs @ %d Hz", len(out) / self.sample_rate, self.sample_rate)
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
        try:
            wav = self.tts_model.generate(
                text=text,
                audio_prompt_path=self.reference_audio_path,
                exaggeration=0.5,
            )
            
            if isinstance(wav, torch.Tensor):
                out = wav.squeeze().cpu().float().numpy()
            else:
                out = np.asarray(wav, dtype=np.float32).squeeze()
                
            mx = float(np.abs(out).max())
            if mx > 1e-6:
                out = out / mx * 0.9
                
            tmp = tempfile.mktemp(suffix=".wav")
            sf.write(tmp, out, self.sample_rate)
            with open(tmp, "rb") as f:
                wav_bytes = f.read()
            os.unlink(tmp)
            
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
        self.stt_model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
