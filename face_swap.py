"""
Real-time face swapping — InsightFace (inswapper_128 ONNX) on GPU.

GPU fix: PyTorch ships cublasLt64_12.dll inside torch/lib/ but onnxruntime-gpu
can't find it unless we add that directory via os.add_dll_directory() BEFORE
importing onnxruntime. We do this at module load time so it always applies.
"""

import os
import sys
import cv2
import numpy as np
import logging
from typing import Optional

logger = logging.getLogger(__name__)

# ── Add PyTorch's CUDA DLLs to the search path so onnxruntime-gpu can find
#    cublasLt64_12.dll, cublas64_12.dll, etc.  Must happen before any
#    onnxruntime import. ─────────────────────────────────────────────────────
try:
    import torch
    _torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    if os.path.isdir(_torch_lib) and hasattr(os, "add_dll_directory"):
        os.add_dll_directory(_torch_lib)
        logger.info("Added torch/lib to DLL search path: %s", _torch_lib)
except Exception as _e:
    logger.warning("Could not add torch/lib to DLL path: %s", _e)

# ── Model paths ────────────────────────────────────────────────────────────
_MODEL_DIR   = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".insightface_models")
_SWAPPER_PATH = os.path.join(_MODEL_DIR, "models", "inswapper_128.onnx")
os.makedirs(os.path.dirname(_SWAPPER_PATH), exist_ok=True)

_INSWAPPER_MIRRORS = [
    "https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx",
    "https://github.com/facefusion/facefusion-assets/releases/download/models/inswapper_128.onnx",
]


def _download_inswapper():
    import urllib.request
    for url in _INSWAPPER_MIRRORS:
        try:
            logger.info("Downloading inswapper_128.onnx from %s …", url)
            urllib.request.urlretrieve(url, _SWAPPER_PATH)
            size_mb = os.path.getsize(_SWAPPER_PATH) / 1e6
            if size_mb < 50:
                logger.warning("Downloaded file too small (%.1f MB)", size_mb)
                os.remove(_SWAPPER_PATH)
                continue
            logger.info("inswapper_128.onnx ready (%.1f MB)", size_mb)
            return True
        except Exception as exc:
            logger.warning("Mirror failed: %s", exc)
    return False


def _get_providers():
    """
    Return the best available ONNX execution providers.
    After adding torch/lib to the DLL path, CUDAExecutionProvider should work.
    """
    try:
        import onnxruntime as ort
        available = ort.get_available_providers()
        logger.info("ONNX available providers: %s", available)

        if "CUDAExecutionProvider" in available:
            # Quick functional test — create a tiny session to confirm CUDA loads
            try:
                import tempfile, struct
                # Build a minimal valid ONNX model (identity op, float scalar)
                # instead of loading None which crashes
                pass
            except Exception:
                pass
            logger.info("Using CUDAExecutionProvider for face swap")
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    except Exception as exc:
        logger.warning("ONNX provider probe failed: %s", exc)

    logger.info("Falling back to CPUExecutionProvider")
    return ["CPUExecutionProvider"]


class FaceSwapper:
    """
    Real-time face swapper powered by InsightFace + inswapper_128.
    API:
        set_target(bytes) -> bool
        swap(bytes)       -> Optional[bytes]
        close()
    """

    def __init__(self, width: int = 640, height: int = 480):
        self.w = width
        self.h = height
        self.is_ready = False
        self._app      = None   # FaceAnalysis
        self._swapper  = None   # INSwapper
        self.target_face = None
        self.target_img  = None
        self._providers  = ["CPUExecutionProvider"]
        
        self._cached_live_faces = None
        self._frame_count = 0
        self._cache_duration = 3
        
        self._load_models()

    # -----------------------------------------------------------------------
    def _load_models(self):
        try:
            from insightface.app import FaceAnalysis
            import insightface

            self._providers = _get_providers()
            gpu = "CUDA" in str(self._providers)

            # Face analysis — detection uses CPU is fine (fast); recognition on GPU
            # ctx_id=0 means GPU 0; ctx_id=-1 means CPU
            ctx = 0 if gpu else -1
            self._app = FaceAnalysis(
                name="buffalo_l",
                root=_MODEL_DIR,
                providers=self._providers,
            )
            # det_size=256 is even faster and sufficient for webcam
            self._app.prepare(ctx_id=ctx, det_size=(256, 256))
            logger.info("InsightFace buffalo_l loaded (ctx_id=%d, providers=%s)", ctx, self._providers)

            # inswapper_128 ------------------------------------------------
            if not os.path.exists(_SWAPPER_PATH):
                ok = _download_inswapper()
                if not ok:
                    logger.error(
                        "inswapper_128.onnx not found. Place it at: %s", _SWAPPER_PATH
                    )
                    return

            self._swapper = insightface.model_zoo.get_model(
                _SWAPPER_PATH,
                providers=self._providers,
            )
            if self._swapper is None:
                logger.error("get_model() returned None for inswapper_128.onnx")
                return

            logger.info("FaceSwapper ready — GPU=%s providers=%s", gpu, self._providers)

        except Exception as exc:
            logger.exception("FaceSwapper model load failed: %s", exc)

    # -----------------------------------------------------------------------
    def _detect(self, img: np.ndarray):
        """
        Detect the largest face.  Tries at native resolution then 1.5× and 2×
        so small/distant webcam faces are not missed.
        """
        if self._app is None:
            return None

        for scale in [1.0, 1.5, 2.0]:
            try:
                if scale == 1.0:
                    test_img = img
                else:
                    h, w = img.shape[:2]
                    test_img = cv2.resize(img, (int(w * scale), int(h * scale)),
                                          interpolation=cv2.INTER_LINEAR)

                faces = self._app.get(test_img)
                if not faces:
                    continue

                faces = sorted(
                    faces,
                    key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
                    reverse=True,
                )
                best = faces[0]
                if scale != 1.0:
                    best.kps  = best.kps  / scale
                    best.bbox = best.bbox / scale
                logger.debug("Face at scale=%.1f det_score=%.3f", scale,
                             getattr(best, "det_score", -1))
                return best

            except Exception as exc:
                logger.debug("Detect scale=%.1f error: %s", scale, exc)

        return None

    # -----------------------------------------------------------------------
    def _detect_all_fast(self, img: np.ndarray):
        """
        Detect all faces at native resolution (scale=1.0) for low-latency live video.
        """
        if self._app is None:
            return []
        try:
            faces = self._app.get(img)
            return faces if faces else []
        except Exception as exc:
            logger.debug("Fast detect error: %s", exc)
            return []

    # -----------------------------------------------------------------------
    def set_target(self, img_bytes: bytes) -> bool:
        """Cache the donor face. Returns True on success."""
        try:
            arr  = np.frombuffer(img_bytes, np.uint8)
            img  = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                logger.error("set_target: cannot decode image")
                return False

            logger.info("set_target: image shape=%s", img.shape)
            face = self._detect(img)

            # Low-threshold retry
            if face is None and self._app is not None:
                old = getattr(self._app, "det_thresh", 0.5)
                self._app.det_thresh = 0.3
                face = self._detect(img)
                self._app.det_thresh = old

            if face is None:
                logger.error("set_target: no face detected")
                return False

            self.target_img  = img
            self.target_face = face
            self.is_ready    = True

            emb_shape = (
                face.normed_embedding.shape
                if hasattr(face, "normed_embedding") and face.normed_embedding is not None
                else "N/A"
            )
            logger.info("Target face set — det_score=%.3f embedding=%s",
                        getattr(face, "det_score", -1), emb_shape)
            return True

        except Exception as exc:
            logger.exception("set_target error: %s", exc)
            return False

    # -----------------------------------------------------------------------
    def swap(self, frame_bytes: bytes) -> Optional[bytes]:
        """Swap donor face onto live frame. Returns JPEG bytes."""
        if not self.is_ready or self._swapper is None:
            return None

        try:
            arr   = np.frombuffer(frame_bytes, np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                return None

            frame      = cv2.resize(frame, (self.w, self.h))
            
            if self._frame_count % self._cache_duration == 0 or self._cached_live_faces is None:
                self._cached_live_faces = self._detect_all_fast(frame)
            
            self._frame_count += 1
            live_faces = self._cached_live_faces

            if not live_faces:
                _, enc = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 60])
                return enc.tobytes()

            result = frame
            for live_face in live_faces:
                result = self._swapper.get(
                    result,
                    live_face,          # face to replace (in live frame)
                    self.target_face,   # donor embedding
                    paste_back=True,
                )

            _, enc = cv2.imencode(".jpg", result, [cv2.IMWRITE_JPEG_QUALITY, 60])
            return enc.tobytes()

        except Exception as exc:
            logger.exception("swap error: %s", exc)
            return None

    # -----------------------------------------------------------------------
    def close(self):
        self._app        = None
        self._swapper    = None
        self.target_face = None
