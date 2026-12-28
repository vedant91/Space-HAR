"""
Main HAR Pipeline — Optimized Inference Engine (Tier 1)
========================================================
Integrates all components into a single real-time processing loop:
  HSVDetector + MediaPipe Pose + LSTM + StateMachine + VoiceAlert + Logger

Latency optimizations applied:
  1. MediaPipe model_complexity=0 (fastest mode)
  2. Frame downscaling for MediaPipe & HSV (640×360)
  3. Threaded parallel execution (HSV + MediaPipe run simultaneously)
  4. Pre-allocated numpy buffers (no hot-loop allocations)
  5. LSTM ONNX Runtime inference (faster than PyTorch)

Target: <15ms per frame processing (60+ FPS)

Usage:
    python pipeline/har_pipeline.py --camera 0
    python pipeline/har_pipeline.py --video path/to/video.mp4
"""

import sys
import cv2
import time
import queue
import threading
import argparse
from itertools import count
import logging
import numpy as np
from pathlib import Path
from collections import deque
from typing import Optional, Deque

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))
from config.experiment_config import (
    CAMERA_INDEX, FRAME_WIDTH, FRAME_HEIGHT, FPS,
    PROCESS_EVERY_N_FRAMES, SEQUENCE_WINDOW, MIN_READINGS_PER_S,
    LSTM_PATH, CNN_MODEL_PATH, CNN_ONNX_PATH, LSTM_ONNX_PATH, LSTM_USE_ONNX,
    VOICE_ENABLED, VOICE_REMINDER_INTERVAL_SEC, STREAM_HOST, STREAM_PORT, ENABLE_STREAMING, LOCAL_RECORDING_DIR,
    STEP_CONFIDENCE_THRESHOLD, SKELETON_FEATURES,
    MEDIAPIPE_MODEL_COMPLEXITY, MEDIAPIPE_MIN_DET_CONF, MEDIAPIPE_MIN_TRK_CONF,
    POSE_INPUT_WIDTH, HSV_DOWNSCALE, USE_THREADED_INFERENCE,
    RACK_FRAME_NORMALIZE, RACK_ANGLE_EMA, RACK_SCALE_EMA, HMR_BACKEND, DETECTOR_BACKEND,
    CNN_ENSEMBLE_ENABLED, CNN_CONFIDENCE_THRESHOLD, CNN_NUM_FRAMES_IN, CNN_IMG_SIZE,
    UPRIGHT_POSE, UPRIGHT_POSE_MIN_SCORE, SAMPLE_EVERY, FEATURE_LAYOUT,
)
from config.project import Project
from config.procedure import ACTIONS
from pipeline.checkpoint import load_checkpoint
from pipeline.procedure import ProcedureVerifier
from pipeline.rack_frame import RackFrameNormalizer
from pipeline.features import (
    SampleWindow, LAYOUT_DIMS, build_frame_features, contract_of,
)
from pipeline.provenance import DETECTOR_KEYS, contract_mismatch, detector_contract
from pipeline.state_machine import ExperimentStateMachine, StepRecord
from pipeline.step_reader import StepReader
from pipeline.voice_alert import LET_FINISH_S, VoiceAlertSystem
from pipeline.voice_questions import Questions, answer
from pipeline.logger import ExperimentLogger
from pipeline.playback import Playback
from pipeline.hsv_detector import HSVBoxDetector


def _make_box_detector(frame_width: int, frame_height: int):
    """DETECTOR_BACKEND switch - same Detection interface either way (see
    pipeline/yolo_detector.py's module docstring). Missing YOLO weights fall
    back to HSV rather than crash the whole pipeline: a working, low-recall
    detector beats no detector while a model is mid-training."""
    if DETECTOR_BACKEND == "yolo":
        try:
            from pipeline.yolo_detector import YOLOBoxDetector
            return YOLOBoxDetector(frame_width=frame_width, frame_height=frame_height)
        except Exception as e:
            logger.warning("DETECTOR_BACKEND='yolo' unavailable (%s); falling back to HSV.", e)
    return HSVBoxDetector(frame_width=frame_width, frame_height=frame_height)
from pipeline.stream_sender import NetworkStreamer

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# ── Import optional dependencies ──────────────────────────────────────────────
# Pose estimation goes through pipeline/pose_backend.py rather than touching
# mediapipe directly. `mp.solutions.pose` — what this file used to call — was
# removed in MediaPipe 1.0, so the direct import made the whole pipeline
# unimportable on any current install. The backend picks the Tasks API when
# available and falls back to the legacy Solutions API on older versions.
from pipeline.pose_backend import PoseBackend, describe as describe_pose_backend
from pipeline import pose_viz as pv

_POSE_INFO = describe_pose_backend()
MP_AVAILABLE = bool(_POSE_INFO.get("usable"))

if not MP_AVAILABLE:
    logger.warning("No usable MediaPipe pose backend (%s). Skeleton features disabled.",
                   _POSE_INFO)

try:
    import onnxruntime as ort
    ORT_AVAILABLE = True
except ImportError:
    ORT_AVAILABLE = False
    logger.warning("onnxruntime not installed. Using PyTorch for CNN inference.")


# Feature dimension: MediaPipe Pose only (faster than Holistic)
# Pose: 33 landmarks × 4 (x, y, z, visibility) = 132
# Hands removed for speed — pose alone captures the key motion
# Single source of truth is config.SKELETON_FEATURES.
POSE_FEATURE_DIM = SKELETON_FEATURES


class ThreadedInference:
    """
    Runs MediaPipe and HSV detection in parallel threads.
    The main thread waits for both to complete before combining results.
    """

    def __init__(self):
        self._mp_result = None
        self._hsv_result = None

    def run_parallel(self, frame_bgr: np.ndarray, frame_rgb_full: np.ndarray,
                     hsv_detector, mp_wrapper, pose_hint: Optional[list] = None):
        """
        Run HSV detection (this frame) and MediaPipe Pose (this frame, hinted
        with `pose_hint`, the PREVIOUS frame's detections) in parallel.
        Returns: (detections, skeleton_features)
        """
        self._mp_result = None
        self._hsv_result = None

        def _run_hsv():
            try:
                self._hsv_result = hsv_detector.detect(frame_bgr)
            except Exception as e:
                logger.warning("HSV thread error: %s", e)
                self._hsv_result = []

        def _run_mediapipe():
            try:
                if mp_wrapper is not None:
                    self._mp_result = mp_wrapper.process(frame_rgb_full, detections=pose_hint)
                else:
                    self._mp_result = np.zeros(POSE_FEATURE_DIM, dtype=np.float32)
            except Exception as e:
                logger.warning("MediaPipe thread error: %s", e)
                self._mp_result = np.zeros(POSE_FEATURE_DIM, dtype=np.float32)

        t1 = threading.Thread(target=_run_hsv, daemon=True)
        t2 = threading.Thread(target=_run_mediapipe, daemon=True)
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        # Fallback if either thread failed
        if self._hsv_result is None:
            self._hsv_result = []
        if self._mp_result is None:
            self._mp_result = np.zeros(POSE_FEATURE_DIM, dtype=np.float32)

        return self._hsv_result, self._mp_result


# Width of the monitor side panel _annotate_frame() appends to the camera view.
SIDE_PANEL_W = 420
# Readings a second are counted over the time the step model looks back: 3 s.
RATE_SPAN_S = SEQUENCE_WINDOW * SAMPLE_EVERY / FPS
# Torso + limbs: the joints whose visibility decides if a 3D pose is usable.
_CORE_JOINTS = [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]


def to_frame_size(frame_bgr: np.ndarray) -> np.ndarray:
    """Every source - camera, video file, rendered PNG - is brought to
    FRAME_WIDTH x FRAME_HEIGHT before perception, live and offline alike: the
    HSV detector's area thresholds are in pixels, so a 900-px render and a
    1280-px camera frame must reach it at the same size."""
    if frame_bgr.shape[1] != FRAME_WIDTH or frame_bgr.shape[0] != FRAME_HEIGHT:
        return cv2.resize(frame_bgr, (FRAME_WIDTH, FRAME_HEIGHT))
    return frame_bgr


def perceive(frame_bgr: np.ndarray, frame_rgb: np.ndarray, hsv_detector, mp_wrapper,
             prev_detections: Optional[list], threaded: Optional[ThreadedInference] = None,
             timings: Optional[dict] = None):
    """One frame -> (this frame's HSV detections, raw 132-dim pose).

    The ONE perception step for the live loop (run() and process_frame()),
    tools/build_sequences.py and tools/evaluate_real.py. Pose is hinted with
    the PREVIOUS frame's detections (None on a take's first frame, so every
    path runs the upright coarse angle search once): that is what lets HSV and
    pose run in parallel live, and because training and scoring do the same,
    threading changes latency but never the features. `threaded` only changes
    how the work is scheduled, not its result. `timings` (sequential only)
    receives hsv_ms / pose_ms.
    """
    if threaded is not None:
        return threaded.run_parallel(frame_bgr, frame_rgb, hsv_detector, mp_wrapper,
                                     pose_hint=prev_detections)
    t0 = time.perf_counter()
    dets = hsv_detector.detect(frame_bgr)
    t1 = time.perf_counter()
    pose = (mp_wrapper.process(frame_rgb, detections=prev_detections)
            if mp_wrapper is not None else np.zeros(POSE_FEATURE_DIM, dtype=np.float32))
    if timings is not None:
        timings["hsv_ms"] = (t1 - t0) * 1000.0
        timings["pose_ms"] = (time.perf_counter() - t1) * 1000.0
    return dets, pose


class OptimizedMPWrapper:
    """
    The pose stage: training (tools/build_sequences.py), scoring
    (tools/evaluate_real.py) and the live pipeline all construct this with
    config defaults, so pose runs identically everywhere - same complexity,
    same confidences, same upright search, same input size.

    The input is resized to POSE_INPUT_WIDTH pixels wide (height by the
    frame's aspect) BEFORE the pose estimator sees it, so a 900-px render and
    a 1280-px camera frame reach MediaPipe at the same pixel size. Landmarks
    are image-normalised, so this does not change their meaning.

    Kept as a named class (rather than using PoseBackend directly) because
    the underlying MediaPipe API has changed once already. `process()`
    returns the 132-dim feature vector directly.
    """

    def __init__(self, complexity: int = MEDIAPIPE_MODEL_COMPLEXITY,
                 min_det_conf: float = MEDIAPIPE_MIN_DET_CONF,
                 min_trk_conf: float = MEDIAPIPE_MIN_TRK_CONF,
                 frame_wh: tuple = (FRAME_WIDTH, FRAME_HEIGHT),
                 static_image_mode: bool = False,
                 upright: Optional[bool] = None,
                 output_mask: bool = False):
        w, h = frame_wh
        self.small_w = int(POSE_INPUT_WIDTH)
        self.small_h = max(int(round(h * POSE_INPUT_WIDTH / float(w))), 16)
        self.upright = UPRIGHT_POSE if upright is None else upright

        if self.upright:
            # Canonicalise the frame before pose. See config.UPRIGHT_POSE for
            # the measurement that justifies this being on by default.
            from pipeline.upright_pose import UprightPoseEstimator
            self._backend = UprightPoseEstimator(
                complexity=complexity,
                min_det_conf=min_det_conf,
                min_trk_conf=min_trk_conf,
                downscale=1,
                frame_width=self.small_w,
                frame_height=self.small_h,
                output_mask=output_mask,
            )
        else:
            self._backend = PoseBackend(
                complexity=complexity,
                min_det_conf=min_det_conf,
                min_trk_conf=min_trk_conf,
                downscale=1,
                frame_width=self.small_w,
                frame_height=self.small_h,
                static_image_mode=static_image_mode,
                output_mask=output_mask,
            )
        if self._backend.available:
            logger.info(
                "Pose backend '%s' ready (upright=%s, complexity=%d, det=%.1f, "
                "trk=%.1f, input=%dx%d)", self._backend.backend, self.upright,
                complexity, min_det_conf, min_trk_conf, self.small_w, self.small_h)

    @property
    def available(self) -> bool:
        return self._backend.available

    @property
    def backend_name(self) -> str:
        return self._backend.backend

    @property
    def last_world(self) -> Optional[np.ndarray]:
        """(33, 4) metric 3D skeleton from the last process() call, or None.
        Display-only: never part of the feature vector."""
        return getattr(self._backend, "last_world", None)

    @property
    def last_mask(self) -> Optional[np.ndarray]:
        """Body segmentation (input resolution, 0..1) from the last call, or
        None unless constructed with output_mask=True."""
        return getattr(self._backend, "last_mask", None)

    def process(self, frame_rgb_full: np.ndarray,
                detections: Optional[list] = None) -> np.ndarray:
        """RGB frame (any size) -> (132,) float32 features.

        `detections` is the upright estimator's rack-roll hint. Every caller
        goes through perceive(), which passes the PREVIOUS frame's HSV output
        here (None on the first frame: the coarse angle search then does the
        work and the result latches).
        """
        if frame_rgb_full.shape[1] != self.small_w or frame_rgb_full.shape[0] != self.small_h:
            frame_rgb_full = cv2.resize(frame_rgb_full, (self.small_w, self.small_h),
                                        interpolation=cv2.INTER_LINEAR)
        if self.upright:
            return self._backend.process(
                frame_rgb_full, detections=detections,
                min_score=UPRIGHT_POSE_MIN_SCORE)
        return self._backend.process(frame_rgb_full)

    def reset(self):
        if hasattr(self._backend, "reset"):
            self._backend.reset()

    def close(self):
        self._backend.close()


class HARPipeline:
    """
    Optimized real-time HAR pipeline for ISRO experiment monitoring.

    Processing per frame:
      1. HSV color detection  → box visibility flags
      2. MediaPipe Pose       → skeleton feature vector (132-dim, pose only)
      3. Append to LSTM buffer → classify step when buffer full
      4. Feed prediction to State Machine
      5. State Machine fires callbacks → Voice + Log + GUI

    Optimizations:
      - MediaPipe Pose (not Holistic) — 2-3× faster
      - model_complexity=0 — fastest mode
      - Frame downscaling for MediaPipe — 4× fewer pixels
      - Threaded parallel execution — HSV + MediaPipe run simultaneously
      - Pre-allocated numpy buffers — zero hot-loop allocations
      - ONNX LSTM inference — faster than PyTorch
    """

    def __init__(self,
                 source: int | str = 0,
                 enable_streaming: Optional[bool] = None,
                 stream_host: Optional[str] = None,
                 stream_port: Optional[int] = None,
                 gui_queue: Optional[queue.Queue] = None,
                 headless: bool = False,
                 enable_voice: Optional[bool] = None,
                 enable_recording: bool = True,
                 enable_cnn_ensemble: Optional[bool] = None,
                 use_threaded: Optional[bool] = None,
                 lstm_path: Optional[str] = None,
                 show_3d_panel: bool = False,
                 viz_3d: str = "blazepose", detector_weights: Optional[str] = None,
                 project: Project | None = None, start_step: int | None = None, pose_track=None,
                 monitor=None, every_frame: bool = False):
        """`lstm_path`: serve this .pt checkpoint (PyTorch) instead of the
        promoted models/lstm_classifier.{onnx,pt}. Either way the pipeline
        builds exactly the inputs the loaded model records it was trained on
        (layout, sample rate, rack normalisation), names it on the HUD banner
        and in a WARNING, and refuses to start only when a model's input dim
        contradicts its own recorded layout.

        `monitor`: the web page to show the run on (gui/monitor.py), instead of a gui_queue. The video then plays at its
        own speed and the analysis takes the newest frame, as with a camera; `every_frame` makes a video file wait."""

        self.multiview = None
        if pose_track is not None:
            from pipeline.multiview_pose import ReconstructedTrack
            self.multiview = ReconstructedTrack(pose_track, source)
        self.source         = source
        self.monitor        = monitor
        self.gui_queue      = gui_queue if monitor is None else monitor      # both take the step events
        self.every_frame    = every_frame
        self._playback      = None
        self.headless       = headless
        # Wanted: whether to record, and the (host, port) to stream to or None. _store() makes it so.
        self.outputs = (enable_recording and not headless,
                        (stream_host or STREAM_HOST, stream_port or STREAM_PORT)
                        if (ENABLE_STREAMING if enable_streaming is None else enable_streaming) else None)
        self._outputs_now = (False, None)
        self.streamer: Optional[NetworkStreamer] = None
        self.enable_cnn_ensemble = (CNN_ENSEMBLE_ENABLED if enable_cnn_ensemble is None
                                    else enable_cnn_ensemble)
        self.project = project
        if project is not None:
            if lstm_path is not None:
                raise ValueError("Choose the classifier in the project file")
            if enable_cnn_ensemble:
                raise ValueError("The bundled BAS CNN cannot be used with a project classifier")
            self.enable_cnn_ensemble = False
            lstm_path = None if project.library == "carry" else str(project.checkpoint)
        self.lstm_path      = lstm_path
        # The model input contract. Config until _load_models() adopts the
        # loaded checkpoint's recorded contract.
        self.feature_layout = FEATURE_LAYOUT
        self.sample_every   = SAMPLE_EVERY
        self.model_banner   = ""
        self.frame_idx      = 0
        self._observed_pose = None
        self._prev_dets     = None   # previous frame's HSV output: the pose hint
        self._file_fps      = None   # set by run() for file sources
        self._running       = True    # until stop(), which may come before the first frame
        self._last_pred     = (0, 0.0)

        if enable_voice is not None:
            voice_on = enable_voice
        elif project is not None:
            voice_on = project.voice_enabled
        else:
            voice_on = VOICE_ENABLED and not headless

        # ── Sub-systems ────────────────────────────────────────────
        self.state_machine = ExperimentStateMachine(project.steps if project else None, start_step=start_step)
        self.manual_requests = queue.SimpleQueue()
        self.verifier = ProcedureVerifier(self.state_machine) if project and project.library == "bas" else None
        self.carry = None
        if project and project.library == "carry":
            from pipeline.carry import CarryRun
            self.carry = CarryRun(project.steps, project.carry["regions"])
        self.transfer = None
        if project and project.library == "transfer":
            from pipeline.transfer import Transfer
            self.transfer = Transfer(project.checkpoint)
        self._least_rate = self.transfer.MIN_READINGS_PER_S if self.transfer else MIN_READINGS_PER_S
        self.rate = None                                  # readings a second, from their own times
        self._read_at, self._unchecked_since = deque(), None                 # see _enough_readings()
        self._reminder_interval = project.reminder_seconds if project else VOICE_REMINDER_INTERVAL_SEC
        self._guidance_started, self._began = False, None    # _began: when, by the clock on the wall
        self._guidance_time = None
        self._guidance_cue = 0
        self._announced_hold_step = None
        self.exp_logger = ExperimentLogger(total_steps=self.state_machine.total_steps,
                                             project_name=project.name if project else None)
        self._explicit_detector_weights = detector_weights is not None
        if self.transfer:
            self.hsv_detector = self.transfer.tags
        elif self.carry:
            from pipeline.carry import ObjectDetector
            self.hsv_detector = ObjectDetector(project.carry["detector"], project.carry["threshold"],
                                               project.carry["objects"])
        elif detector_weights is None:
            self.hsv_detector = _make_box_detector(FRAME_WIDTH, FRAME_HEIGHT)
        else:
            from pipeline.yolo_detector import YOLOBoxDetector
            self.hsv_detector = YOLOBoxDetector(FRAME_WIDTH, FRAME_HEIGHT, weights=detector_weights)

        # ── Orientation-agnostic pose (no fixed 'up' in microgravity) ──
        # Stage 1: rack-anchored reference frame (CPU, always available).
        self.rack_normalizer = None
        if RACK_FRAME_NORMALIZE:
            self.rack_normalizer = RackFrameNormalizer(
                angle_ema=RACK_ANGLE_EMA,
                scale_ema=RACK_SCALE_EMA,
            )
            logger.info("Rack-frame normalization ENABLED (pose is rack-relative).")
        # Stage 2: optional 3D HMR backend; silently falls back to MediaPipe.
        self.hmr = None
        if HMR_BACKEND not in ("none", "mediapipe", ""):
            from pipeline.hmr_backend import HMRBackend
            self.hmr = HMRBackend(backend=HMR_BACKEND)

        # The panel can use BlazePose world landmarks or a BAS pose estimate.
        # Its smoothing state is separate from the step classifier.
        if viz_3d not in ("body", "blazepose", "hmr", "lift", "refined"):
            raise ValueError(f"Unsupported 3D display mode {viz_3d!r}")
        self.body_view, self._live = None, False   # _live: frames come from a camera and wait for nobody
        if viz_3d == "body" and self.multiview is not None:
            viz_3d = "blazepose"                   # a measured pose track is shown as it is
        elif viz_3d == "body":
            try:
                from pipeline.body_view import BodyView
                self.body_view = BodyView()
            except Exception as exc:               # no detector here, missing or unreadable weights
                logger.error("No 3D body (%s: %s). The monitor shows the MediaPipe skeleton instead.", type(exc).__name__, exc)
                viz_3d = "blazepose"
        self.viz_3d = viz_3d
        show_3d_panel = viz_3d != "body" and (show_3d_panel or viz_3d != "blazepose")
        self.show_3d_panel = show_3d_panel
        self._viz_hmr = None
        self._viz_t = 0.0
        self._stab2d = pv.Skeleton2DStabilizer()
        self._pose_search = None
        self._image_pose = None
        self._rig3d = pv.RigidSkeleton3D()
        self._depth_filter = pv.HipDepthFilter()
        self._box_track = pv.BoxDisplayTracker()
        self._cam3d = None
        self._last_joints3d = None
        self._voice_seen, self._voice_line = 0, None
        self._depth_lifter = None
        self._depth_source = "RGB HMR"
        self._pose_refiner = None
        if viz_3d not in ("body", "blazepose"):
            from pipeline.depth_lifter import DepthLifter
            self._depth_lifter = DepthLifter.load()
        if viz_3d == "refined":
            from pipeline.pose_refiner import PoseRefiner
            from pipeline.upright_pose import UprightPoseEstimator
            self._pose_search = UprightPoseEstimator(complexity=1, frame_width=640, frame_height=360)
            self._pose_refiner = PoseRefiner.load()
            self._relative_refiner = PoseRefiner.load(Path(__file__).resolve().parents[1] / "models/bas_body_relative.pt")
        if show_3d_panel and viz_3d != "lift":
            from pipeline.hmr_backend import HMRBackend
            self._viz_hmr = HMRBackend(backend="custom")
            if not self._viz_hmr.available:
                logger.warning("show_3d_panel requested but the custom HMR model failed to "
                               "load - the 3D corner panel will stay empty.")

        # ── Models ────────────────────────────────────────────
        self.mp_wrapper     = None
        self.lstm_model     = None
        self.lstm_ort_sess  = None  # ONNX Runtime session for LSTM
        self.cnn_session    = None  # ONNX Runtime session for CNN
        self._load_models()
        self.voice = VoiceAlertSystem(enabled=voice_on, system_voice=project.system_voice if project else None)
        # What the crew says: voice.listener is the microphone, if there is one, and hear() gets the sentences.
        self._questions, self._unheard = Questions(), False

        # ── Threaded inference ─────────────────────────────────
        threaded_flag = USE_THREADED_INFERENCE if use_threaded is None else use_threaded
        if headless and use_threaded is None:
            threaded_flag = False
        self.threaded = ThreadedInference() if threaded_flag else None

        # ── Sequence buffer (for LSTM) ─────────────────────────
        # Resampling window (pipeline/features.py): timestamped frames in,
        # samples out on a fixed sample_every/FPS clock. Built after
        # _load_models() so it uses the loaded model's contract.
        self.skeleton_buffer = SampleWindow(SEQUENCE_WINDOW, self.sample_every, FPS)
        self.step_reader = StepReader(payload_procedure=self.project is None)
        # ── Frame-stack buffer (for the optional CNN ensemble signal) ──
        # Only populated when enable_cnn_ensemble — zero cost otherwise.
        self.frame_stack_buffer: Deque[np.ndarray] = deque(maxlen=CNN_NUM_FRAMES_IN)

        # ── Pre-allocated buffers for zero-copy ─────────────────
        self._frame_rgb_full = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
        self._frame_hsv_small = np.zeros(
            (FRAME_HEIGHT // HSV_DOWNSCALE, FRAME_WIDTH // HSV_DOWNSCALE, 3), dtype=np.uint8
        )

        # ── Bind state machine callbacks ───────────────────────
        self._bind_callbacks()

        # ── Video writer ───────────────────────────────────────
        self.video_writer: Optional[cv2.VideoWriter] = None
        Path(LOCAL_RECORDING_DIR).mkdir(parents=True, exist_ok=True)

        # ── Performance tracking ───────────────────────────────
        self._times = deque(maxlen=60)

        logger.info("HARPipeline ready (headless=%s, voice=%s).", headless, voice_on)

    # ── Model Loading ──────────────────────────────────────────────────────────

    def _load_models(self):
        """Load LSTM and CNN models. Gracefully skip if not trained yet."""
        # MediaPipe Pose: config defaults, the same pose stage training uses.
        if MP_AVAILABLE:
            # Segmentation mask on for the live view only (landmarks are
            # bit-identical with it on; training builds its own wrapper).
            self.mp_wrapper = OptimizedMPWrapper(output_mask=True)

        self._lstm_label_map = {}
        self.model_banner = "MODEL none - no step classifier loaded"
        if self.transfer:
            self.model_banner = "Tagged transfer | pick / check / throw"
            return
        if self.carry:
            self.model_banner = (f"Named objects | pick / move / place | {', '.join(self.project.carry['objects'])} "
                                 f"| detector {self.project.carry['detector'].name}")
            return
        if self.lstm_path:
            self._load_explicit_lstm(self.lstm_path)
        else:
            self._load_promoted_lstm()
        self._load_cnn()

    def _adopt_contract(self, name: str, meta: Optional[dict], input_dim: Optional[int]):
        """Build exactly the inputs this model was trained on: its recorded
        feature_layout, sample_every and rack_normalized (no fields = legacy
        pose132, every frame; unrecorded rack = config). Refuse only a model
        whose actual input dim contradicts its own recorded layout - then
        there is no way to know which of the two is true."""
        from pipeline.hmr_backend import check_pose_source
        # The pose source actually running (a requested HMR that failed to
        # load means MediaPipe is), against the one the model was trained on.
        check_pose_source(name, meta or {}, self.hmr.backend_name if self.hmr else "none")
        contract = contract_of(meta or {})
        # Detector-source guard: a confirmed real bug (2026-09-27 audit) had
        # the deployed LSTM trained on HSV box detections but served on
        # YOLO's - same 11 object slots, different distribution, and nothing
        # caught it because no checkpoint recorded which detector built its
        # training data. Refuse a KNOWN mismatch; a checkpoint that predates
        # this fix (detector_backend unrecorded) only gets a loud warning,
        # since refusing every currently-deployed model outright would just
        # break the pipeline rather than fix anything.
        trained_detector = contract["detector_backend"]
        live_detector = type(self.hsv_detector).__name__
        if trained_detector is None:
            logger.warning(
                "%s: detector_backend is unrecorded - "
                "cannot verify it was trained on %s. Rebuild sequences and retrain "
                "to close this gap.", name, live_detector)
        elif trained_detector != live_detector:
            raise RuntimeError(
                f"{name}: detector mismatch. Trained on {trained_detector!r} but this "
                f"runtime serves {live_detector!r} (config DETECTOR_BACKEND). Same object "
                f"feature slots, different distribution: refusing to run rather than "
                f"degrade silently. Rebuild sequences with the current detector and retrain.")
        # Same class, other weights: a re-trained YOLO keeps the backend name
        # and still shifts the object slots (the 2026-09-30 retrain did exactly
        # this to the cached sequences). The default detector must be the one
        # the model was trained on; --detector-weights is a deliberate
        # experiment, so it runs, flagged on the banner.
        weights_note = ""
        if trained_detector is not None:
            conflicts, unrecorded = contract_mismatch(
                contract, detector_contract(self.hsv_detector), DETECTOR_KEYS[1:])
            if conflicts and not self._explicit_detector_weights:
                raise RuntimeError(
                    f"{name}: trained on different detector weights than this runtime "
                    f"serves ({'; '.join(conflicts)}). Rebuild sequences with the current "
                    f"detector and retrain, or restore the detector it was trained on.")
            if conflicts:
                weights_note = " | DETECTOR WEIGHTS DIFFER FROM TRAINING"
                logger.warning("%s: %s", name, "; ".join(conflicts))
            elif unrecorded:
                logger.warning("%s: %s unrecorded - cannot verify it was trained on the "
                               "detector weights now loaded.", name, ", ".join(unrecorded))
        layout = contract["feature_layout"]
        want = LAYOUT_DIMS.get(layout)
        if want is None or (input_dim is not None and int(input_dim) != want):
            raise RuntimeError(
                f"{name}: model takes {input_dim}-dim frames but records layout "
                f"{layout!r} ({want}-dim). Refusing to start rather than guess.")
        self.feature_layout = layout
        self.sample_every = contract["sample_every"]
        rack = contract["rack_normalized"]
        if rack is not None:
            if rack and self.rack_normalizer is None:
                self.rack_normalizer = RackFrameNormalizer(angle_ema=RACK_ANGLE_EMA,
                                                           scale_ema=RACK_SCALE_EMA)
            elif not rack:
                self.rack_normalizer = None
        rack_txt = ("on" if self.rack_normalizer is not None else "off") + (
            "" if rack is not None else " (unrecorded, from config)")
        self.model_banner = (
            f"MODEL {Path(name).name} | {layout} ({want}-d) | "
            f"1 sample / {1000.0 * self.sample_every / FPS:.0f} ms | rack {rack_txt}"
            f"{weights_note}")
        if self.project is None and (layout != FEATURE_LAYOUT or self.sample_every != SAMPLE_EVERY):
            self.model_banner += " | NOT THE DEPLOYED CONTRACT"
        logger.warning("Serving %s", self.model_banner)

    def _load_explicit_lstm(self, path: str):
        """Serve a chosen .pt (PyTorch) under the contract it records."""
        from train.train_lstm import HARLSTMClassifier
        ckpt = load_checkpoint(path)
        label_map = {int(k): int(v) for k, v in ckpt.get("idx_to_label", {}).items()}
        if self.project is not None:
            if not self.project.library:
                self.project.check_labels(ckpt)
            recorded_project = ckpt.get("project_id")
            if recorded_project is not None and recorded_project != self.project.id:
                raise ValueError(f"{path} was trained for project {recorded_project!r}, expected {self.project.id!r}")
            labels = set(label_map.values())
            expected_labels = set(ACTIONS) if self.project.library else self.project.step_ids
            if (set(label_map) != set(range(ckpt["num_classes"])) or len(labels) != len(label_map)
                    or labels - {0} != expected_labels):
                raise ValueError(f"{path} must map classifier outputs to project step IDs "
                                 f"{sorted(expected_labels)}, with optional idle label 0. "
                                 f"Found {sorted(labels)}.")
            if ckpt.get("window", SEQUENCE_WINDOW) != SEQUENCE_WINDOW:
                raise ValueError(f"{path} must use {SEQUENCE_WINDOW} samples per window")
            if recorded_project is None and not self.project.library:
                logger.warning("%s records step IDs but no project ID. Check that the labels have the same meaning.", path)
        self._adopt_contract(path, ckpt, ckpt["feature_dim"])
        self.lstm_model = HARLSTMClassifier(
            feature_dim=ckpt["feature_dim"], hidden_size=ckpt["hidden_size"],
            num_layers=ckpt["num_layers"], num_classes=ckpt["num_classes"])
        self.lstm_model.load_state_dict(ckpt["model_state"])
        self.lstm_model.eval()
        self._lstm_label_map = label_map

    def _load_promoted_lstm(self):
        """Load models/lstm_classifier.{onnx,pt} and serve it under the
        contract its .pt records - loudly (banner + WARNING), so whichever
        model is running is never a surprise."""
        # LSTM — prefer ONNX, fallback to PyTorch
        if LSTM_USE_ONNX and ORT_AVAILABLE and Path(LSTM_ONNX_PATH).exists():
            try:
                sess_opts = ort.SessionOptions()
                sess_opts.intra_op_num_threads = 4
                sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                self.lstm_ort_sess = ort.InferenceSession(
                    str(LSTM_ONNX_PATH),
                    sess_options=sess_opts,
                    providers=["CPUExecutionProvider"],
                )
                logger.info("LSTM ONNX session loaded: %s", LSTM_ONNX_PATH)
            except Exception as e:
                logger.warning("LSTM ONNX load failed: %s", e)
        onnx_dim = None
        if self.lstm_ort_sess is not None:
            onnx_dim = self.lstm_ort_sess.get_inputs()[0].shape[-1]
            onnx_dim = onnx_dim if isinstance(onnx_dim, int) else None

        # Label map + recorded contract live in the .pt beside the ONNX.
        ckpt = None
        if Path(LSTM_PATH).exists():
            try:
                ckpt = load_checkpoint(LSTM_PATH)
                raw_map = ckpt.get("idx_to_label", {})
                self._lstm_label_map = {int(k): int(v) for k, v in raw_map.items()}
            except Exception as e:
                logger.warning("LSTM checkpoint %s unreadable: %s", LSTM_PATH, e)

        if ckpt is not None:
            self._adopt_contract(LSTM_PATH, ckpt, ckpt.get("feature_dim"))
            if onnx_dim is not None and onnx_dim != LAYOUT_DIMS[self.feature_layout]:
                raise RuntimeError(
                    f"{LSTM_ONNX_PATH} takes {onnx_dim}-dim frames but {LSTM_PATH} records "
                    f"layout {self.feature_layout!r} ({LAYOUT_DIMS[self.feature_layout]}-dim): "
                    f"the pair was not promoted together.")
            if self.lstm_ort_sess is not None:
                self._require_promoted_pair(ckpt)
        elif self.lstm_ort_sess is not None:
            # No .pt: nothing records a contract, so it can only be legacy.
            self._adopt_contract(LSTM_ONNX_PATH, None, onnx_dim)

        if self.lstm_ort_sess is None and ckpt is not None:
            try:
                from train.train_lstm import HARLSTMClassifier
                self.lstm_model = HARLSTMClassifier(
                    feature_dim  = ckpt["feature_dim"],
                    hidden_size  = ckpt["hidden_size"],
                    num_layers   = ckpt["num_layers"],
                    num_classes  = ckpt["num_classes"],
                )
                self.lstm_model.load_state_dict(ckpt["model_state"])
                self.lstm_model.eval()
                logger.info("LSTM loaded (PyTorch): val_acc=%.3f", ckpt.get("val_acc", 0))
            except Exception as e:
                logger.warning("LSTM load failed: %s", e)
        elif self.lstm_ort_sess is None:
            logger.warning("LSTM not found at %s — train first.", LSTM_PATH)

    def _require_promoted_pair(self, ckpt: dict):
        """The ONNX graph must be this checkpoint. Equal input dims do not
        show that: a retrain that refreshed only one of the two files leaves
        another generation's graph under this checkpoint's labels and
        contract. Same probe tools/promote_model.py releases on."""
        from train.train_lstm import HARLSTMClassifier
        reference = HARLSTMClassifier(
            feature_dim=ckpt["feature_dim"], hidden_size=ckpt["hidden_size"],
            num_layers=ckpt["num_layers"], num_classes=ckpt["num_classes"])
        reference.load_state_dict(ckpt["model_state"])
        reference.eval()
        probe = np.random.default_rng(0).standard_normal(
            (1, SEQUENCE_WINDOW, int(ckpt["feature_dim"]))).astype(np.float32)
        got = self.lstm_ort_sess.run(None, {self.lstm_ort_sess.get_inputs()[0].name: probe})[0]
        with torch.no_grad():
            want = reference(torch.from_numpy(probe)).numpy()
        if got.shape != want.shape or not np.allclose(got, want, atol=1e-3):
            raise RuntimeError(
                f"{LSTM_ONNX_PATH} is not the model in {LSTM_PATH} (outputs differ on the same "
                f"window): the pair was not promoted together. Run tools/promote_model.py on "
                f"the checkpoint.")

    def _load_cnn(self):
        # CNN (ONNX preferred for speed) — only loaded eagerly when the
        # ensemble is actually enabled; otherwise this used to load a session
        # that nothing ever called (pure startup memory/latency for zero
        # effect on any prediction).
        self._cnn_idx_to_step = {}
        if self.enable_cnn_ensemble:
            if ORT_AVAILABLE and Path(CNN_ONNX_PATH).exists():
                try:
                    sess_opts = ort.SessionOptions()
                    sess_opts.intra_op_num_threads = 4
                    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                    self.cnn_session = ort.InferenceSession(
                        CNN_ONNX_PATH,
                        sess_options=sess_opts,
                        providers=["CPUExecutionProvider"],
                    )
                    logger.info("CNN ONNX session loaded: %s", CNN_ONNX_PATH)
                except Exception as e:
                    logger.warning("CNN ONNX load failed: %s", e)
            elif Path(CNN_MODEL_PATH).exists():
                logger.info("CNN .pt found but ONNX preferred. Export with train_cnn._export_onnx()")

            # Class-index -> step-id map, needed regardless of ONNX/PyTorch —
            # only the .pt checkpoint carries train_cnn.py's label_map.
            if Path(CNN_MODEL_PATH).exists():
                try:
                    ckpt = load_checkpoint(CNN_MODEL_PATH)
                    raw_map = ckpt.get("label_map", {})  # {step_id: class_idx}
                    self._cnn_idx_to_step = {int(v): int(k) for k, v in raw_map.items()}
                except Exception as e:
                    logger.warning("CNN label map load failed: %s", e)

            if self.cnn_session is None:
                logger.warning("CNN ensemble enabled but no usable CNN model found/loaded — "
                               "ensemble will behave as LSTM-only until a CNN is trained.")

    # ── Callbacks ─────────────────────────────────────────────────────────────

    def _publish(self, event, payload):
        if self.gui_queue:
            try:
                self.gui_queue.put_nowait((event, payload))
            except queue.Full:
                pass

    def _bind_callbacks(self):
        sm, publish = self.state_machine, self._publish

        def on_step_started(rec: StepRecord):
            self.exp_logger.log_step_start(rec.step_id, rec.name, rec.confidence)

        def on_step_completed(rec: StepRecord):
            self.exp_logger.log_step_complete(
                rec.step_id, rec.name, rec.confidence, rec.duration_sec or 0.0,
                recovered=rec.recovered, manual=bool(sm.step(rec.step_id).get("manual")),
            )
            if sm.current_step:
                self.voice.alert_step_complete(sm.step(rec.step_id), sm.current_step)
            publish("step_complete", rec)

        def on_step_skipped(expected_id: int, observed_id: int):
            step = sm.current_step
            name = step["name"]
            self.exp_logger.log_step_skipped(expected_id, name, observed_id)
            if self._announced_hold_step == expected_id:         # the crew goes on without it
                self.voice.alert_too_early(sm.step(observed_id), step)
            else:
                self._announced_hold_step = expected_id
                self.voice.alert_skip(step)
            publish("step_skipped", expected_id)

        def on_out_of_sequence(expected_id: int, observed_id: int):
            self.exp_logger.log_out_of_sequence(expected_id, observed_id)
            self.voice.alert_out_of_sequence(sm.step(observed_id), sm.current_step)
            publish("out_of_sequence", expected_id)

        def on_step_recovered(rec: StepRecord, observed_id: int | None):
            self.exp_logger.log_alert(
                f"Recovery confirmed: step {rec.step_id} corrected after observed step {observed_id}."
            )
            publish("step_recovered", rec.step_id)

        def on_experiment_complete():
            summary = self.state_machine.get_status_summary()
            completed = sum(1 for s in summary["steps"] if s["status"] == "COMPLETED")
            # StepStatus.SKIPPED is never actually assigned (holds are always
            # resolved by correction, not abandonment) — this stays for a
            # possible future policy change. recovery_events is the real
            # signal for "did this run need a hold/correction."
            skipped   = sum(1 for s in summary["steps"] if s["status"] == "SKIPPED")
            self.exp_logger.log_experiment_complete(
                summary["elapsed_sec"], completed, skipped,
                recovery_events=summary["recovery"]["events"],
            )
            self.voice.alert_experiment_complete()
            publish("experiment_complete", summary)

        sm.on_step_started        = on_step_started
        sm.on_step_completed      = on_step_completed
        sm.on_step_skipped        = on_step_skipped
        sm.on_out_of_sequence     = on_out_of_sequence
        sm.on_step_recovered      = on_step_recovered
        sm.on_experiment_complete = on_experiment_complete

    def configure(self, voice, reminder_seconds, recording, streaming, stream_host, stream_port, camera=None):
        """Apply the settings of the monitor page (gui/console.py), before or during a run."""
        self.voice.switch(voice)
        self._reminder_interval = reminder_seconds
        self.outputs = recording, (stream_host or STREAM_HOST, stream_port) if streaming else None

    def repeat_instruction(self):
        step = self.state_machine.current_step
        if step is not None:
            self.voice.alert_repeat(step)

    def hear(self, sentence: str):
        """Something was said near the microphone; another thread tells it. Only what is meant for the program is
        answered, shown and logged."""
        words = self._questions.addressed(sentence)
        if words is None:
            return
        since = 0 if self._began is None else time.monotonic() - self._began
        text, confirmed = answer(words, self.state_machine, checking=self._unchecked_since is None, seconds=since)
        if confirmed is not None:
            self.manual_requests.put(confirmed)            # as from the page. The voice says so when it is done
        if text:
            self.voice.speak(text, after=True)
        if self._guidance_started:                         # the log of a run begins with its start
            self.exp_logger.log_heard(words, text)
        self._publish("heard", {"words": words, "answer": text})
        if self.monitor is not None:
            self.monitor.show()

    def _mind_microphone(self):
        """Whoever asks and gets no answer must know why, and when it works again."""
        ears = self.voice.ears
        if self._unheard == bool(ears["problem"]) or self.state_machine.current_step is None:
            return
        self._unheard = not self._unheard
        if self._unheard:
            self.exp_logger.log_alert(ears["problem"])
        if ears["on"]:                                     # else somebody has switched it off
            self.voice.alert_microphone(works=not self._unheard)

    def _start_guidance(self, source=None):
        if not self._guidance_started:
            self._guidance_started, self._began = True, time.monotonic()
            self.voice.alert_experiment_start(self.state_machine.current_step,
                                              self.project.name if self.project else None)
            self.exp_logger.log_experiment_start(source)

    def _guide_waiting(self, t: float):
        """Repeat the expected action when a step has gone unconfirmed for a while."""
        step = self.state_machine.current_step
        if not self._guidance_started or step is None or not self._reminder_interval or self._unchecked_since is not None:
            return
        ears = self.voice.ears
        if (self._guidance_time is None or t < self._guidance_time or self._guidance_cue != self.voice.spoken
                or (self.voice.saying and ears["device"])):                      # nobody hears the crew meanwhile
            self._guidance_time = t
            self._guidance_cue = self.voice.spoken
        elif t - self._guidance_time >= self._reminder_interval + (LET_FINISH_S if ears["speaking"] else 0):           # not before an answer
            self.voice.alert_waiting(step)
            self._guidance_time = t
            self._guidance_cue = self.voice.spoken

    # ── Per-Frame Processing (Optimized) ─────────────────────────────────────

    def _run_lstm_inference(self) -> tuple[int, float, float]:
        """
        Run LSTM on current skeleton buffer.
        Returns (predicted_step_id, confidence, entropy). entropy is the
        Shannon entropy (nats) of the full softmax - see config.STEP_ENTROPY_MAX
        for why this rides alongside the scalar confidence rather than
        replacing it. Prefers ONNX Runtime for speed.
        """
        if not self.skeleton_buffer.full:
            return 0, 0.0, 0.0

        seq = self.skeleton_buffer.array()                   # (T, features)
        x = seq[np.newaxis, ...].astype(np.float32)          # (1, T, features)
        if self.lstm_ort_sess is not None:                   # ONNX Runtime, faster
            input_name = self.lstm_ort_sess.get_inputs()[0].name
            probs = self._softmax(self.lstm_ort_sess.run(None, {input_name: x})[0][0])
        elif self.lstm_model is not None:
            with torch.no_grad():
                probs = torch.softmax(self.lstm_model(torch.from_numpy(x)), dim=1)[0].cpu().numpy()
        else:
            return 0, 0.0, 0.0
        return self.step_reader.read(seq, probs, self._lstm_label_map, self.feature_layout)

    @staticmethod
    def _softmax(x):
        """NumPy softmax for ONNX path."""
        e = np.exp(x - np.max(x))
        return e / e.sum()

    # ── Optional CNN ensemble signal (off by default, see config) ───────────

    def _append_cnn_frame(self, frame_rgb_full: np.ndarray):
        """Resize + buffer one frame for the CNN's temporal stack. Cheap;
        only called when enable_cnn_ensemble."""
        small = cv2.resize(frame_rgb_full, (CNN_IMG_SIZE, CNN_IMG_SIZE))
        self.frame_stack_buffer.append(small)

    def _run_cnn_inference(self) -> tuple[int, float]:
        """
        Run the CNN on the current frame-stack buffer. Mirrors
        FrameStackDataset's exact (non-augmented) preprocessing in
        train/train_cnn.py, since that's the distribution the model actually
        learned — resize, RGB, stack-as-channels, ImageNet-ish normalize.
        Returns (predicted_step_id, confidence); (0, 0.0) if unavailable.
        """
        if self.cnn_session is None or len(self.frame_stack_buffer) < CNN_NUM_FRAMES_IN:
            return 0, 0.0

        frames = list(self.frame_stack_buffer)  # each (CNN_IMG_SIZE, CNN_IMG_SIZE, 3) RGB uint8
        stacked = np.concatenate(frames, axis=-1)               # (H, W, N*3)
        stacked = stacked.transpose(2, 0, 1).astype(np.float32) / 255.0

        mean = np.array([0.485, 0.456, 0.406] * CNN_NUM_FRAMES_IN, dtype=np.float32).reshape(-1, 1, 1)
        std  = np.array([0.229, 0.224, 0.225] * CNN_NUM_FRAMES_IN, dtype=np.float32).reshape(-1, 1, 1)
        stacked = (stacked - mean) / (std + 1e-7)

        x = stacked[np.newaxis, ...].astype(np.float32)  # (1, N*3, H, W)
        input_name = self.cnn_session.get_inputs()[0].name
        logits = self.cnn_session.run(None, {input_name: x})[0]
        probs = self._softmax(logits[0])
        cls_idx = int(np.argmax(probs))
        conf = float(probs[cls_idx])
        step_id = self._cnn_idx_to_step.get(cls_idx, cls_idx + 1)
        return int(step_id), conf

    def _fuse_predictions(self, lstm_step: int, lstm_conf: float,
                          cnn_step: int, cnn_conf: float) -> tuple[int, float, bool]:
        """
        Combine the LSTM's temporal-sequence prediction with the CNN's
        frame-level prediction. Returns (step_id, confidence, uncertain).

        When uncertain is True the caller must NOT feed this into the state
        machine — this is the concrete implementation of the PS explainer's
        own stated principle: "if the system isn't confident about what
        it's seeing, it shouldn't silently pass or fail the step ... it
        should ask the astronaut for a quick confirmation instead." Two
        independently-confident models disagreeing is exactly that
        situation, not a case to average or coin-flip through.
        """
        lstm_ok = lstm_step > 0 and lstm_conf >= STEP_CONFIDENCE_THRESHOLD
        cnn_ok  = cnn_step > 0 and cnn_conf >= CNN_CONFIDENCE_THRESHOLD

        if lstm_ok and cnn_ok:
            if lstm_step == cnn_step:
                return lstm_step, max(lstm_conf, cnn_conf), False
            return 0, 0.0, True  # both confident, but disagree
        if lstm_ok:
            return lstm_step, lstm_conf, False
        if cnn_ok:
            return cnn_step, cnn_conf, False
        return 0, 0.0, False  # neither confident — idle, same as today

    def _handle_uncertain(self, lstm_step: int, lstm_conf: float,
                          cnn_step: int, cnn_conf: float):
        """Log a disagreement between two individually confident models."""
        expected = self.state_machine.expected_step_id
        self.exp_logger.log_uncertain(expected, lstm_step, cnn_step, lstm_conf, cnn_conf)
        self._publish("uncertain", {
            "expected_step_id": expected,
            "lstm_step": lstm_step, "lstm_confidence": lstm_conf,
            "cnn_step": cnn_step, "cnn_confidence": cnn_conf,
        })

    def _predict_and_feed_state_machine(self) -> tuple[int, float]:
        """
        Run LSTM inference (always) and, when enable_cnn_ensemble, fuse it
        with a CNN frame-level prediction before feeding the state machine.
        Shared by process_frame() and run() so the fusion/uncertainty policy
        lives in exactly one place. Returns (step_id, confidence) for
        HUD/GUI display — when uncertain, this is the LSTM's own raw result
        (for display continuity only; the state machine was not fed).
        """
        lstm_step, lstm_conf, lstm_entropy = self._run_lstm_inference()

        if getattr(self, "verifier", None) is not None:
            step = self.verifier.observe(lstm_step, lstm_conf, lstm_entropy, self._viz_t,
                                         self._prev_dets or [])
            return (step, lstm_conf) if step else (0, 0.0)
        if not self.enable_cnn_ensemble or len(self.frame_stack_buffer) < CNN_NUM_FRAMES_IN:
            self.state_machine.feed_prediction(lstm_step, lstm_conf, entropy=lstm_entropy)
            return lstm_step, lstm_conf

        cnn_step, cnn_conf = self._run_cnn_inference()
        fused_step, fused_conf, uncertain = self._fuse_predictions(
            lstm_step, lstm_conf, cnn_step, cnn_conf
        )
        if uncertain:
            self._handle_uncertain(lstm_step, lstm_conf, cnn_step, cnn_conf)
            return lstm_step, lstm_conf
        self.state_machine.feed_prediction(fused_step, fused_conf)
        return fused_step, fused_conf

    def _enough_readings(self, t: float) -> bool:
        """Whether the last three seconds brought enough readings to judge steps by. Everybody is told when that
        changes: a check that stands still must not look like one that finds nothing wrong."""
        times = self._read_at
        times.append(t)
        while len(times) > 1 and times[1] <= t - RATE_SPAN_S:                # the one before stays: a long gap counts in full
            times.popleft()
        span, since, step = t - times[0], self._unchecked_since, self.state_machine.current_step
        if span > 0:
            self.rate = round((len(times) - 1) / span, 1)
        if step is None:
            self._unchecked_since = None                  # nothing is left to check
        elif span >= RATE_SPAN_S:
            if since is None and self.rate < self._least_rate:
                self._pause_checking(t, f"only {self.rate} pictures a second are analysed, at least {self._least_rate} are needed.")
            elif since is not None and self.rate >= 1.25 * self._least_rate:
                self._unchecked_since = None
                self._tell_check("check_resumed", f"Steps are being checked again after {t - since:.0f} s.")
                self.voice.alert_checked_again(step)
        return self._unchecked_since is None

    def _pause_checking(self, t: float, why: str):
        """What was seen before must not count afterwards. _enough_readings() notices when it can go on."""
        self._unchecked_since, self._last_pred = t, (0, 0.0)
        self.state_machine.clear_evidence()
        self._tell_check("check_paused", f"Steps are not being checked: {why}")
        self.voice.alert_unchecked()

    def _camera_stalled(self):
        """The camera has sent nothing for three seconds, and no error either. It may still go on."""
        if self._running and self._unchecked_since is None and self.state_machine.current_step is not None:
            self.rate = 0.0
            self._pause_checking(time.monotonic(), "the camera sends no pictures.")
            if self.monitor is not None:
                self._show([], *self._last_pred)
            else:
                self._push_gui_status()

    def _camera_lost(self):
        """The camera's pictures have ended. That is a loss unless somebody stopped the run or all steps are confirmed."""
        if self._running and self.state_machine.current_step is not None:
            self._tell_check("camera_lost", "The camera has stopped sending pictures. Steps are no longer checked.")
            self.voice.alert_camera_lost()
            self._running = False                          # the crew knows: no second message if something fails from here on
            if self.monitor is not None:                   # now, because close() waits until the voice has finished
                self.monitor.show(phase="ended")

    def _say_stopped(self, error: BaseException):
        """Tell the crew that an error has ended the check. After Ctrl-C, Stop, a lost camera or the last step, they know."""
        if isinstance(error, Exception) and self._running and self.state_machine.current_step is not None:
            self.voice.alert_stopped(self._guidance_started)

    def _show_stopped(self, error: BaseException):
        """The same for the window, the page and the log. Before close(), which waits until the voice has finished."""
        if self.gui_queue:
            self.gui_queue.put(("stopped", repr(error)), timeout=5)
        if self.monitor is not None and isinstance(error, Exception):
            self.monitor.show(phase="error", error=f"Monitoring stopped. {error}")
        self.exp_logger.log_alert(f"Monitoring stopped: {error!r}")

    def _tell_check(self, event, text):
        logger.warning(text)
        self.exp_logger.log_alert(text)
        self._publish(event, None)

    def _ingest(self, features: np.ndarray, t: float, label=None) -> int:
        """Offer one timestamped frame's model features to the window; classify
        and feed the state machine once per SAMPLE it emits (possibly 0, 1 or
        several per frame). This is the single sampling gate for BOTH run()
        and process_frame(), and a sample is the unit STEP_CONFIRM_FRAMES is
        expressed in. `label` (sim/eval only) rides along with the sample.
        Returns the number of samples emitted."""
        self._viz_t = float(t)
        checking = self._enough_readings(t)
        self._mind_microphone()
        if getattr(self, "carry", None):
            while not self.manual_requests.empty():
                self.state_machine.confirm_manual(self.manual_requests.get_nowait())
            step = checking and self.carry.deliver(self.carry.observe(t, self._prev_dets, self._observed_pose,
                                                                     (FRAME_WIDTH, FRAME_HEIGHT)), self.state_machine, t)
            if step:
                self._last_pred = step, 1.0
            self._guide_waiting(t)
            return 1
        if getattr(self, "transfer", None):
            event = self.transfer.observe(t) if checking else None
            if event:
                self._last_pred = self.state_machine.verified_transfer(*event), event[1]
            self._guide_waiting(t)
            return 1
        if getattr(self, "verifier", None) is not None:
            while not self.manual_requests.empty():
                if self.state_machine.confirm_manual(self.manual_requests.get_nowait()):
                    self.skeleton_buffer.clear()
                    self._last_pred = (0, 0.0)
                    self.verifier = ProcedureVerifier(self.state_machine)
            self.verifier.track(t, self._prev_dets or [], self._observed_pose, (FRAME_WIDTH, FRAME_HEIGHT))
        def on_sample():
            if checking and self.skeleton_buffer.full:
                self._last_pred = self._predict_and_feed_state_machine()
        resets = self.skeleton_buffer.gap_resets
        n = self.skeleton_buffer.push(features, t, label, on_sample)
        if self.skeleton_buffer.gap_resets != resets:
            logger.warning("Frame gap > %.1f s: model window cleared, warming up again.",
                           self.skeleton_buffer.max_gap)
        self._guide_waiting(t)
        return n

    def _perceive(self, frame: np.ndarray, timings: Optional[dict] = None):
        """HSV + pose for the current frame via the shared perceive()."""
        if self.hmr is not None and self.hmr.available:
            started = time.perf_counter()
            dets = self.hsv_detector.detect(frame)
            after_boxes = time.perf_counter()
            pose, _ = self.hmr.get_pose_features(self._frame_rgb_full)
            if timings is not None:
                timings.update(hsv_ms=(after_boxes - started) * 1000,
                               pose_ms=(time.perf_counter() - after_boxes) * 1000)
        else:
            dets, pose = perceive(frame, self._frame_rgb_full, self.hsv_detector,
                                  self.mp_wrapper, self._prev_dets, self.threaded, timings)
        self._observed_pose = pose
        self._prev_dets = dets
        return dets, pose

    def _display_depth(self, pose):
        if self._pose_search is not None:
            small = cv2.resize(self._frame_rgb_full, (640, 360))
            self._image_pose = self._pose_search.consensus(small, self._image_pose)
            if self._image_pose is not None:
                pose = self._image_pose
        rgb_pose = None
        world = self.mp_wrapper.last_world if self.mp_wrapper is not None else None
        need_rgb = self.viz_3d in ("hmr", "refined") or world is None or world[_CORE_JOINTS, 3].mean() < 0.5
        rgb = self._frame_rgb_full
        if self._viz_hmr is not None and self._viz_hmr.available and need_rgb:
            if self.hmr is not None and self.hmr.available:
                if self.hmr.backend_name == "custom":
                    rgb_pose = pose
                else:
                    rgb_pose, _ = self._viz_hmr.get_pose_features(rgb)
            else:
                rgb_pose = self._viz_hmr.custom_from_pose(rgb, pose)
        self._depth_source = "RGB HMR"
        if self._depth_lifter is not None and (self.hmr is None or not self.hmr.available):
            size = (rgb.shape[1], rgb.shape[0])
            lifted = self._depth_lifter.lift(pose, size, rgb_pose)
            if lifted is not None:
                self._depth_source = ("BAS skeleton + RGB depth" if rgb_pose is not None and np.any(rgb_pose)
                                      else "BAS skeleton depth")
                if self._pose_refiner is not None:
                    refined = self._pose_refiner.refine(pose, rgb_pose, lifted, size, self._relative_refiner)
                    if refined is not lifted:
                        lifted = refined
                        self._depth_source = "Refined BAS pose"
                joints = lifted.reshape(33, 4)
                joints[:, 2] = self._depth_filter(joints[:, 2], self._viz_t)
                return lifted
        self._depth_filter.reset()
        return rgb_pose

    def _feed_body(self, frame, t):
        """Start on this frame's 3D bodies beside the rest. While a live camera's last search still runs, the
        frame is left out instead: waiting would stretch the time between the frames the evidence is made of."""
        if self.body_view is None:
            return
        self.body_view.now = t
        if not (self._live and self.body_view.busy()):
            self._body_try(self.body_view.feed, frame, t)

    def _body_try(self, work, *args):
        """One step of the 3D body. A failure turns it off for good: a drawing aid must not stop the monitor."""
        try:
            return work(*args)
        except Exception:
            logger.exception("The 3D body failed. The monitor goes on with the MediaPipe skeleton.")
            self.body_view, self.viz_3d = None, "blazepose"

    def _frame_features(self, skel: np.ndarray, detections: list) -> np.ndarray:
        return build_frame_features(skel, detections, (FRAME_WIDTH, FRAME_HEIGHT),
                                    self.rack_normalizer, self.feature_layout)

    def _annotate_frame(self, frame: np.ndarray,
                        detections: list,
                        pred_step: int,
                        confidence: float,
                        skel: Optional[np.ndarray] = None,
                        hmr_feats: Optional[np.ndarray] = None) -> np.ndarray:
        """Monitor view: the camera frame with the perceived body and boxes,
        plus a side panel (3D pose + objects, current/next step, 8-step
        checklist). Display-only - see pipeline/pose_viz.py; nothing drawn
        here reaches the features or the LSTM.

        Returns an image SIDE_PANEL_W pixels wider than `frame` (the
        recorder and network stream take the raw frame, not this one)."""
        t = self._viz_t
        fh, fw = frame.shape[:2]
        view = frame.copy()
        status = self.state_machine.get_status_summary()
        if self.project:
            status["project_name"] = self.project.name
        current = status.get("current_step")
        task = tuple((current or {}).get("required_objects") or ())

        display_pose = skel
        if self.viz_3d == "refined" and self._image_pose is not None:
            display_pose = self._image_pose
        elif self._depth_source == "BAS skeleton + RGB depth" and self.viz_3d != "refined":
            display_pose = hmr_feats
        skel_s = self._stab2d(display_pose if display_pose is not None and np.any(display_pose) else None, t)
        mask = self.mp_wrapper.last_mask if self.mp_wrapper is not None else None
        overlay = skel_s
        if self.multiview is not None:
            overlay, measured = self.multiview.frame(self.frame_idx - 1)
        boxes = self._box_track(detections)

        if self.body_view is not None and not (self._live and self.body_view.busy()):
            self._body_try(self.body_view.finish)  # started when this frame came in
        bodies = self.body_view
        if bodies is not None:
            skel_s, solid = bodies.landmarks((fw, fh))
            self._body_try(bodies.draw, view, [b["box"] for b in boxes if b["label"] != "main_box"])
        else:
            pv.draw_body_overlay(view, overlay, mask)

        # 3D body: BlazePose's metric world skeleton from the same inference
        # when the body is well seen (rigid bones, smoothed); HMR3DNet only as
        # a fallback where MediaPipe loses the body (e.g. strong roll).
        joints, caption = None, "3D: no body"
        world = self.mp_wrapper.last_world if self.mp_wrapper is not None else None
        if self.multiview is not None:
            joints = measured
        elif bodies is not None:
            joints, caption = solid, "3D body from the skeleton. Depth is estimated."
        elif self._stab2d.rejected and self._last_joints3d is not None:
            joints, caption = self._last_joints3d, "3D: holding last good pose (glitched frame rejected)"
        elif self.viz_3d != "blazepose" and hmr_feats is not None and np.any(hmr_feats) and skel_s is not None:
            # 2D->3D lift: x/y from the 2D skeleton drawn on the crew member,
            # depth from HMR3DNet (hip-relative), both scaled so torso ~0.5 m.
            h = np.asarray(hmr_feats, dtype=np.float64).reshape(33, 4)
            p2 = np.asarray(skel_s, dtype=np.float64).reshape(33, 4)
            lifted = p2.copy()
            lifted[:, 2] = h[:, 2]
            lifted[:, 3] = np.minimum(p2[:, 3], h[:, 3])
            rig = self._rig3d(pv.display_body(lifted, (fw, fh)), t)
            joints = np.c_[pv.to_yup(rig[:, :3]), rig[:, 3]]
            caption = f"3D: {self._depth_source} (estimated scale)"
        elif world is not None and float(world[_CORE_JOINTS, 3].mean()) >= 0.5:
            rig = self._rig3d(world, t)
            joints = np.c_[pv.to_yup(rig[:, :3]), rig[:, 3]]
            caption = f"3D: BlazePose world, rigid bones | vis {float(world[_CORE_JOINTS, 3].mean()):.2f}"
        elif hmr_feats is not None and np.any(hmr_feats):
            h = np.asarray(hmr_feats, dtype=np.float64).reshape(33, 4)
            rig = self._rig3d(pv.display_body(h, (fw, fh)), t)
            joints = np.c_[pv.to_yup(rig[:, :3]), rig[:, 3]]
            caption = f"3D: HMR3DNet fallback | conf {float(h[:, 3].mean()):.2f}"
        if joints is not None:
            self._last_joints3d = joints
        status["pose_views"] = self.multiview is not None or self.viz_3d == "refined"
        objs = []
        if joints is not None and not status["pose_views"]:
            objs = pv.place_objects(skel_s, joints, boxes, (fw, fh))

        def scene(v):
            if status["pose_views"] and joints is not None:
                pv.render_pose_views(v, joints, measured=self.multiview is not None)
                return
            if bodies is not None:
                self._body_try(bodies.scene, v, (fw, fh), objs, task, -32.0, caption)
                return
            if self._cam3d is None or (self._cam3d.w, self._cam3d.h) != (v.shape[1], v.shape[0]):
                self._cam3d = pv.Camera3D(v.shape[1], v.shape[0])
            pv.render_scene_3d(v, joints, objs, self._cam3d, task, caption)

        ms = float(np.mean(self._times)) * 1000 if self._times else None
        rec = status.get("recovery") or {}
        alert, spoken = "", self._spoken_line(t)
        if self._unchecked_since is not None:
            alert = "Steps are not being checked: too few pictures"
        elif spoken:
            alert = f"GUIDANCE: {spoken}"
        elif rec.get("active") and rec.get("expected_step_id"):
            step = status["current_step"]
            alert = f"Return to step {step.get('number', step['id'])} before continuing"
        panel = np.zeros((fh, SIDE_PANEL_W, 3), dtype=np.uint8)
        pv.render_side_panel(panel, status, pred_step, confidence, self.rate, ms, scene,
                             banner=self.model_banner or "", alert=alert)
        pv.draw_boxes(view, boxes, task)
        if getattr(self, "transfer", None) and current:
            color = current["action"].split("_")[1]
            tracks = self.transfer.tags.tracks
            missing = [name for name in (color, "glove") if name not in tracks]
            message = "Show marker: " + ", ".join(missing) if missing else "Tracking " + color + " box and glove"
            cv2.rectangle(view, (12, 12), (408, 52), (24, 30, 34), -1)
            cv2.putText(view, message, (22, 39), cv2.FONT_HERSHEY_SIMPLEX, .72,
                        (65, 180, 255) if missing else (140, 240, 180), 2, cv2.LINE_AA)
        return np.hstack([view, panel])

    def _spoken_line(self, t: float) -> str:
        """What the voice is saying. Without a voice, the newest message for four seconds."""
        if self.voice.spoken != self._voice_seen:
            self._voice_seen, self._voice_line = self.voice.spoken, (self.voice.history[-1], t)
        if self.voice.playing:
            return self.voice.saying or ""
        return self._voice_line[0] if self._voice_line and t - self._voice_line[1] < 4.0 else ""

    def _show(self, detections: list, pred_step: int, confidence: float) -> None:
        """Send the web monitor what was found. The video itself reaches it through _store(), so nothing is drawn here."""
        t, size = self._viz_t, (FRAME_WIDTH, FRAME_HEIGHT)
        if self.body_view is not None and not (self._live and self.body_view.busy()):
            self._body_try(self.body_view.finish)
        boxes, people, placed = self._box_track(detections), [], {}
        if self.body_view is not None:
            people = self._body_try(self.body_view.export, size) or []
        if people:
            flat, solid = self.body_view.landmarks(size)
            placed = {o["label"]: {"place": np.r_[o["center"], o["size"]].round(3).tolist(),        # metres, as the bodies
                                   "hand": {pv.L_WR: "left", pv.R_WR: "right"}.get(o["hand"])}
                      for o in pv.place_objects(flat, solid, boxes, size)}
        self.monitor.show(
            phase="live", t=t, size=size, people=people, body=self.body_view is not None,
            people_t=t if self.body_view is None or self.body_view.searched is None else self.body_view.searched,
            boxes=[{"label": b["label"], "box": np.round(b["box"], 1).tolist(), "alpha": round(b["alpha"], 2),
                    **placed.get(b["label"], {})} for b in boxes],
            reading={"step": int(pred_step), "sure": round(float(confidence), 3)}, spoken=self._spoken_line(t),
            rate=self.rate, status=self._gui_status())

    # ── Headless / simulation API ─────────────────────────────────────────────

    def process_frame(self, frame: np.ndarray,
                      injected_skel: Optional[np.ndarray] = None,
                      annotate: bool = False,
                      timestamp: Optional[float] = None,
                      label: Optional[int] = None) -> dict:
        """
        Process a single BGR frame. Always runs HSV + MediaPipe for real latency.
        If injected_skel is provided it is used for LSTM (oracle pose) so accuracy
        can be measured independently of MediaPipe on synthetic figures.

        `timestamp` is the frame's capture time in seconds; when absent the
        frame is assumed to sit on the nominal FPS clock ((n-1)/FPS), which
        keeps sim/showcase runs deterministic. `label` (ground-truth step id,
        sim/eval only) travels with the model window's samples so a caller can
        score exactly what the classifier saw (skeleton_buffer.labels()).
        """
        t0 = time.perf_counter()

        if frame is None or frame.size == 0:
            return {
                "pred_step": 0, "confidence": 0.0, "detections": [], "vis": None,
                "sampled": False,
                "timings_ms": {"hsv": 0.0, "mediapipe": 0.0, "lstm": 0.0, "total": 0.0},
            }

        self._start_guidance()
        frame = to_frame_size(frame)

        self.frame_idx += 1
        cv2.cvtColor(frame, cv2.COLOR_BGR2RGB, dst=self._frame_rgb_full)

        t = timestamp if timestamp is not None else (self.frame_idx - 1) / float(FPS)
        if annotate:
            self._feed_body(frame, t)
        t_perc = time.perf_counter()
        timings = {}
        detections, skel_mp = self._perceive(frame, timings)
        perc_ms = (time.perf_counter() - t_perc) * 1000.0
        hsv_ms = timings.get("hsv_ms", 0.0)          # threaded: not separable
        mp_ms = timings.get("pose_ms", perc_ms - hsv_ms)

        skel = injected_skel if injected_skel is not None else skel_mp
        feats = self._frame_features(skel, detections)
        if self.enable_cnn_ensemble:
            self._append_cnn_frame(self._frame_rgb_full)

        t_lstm = time.perf_counter()
        n_samples = self._ingest(feats, t, label)
        pred_step, pred_conf = self._last_pred
        lstm_ms = (time.perf_counter() - t_lstm) * 1000.0

        vis = None
        if annotate:
            hmr_feats = self._display_depth(skel_mp) if self.show_3d_panel else None
            vis = self._annotate_frame(frame, detections, pred_step, pred_conf, skel, hmr_feats)
        total_ms = (time.perf_counter() - t0) * 1000.0
        self._times.append(total_ms / 1000.0)

        return {
            "pred_step": int(pred_step),
            "confidence": float(pred_conf),
            "detections": detections,
            "vis": vis,
            "sampled": n_samples > 0,   # this frame emitted >= 1 model sample
            "samples": int(n_samples),
            "timings_ms": {
                "hsv": float(hsv_ms),
                "mediapipe": float(mp_ms),
                "lstm": float(lstm_ms),
                "total": float(total_ms),
            },
        }

    def reset_runtime(self):
        """Clear buffers and state machine for a new simulation trial."""
        self.frame_idx = 0
        if getattr(self, "transfer", None):
            self.transfer.reset()
        if getattr(self, "carry", None):
            self.carry.reset()
        self._last_pred = (0, 0.0)
        self._read_at.clear()
        self.rate = self._unchecked_since = None
        self._observed_pose = None
        self._prev_dets = None            # first frame of a trial gets no pose hint
        self.skeleton_buffer.clear()
        self.step_reader.reset()
        self.frame_stack_buffer.clear()
        self._times.clear()
        if self.mp_wrapper is not None:
            self.mp_wrapper.reset()       # re-latch the upright working angle
        if self.hmr is not None:
            self.hmr.reset()              # drop the tracked body and the reused ROMP result
        if self._viz_hmr is not None:
            self._viz_hmr.reset()
        if self.body_view is not None:
            self._body_try(self.body_view.reset)
        self._stab2d.reset()              # display-only state, see _annotate_frame
        self._image_pose = None
        self._rig3d.reset()
        self._depth_filter.reset()
        self._box_track.reset()
        self._cam3d = None
        self._last_joints3d = None
        self._voice_seen, self._voice_line = self.voice.spoken, None
        self.voice.discard_pending()
        self._guidance_started, self._began = False, None    # _began: when, by the clock on the wall
        self._guidance_time = None
        self._guidance_cue = self.voice.spoken
        self._announced_hold_step = None
        if self.rack_normalizer is not None:
            self.rack_normalizer.reset()  # re-latch rack polarity for the new trial
        self.state_machine.reset()
        if self.verifier is not None:
            self.verifier = ProcedureVerifier(self.state_machine)
            while not self.manual_requests.empty():
                self.manual_requests.get_nowait()
        self._bind_callbacks()

    def _gui_status(self) -> dict:
        """The state machine's status with the health of recording and streaming."""
        summary, streamer = self.state_machine.get_status_summary(), self.streamer        # _store() may drop it meanwhile
        summary["recording_active"], summary["recording_wanted"] = self.video_writer is not None, self.outputs[0]
        summary["streaming_active"] = streamer is not None and streamer.available
        target = self.outputs[1]
        summary["stream_target"] = f"{target[0]}:{target[1]}" if target else None
        summary["voice"] = "on" if self.voice.playing else "unavailable" if self.voice.enabled else "off"
        summary["checking"] = self._unchecked_since is None
        summary["model_banner"] = self.model_banner
        return summary

    def _push_gui_status(self):
        """Push a full state-machine status snapshot to the GUI, alongside the
        discrete step/alert events already pushed from the state-machine
        callbacks. Lets the dashboard render the checklist/current/next step
        without re-deriving state from individual events.

        Also carries live recording/streaming health, since both can be true
        one moment and false the next (a died mid-run) — a footer string set
        once at GUI construction can't reflect that.
        """
        if self.gui_queue:
            self._publish("status", self._gui_status())

    def _open_outputs(self, wanted):
        """Start or end the recording and the stream. Only the thread that writes to them comes here."""
        (record, target), (recording, streaming_to) = wanted, self._outputs_now
        fps = self._file_fps or FPS
        if record and not recording:
            stem, folder = time.strftime("experiment_%Y%m%d_%H%M%S"), Path(LOCAL_RECORDING_DIR)
            path = next(p for i in count() if not (p := folder / f"{stem}{f'_{i}' if i else ''}.mp4").exists())
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (FRAME_WIDTH, FRAME_HEIGHT))
            if writer.isOpened():
                self.video_writer = writer
                self.exp_logger.log_recording(path.name)
                logger.info("Recording to: %s", path)
            else:
                logger.error("Cannot record to %s.", path)
        elif recording and not record and self.video_writer is not None:
            self.video_writer.release()
            self.video_writer = None
        if target != streaming_to:
            if self.streamer is not None:                  # takes seconds, and the video goes on
                threading.Thread(target=self.streamer.close, name="stream end", daemon=True).start()
                self.streamer = None
            if target is not None:
                streamer = NetworkStreamer(*target, FRAME_WIDTH, FRAME_HEIGHT, fps)
                self.streamer = streamer if streamer.available else None
        self._outputs_now = wanted

    def _store(self, frame: np.ndarray, t: float) -> np.ndarray:
        """Bring a frame to the size everything works with, then record it, stream it and show it.

        A camera/video source isn't guaranteed to deliver exactly FRAME_WIDTH x FRAME_HEIGHT (cap.set() is a no-op
        for file sources and not guaranteed for webcams), and the network stream is a fixed-size raw-video pipe
        (stream_sender.py) that a mismatched frame desyncs. process_frame() does the same for its own frames."""
        frame = to_frame_size(frame)
        wanted = self.outputs                              # the page may change it any time
        if wanted != self._outputs_now:
            self._open_outputs(wanted)
        if self.video_writer:
            self.video_writer.write(frame)
        if self.streamer and not self.streamer.available:
            # The sender died mid-run (e.g. ffmpeg exited) — drop the
            # reference so the GUI status stops claiming it's active.
            self.streamer = None
        if self.streamer:
            self.streamer.write(frame)
        if self.monitor is not None:
            self.monitor.frame(frame, t)
        return frame

    def close(self):
        self._running = False
        if self._playback is not None:             # it writes to what is closed below
            self._playback.stop()
            self._playback = None
        if self.video_writer is not None:
            self.video_writer.release()
            self.video_writer = None
        if self.streamer is not None:
            self.streamer.close()
            self.streamer = None
        for backend in (self.hmr, self._viz_hmr, self._pose_search):
            if backend is not None:
                backend.close()
        if self.mp_wrapper is not None:
            self.mp_wrapper.close()
            self.mp_wrapper = None
        if self.body_view is not None:
            self.body_view.close()
        self.voice.close()

    # ── Main Loop ─────────────────────────────────────────────────────────────

    def run(self):
        """The live loop. Broken off by an error or Ctrl-C, it still tells everybody, who would go on trusting it,
        and closes the recording (unreadable otherwise)."""
        try:
            self._loop()
        except BaseException as e:
            for step in (lambda: self._say_stopped(e), lambda: self._show_stopped(e), self.close):
                try:
                    step()
                except Exception:                          # a voice that is broken, too, must not hide the error
                    logger.exception("This failed as well, after %r:", e)
            raise
        finally:
            if self._guidance_started and not self.state_machine.experiment_complete:
                self.exp_logger.log_experiment_ended(self.state_machine.current_step_idx)

    def _loop(self):
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            raise RuntimeError(f"The video {Path(self.source).name} could not be opened." if isinstance(self.source, str) else
                               "The camera could not be opened. Is it plugged in, free, and allowed for this program?")

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, FPS)
        # Frame timestamps: a camera frame is stamped with its capture time; a
        # video file with its own timeline (i / file fps), since decode speed
        # is not the time the scene was captured at.
        self._file_fps = None
        if isinstance(self.source, str):
            self._file_fps = cap.get(cv2.CAP_PROP_FPS)
            if not self._file_fps or self._file_fps <= 0:
                # e.g. an image sequence reports -1; every frame would look
                # like a >0.5 s gap and the window would never fill.
                logger.warning("Source %s reports fps=%s; assuming %d fps.",
                               self.source, self._file_fps, FPS)
                self._file_fps = float(FPS)
        self._live = self._file_fps is None or (self.monitor is not None and not self.every_frame)
        watched = self.gui_queue is not None or not self.headless

        self._start_guidance(Path(self.source).name if isinstance(self.source, str) else f"Camera {self.source}")
        # Read beside the loop, or nobody would notice that a camera hangs. Only the page leaves out pictures of a video.
        playback = self._playback = Playback(cap, self._file_fps, self._store, every=self.every_frame or self.monitor is None)

        while self._running:
            if self._file_fps is None and playback.stalled(RATE_SPAN_S):
                self._camera_stalled()
                continue
            taken = playback.read()                # already stored; frames may have been left out
            if taken is None:
                if self._file_fps is None:
                    self._camera_lost()
                logger.info("Video source exhausted.")
                break

            self.frame_idx, t_capture, frame = taken
            self.frame_idx += 1
            t_start = time.time()

            # ── Process every N frames for speed ────────────
            if self.frame_idx % PROCESS_EVERY_N_FRAMES != 0:
                # Still show last frame for smooth display
                if self.gui_queue and self.monitor is None:
                    try:
                        self.gui_queue.put_nowait(("frame", frame))
                    except queue.Full:
                        pass
                    self._push_gui_status()
                if not self.headless and self.gui_queue is None:
                    cv2.imshow("ISRO HAR Monitor", frame)
                    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                        break
                continue

            # ── Convert to RGB (shared buffer) ──────────────
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB, dst=self._frame_rgb_full)

            t = ((self.frame_idx - 1) / self._file_fps) if self._file_fps else t_capture
            if watched:
                self._feed_body(frame, t)

            # ── Parallel or sequential inference (same result either way) ──
            detections, skel = self._perceive(frame)

            feats = self._frame_features(skel, detections)
            if self.enable_cnn_ensemble:
                self._append_cnn_frame(self._frame_rgb_full)

            # ── LSTM (+ optional CNN ensemble) inference ─────
            self._ingest(feats, t)
            pred_step, pred_conf = self._last_pred

            # ── Build annotated frame & push to GUI ──────────
            if self.monitor is not None:
                self._show(detections, pred_step, pred_conf)
            elif watched:
                hmr_feats = self._display_depth(skel) if self.show_3d_panel else None
                vis = self._annotate_frame(frame, detections, pred_step, pred_conf, skel, hmr_feats)

            if self.gui_queue and self.monitor is None:
                try:
                    self.gui_queue.put_nowait(("frame", vis))
                except queue.Full:
                    pass
                self._push_gui_status()

            # ── Timing ───────────────────────────────────────
            t_elapsed = time.time() - t_start
            self._times.append(t_elapsed)

            if not self.headless and self.gui_queue is None:
                cv2.imshow("ISRO HAR Monitor", vis)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break

        # Cleanup
        self.close()
        if not playback.reading:                           # releasing it under a read that hangs crashes the program
            cap.release()
        if not self.headless and self.gui_queue is None:
            cv2.destroyAllWindows()
        logger.info("Pipeline stopped. Log: %s", self.exp_logger.get_log_path())

    def stop(self):
        self._running = False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ISRO HAR Inference Pipeline (Optimized)")
    parser.add_argument("--camera", type=int, default=CAMERA_INDEX)
    parser.add_argument("--video",  type=str, default=None,
                        help="Path to video file (uses camera if not set)")
    parser.add_argument("--stream", action="store_true",
                        help="Also push video to STREAM_HOST:STREAM_PORT via ffmpeg")
    parser.add_argument("--stream-host", type=str, default=None)
    parser.add_argument("--stream-port", type=int, default=None)
    parser.add_argument("--cnn-ensemble", action="store_true",
                        help="Fuse CNN + LSTM predictions (retrain CNN first — see train/train_cnn.py)")
    args = parser.parse_args()

    source = args.video if args.video else args.camera
    pipeline = HARPipeline(source=source,
                           enable_streaming=True if args.stream else None,
                           stream_host=args.stream_host, stream_port=args.stream_port,
                           enable_cnn_ensemble=True if args.cnn_ensemble else None)
    pipeline.run()
