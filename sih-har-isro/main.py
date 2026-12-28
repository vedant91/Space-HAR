"""
ISRO HAR — Main Entry Point
============================
Run this file to launch the full system:
    python main.py                  → full pipeline, shown on a page in your browser
    python main.py --video clip.mp4 → the same for a video file
    python main.py --share          → others in the network can watch the page too
    python main.py --gui qt         → the older window instead of the page
    python main.py --headless       → no GUI (terminal only)
    python main.py --listen         → the crew can talk to the program (docs/monitor.md)
    python main.py --stream --stream-host <ip> --stream-port 5000
                                     → also push video to that IP over UDP
    python main.py --cnn-ensemble   → fuse CNN + LSTM predictions (retrain CNN first)
    python main.py --mode demo      → run on demo video
    python main.py --mode tuner     → HSV calibration tuner
    python main.py --mode train     → run full training sequence
    python main.py --mode e2e       → data → train → space sim loop until gates pass
    python main.py --mode sim       → space simulation only (requires trained LSTM)
    python main.py --mode sim3d --render → render the Blender BAS digital twin
"""

import sys
import argparse
import logging
from pathlib import Path

# Force UTF-8 on stdout/stderr before anything prints.
#
# A stock Windows console runs cp1252, which cannot encode the check/cross
# marks and box-drawing characters used throughout this file's status output
# and the training scripts' progress banners. Without this, `python main.py
# --mode status` dies with:
#     UnicodeEncodeError: 'charmap' codec can't encode character '✅'
# i.e. the status command - the first thing anyone runs to check an offline
# deployment - crashed on the platform the config file is written for
# (RTX 3050 / Windows). errors="replace" keeps output readable rather than
# fatal even on a console that still refuses UTF-8.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("main")


def run_pipeline(source, headless: bool = False,
                 enable_streaming: bool | None = None,
                 stream_host: str | None = None, stream_port: int | None = None,
                 enable_cnn_ensemble: bool | None = None,
                 show_3d_panel: bool = False, viz_3d: str = "blazepose",
                 detector_weights: str | None = None, enable_voice: bool | None = None,
                 project=None, start_step=None, activity_checkpoint=None, pose_track=None,
                 gui: str = "web", share: bool = False, port: int = 8321, every_frame: bool = False, listen: bool = False):
    """Launch the real-time HAR inference pipeline."""
    import queue
    import threading
    from config.experiment_config import VOICE_ENABLED

    if not headless and gui == "web":
        run_web(source, project, share, port, listen,
                given=dict(voice=enable_voice, streaming=enable_streaming, stream_host=stream_host, stream_port=stream_port,
                           camera=None if isinstance(source, str) else source),
                options=dict(viz_3d=viz_3d, every_frame=every_frame, detector_weights=detector_weights),
                built_in=dict(lstm_path=activity_checkpoint, enable_cnn_ensemble=enable_cnn_ensemble),
                first_only=dict(start_step=start_step, pose_track=pose_track))
        return

    from pipeline.har_pipeline import HARPipeline
    if source is None:
        source = 0

    # Qt (if installed) must own the main thread's event loop — decide up
    # front whether a real dashboard is available, since that determines
    # which thread runs the capture loop vs. the GUI.
    use_qt = False
    if not headless:
        try:
            from gui.qt_dashboard import launch_qt_dashboard
            use_qt = True
        except ImportError as e:
            logger.warning("PyQt6 dashboard not available (%s) — "
                           "falling back to the cv2 debug preview window.", e)

    gui_queue = queue.Queue(maxsize=30) if use_qt else None
    if enable_voice is None and project is None:
        enable_voice = VOICE_ENABLED
    pipeline = HARPipeline(source=source, headless=headless, gui_queue=gui_queue,
                           enable_voice=enable_voice, project=project, start_step=start_step, lstm_path=activity_checkpoint, pose_track=pose_track,
                           enable_streaming=enable_streaming,
                           stream_host=stream_host, stream_port=stream_port,
                           enable_cnn_ensemble=enable_cnn_ensemble,
                           show_3d_panel=show_3d_panel, viz_3d=viz_3d, detector_weights=detector_weights)

    if listen:
        from pipeline.voice_input import Listener
        pipeline.voice.listener = Listener(pipeline.hear)
        pipeline.voice.listener.switch(True)               # it ends with this process

    if not use_qt:
        pipeline.run()
        return

    pipeline_thread = threading.Thread(target=pipeline.run, daemon=True)
    pipeline_thread.start()
    # Route the actual launch through gui.dashboard.launch_dashboard (its own
    # try/except around qt_dashboard is now redundant with the probe above,
    # but it's the one real GUI entry point other callers should use too —
    # calling launch_qt_dashboard directly here left gui/dashboard.py orphaned).
    from gui.dashboard import launch_dashboard
    launch_dashboard(gui_queue, on_close=pipeline.stop,
                     **(dict(enable_streaming=True, stream_host=pipeline.outputs[1][0], stream_port=pipeline.outputs[1][1])
                        if pipeline.outputs[1] else {}),
                     on_confirm=pipeline.manual_requests.put,
                     steps=pipeline.state_machine.steps, project_name=project.name if project else None)
    pipeline_thread.join()


def run_web(source, project, share, port, listen, given, options, built_in, first_only):
    """The pipeline on a web page (gui/monitor.py), one run after the other until somebody stops it with Ctrl-C.
    `given`: settings from the command line. `built_in`: options for the built-in experiment, whose place a project's
    own model takes. `first_only`: options that belong to the first video."""
    import webbrowser
    from config.experiment_config import EXPERIMENT_STEPS
    from gui.console import BUILT_IN, Console
    from gui.monitor import Monitor

    monitor = Monitor(port, share, Console(given), project)
    if listen:
        monitor.listener.switch(True)
    print(f"\nMonitor: {monitor.url}" + (f"\nOthers in this network: {monitor.network_url()}" if share else "")
          + "\nClosing the page does not stop the monitoring. Ctrl-C does.\n", flush=True)
    webbrowser.open(monitor.url)
    pipeline = None
    if source is None:
        source = monitor.console.settings()["camera"]
    try:
        while source is not None:
            steps = project.steps if project else EXPERIMENT_STEPS
            monitor.begin(project.name if project else BUILT_IN, steps, None if isinstance(source, int) else Path(source).name)
            try:
                from pipeline.har_pipeline import HARPipeline    # takes seconds: the page is up before it
                pipeline = HARPipeline(source=source, monitor=monitor, project=project, **options, **first_only,
                                       **({} if project else built_in))
                monitor.attach(pipeline)
                pipeline.run()
                monitor.show(phase="ended")
            except Exception as exc:
                logger.exception("Monitoring stopped.")
                monitor.show(phase="error", error=f"Monitoring stopped. {exc}")
            monitor.attach(None)
            if pipeline is not None:
                pipeline.close()
            pipeline, order = None, monitor.next_source()
            if order != "again" or project is not monitor.project:
                first_only = {}
            project = monitor.project
            if order != "again":
                source = monitor.console.settings()["camera"] if order == "camera" else order
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        if pipeline is not None:
            pipeline.close()                               # or the recording would be unreadable
        monitor.close()


def run_training():
    """Run the full training sequence: CNN → LSTM."""
    print("\n" + "="*60)
    print("ISRO HAR — Training Sequence")
    print("="*60)

    # Check if annotated data exists
    data_dir = Path("dataset/annotated")
    skel_dir = Path("dataset/skeleton_sequences")

    if not data_dir.exists() or not any(data_dir.iterdir()):
        print("[!] No annotated data found.")
        print("    Run data collection first:")
        print("    python data_generation/mediapipe_labeler.py")
        sys.exit(1)

    # Train CNN from scratch
    print("\n[1/2] Training Custom CNN from scratch (RTX 3050 6GB)...")
    from train.train_cnn import train_cnn
    cnn_acc = train_cnn(data_dir=str(data_dir))
    print(f"      CNN done. Val Acc: {cnn_acc:.3f}")

    # Generate skeleton sequences if not done
    if not (skel_dir / "X_sequences.npy").exists():
        print("\n[!] Skeleton sequences not found. Generating...")
        from data_generation.mediapipe_labeler import run_labeling, build_default_label_map
        run_labeling(str(data_dir), str(skel_dir), build_default_label_map())

    # Train LSTM from scratch
    print("\n[2/2] Training LSTM from scratch...")
    from train.train_lstm import train_model
    lstm_acc = train_model(data_dir=str(skel_dir))
    print(f"      LSTM done. Val Acc: {lstm_acc:.3f}")

    print("\n✅ Training complete.")
    print("   CNN model:  models/activity_cnn.pt / .onnx")
    print("   LSTM model: models/lstm_classifier.pt")


def run_data_generation(use_mock: bool = False):
    """Run Gemini synthetic data generation."""
    if use_mock:
        from data_generation.gemini_video_gen import create_mock_dataset
        create_mock_dataset()
    else:
        from data_generation.gemini_video_gen import run_generation
        run_generation()


def run_hsv_tuner(camera: int = 0):
    """Launch interactive HSV calibration tool."""
    from pipeline.hsv_detector import run_hsv_tuner
    run_hsv_tuner(camera)


def run_blender_digital_twin(render: bool = False):
    """Build the Blender digital twin and package its evaluation artifacts.

    Unlike the lightweight procedural simulator, this path is intended for
    presentation footage and synthetic-data generation.  The clean RGB video
    is the input to HAR; a separate review video carries only simulation
    ground-truth boxes.
    """
    import subprocess

    root = Path(__file__).resolve().parent
    blender = root.parent / "tools" / "blender-5.2.0" / "blender-5.2.0-windows-x64" / "blender.exe"
    scene = root / "dataset" / "blender_twin" / "bas_har_digital_twin.blend"
    builder = root / "simulation" / "blender_build_bas_scene.py"
    exporter = root / "simulation" / "blender_export_annotations.py"
    if not blender.exists():
        raise FileNotFoundError(f"Blender was not found at {blender}")
    if render or not scene.exists():
        subprocess.run([str(blender), "--background", "--python", str(builder)], check=True)
    subprocess.run([str(blender), "--background", str(scene), "--python", str(exporter)], check=True)
    from simulation.package_blender_demo import main as package
    result = package()
    result["renderer"] = "Blender digital twin (fixed payload camera)"
    result["label_policy"] = "Preview boxes are simulation ground truth; run pipeline on clean_video for live inference."
    return result


def print_status() -> bool:
    """Check what a run needs on this machine. True when nothing required is missing."""
    import shutil
    from config.experiment_config import LSTM_PATH
    from gui.monitor import MESH
    from pipeline import body3d, voice_alert, voice_input, yolo_detector, yolo_pose
    from pipeline.pose_backend import describe as describe_pose_backend

    print("\nModels")
    ready = True
    for name, path in (("Step model", LSTM_PATH), ("Box finder", yolo_detector.DEFAULT_WEIGHTS),
                       ("Skeleton for the 3D body", yolo_pose.WEIGHTS),
                       ("Depth for the 3D body", body3d.WEIGHTS), ("3D body", MESH), ("Voice", voice_alert.MODEL)):
        problem = model_problem(Path(path))
        ready &= not problem
        print(f"  {'❌' if problem else '✅'}  {name:<26}{Path(path).name}{f'  {problem}' if problem else ''}")

    absent = voice_input.missing()
    print(f"  {'➖' if absent else '✅'}  {'Speech recognition':<26}"
          + (f"Only needed to talk to the program. {absent}" if absent else voice_input.MODEL.name))

    pose = describe_pose_backend()
    ready &= pose["usable"]
    fix = "" if pose["usable"] else "  no model file, run: python tools/fetch_pose_model.py"
    print(f"  {'✅' if pose['usable'] else '❌'}  {'Body landmarks':<26}MediaPipe {pose['mediapipe_version']}{fix}")

    print("\nThis machine")
    import torch
    device = (torch.cuda.get_device_name(0) if torch.cuda.is_available()
              else "Apple GPU" if torch.backends.mps.is_available() else "processor only, slower")
    print(f"  ✅  {'3D body computed on':<26}{device}")
    ffmpeg = shutil.which("ffmpeg")
    print(f"  {'✅' if ffmpeg else '➖'}  {'ffmpeg':<26}{ffmpeg or 'not installed, only the video stream needs it'}")

    print("\nReady." if ready else "\nNot ready: see the lines marked ❌.")
    return ready


def model_problem(path: Path) -> str:
    """Why this model file cannot be used, or an empty string."""
    if not path.is_file():
        return "missing"
    with path.open("rb") as f:      # a download without Git LFS leaves a short text file here
        return "not downloaded, run: git lfs pull" if f.read(24) == b"version https://git-lfs." else ""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="ISRO SIH 2026 — AI HAR System for BAS Experiments",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Modes:
  pipeline   → Run real-time HAR pipeline (default)
  train      → Train CNN + LSTM from scratch
  datagen    → Generate synthetic data via Gemini Veo 2
  tuner      → Interactive HSV color calibration
  status     → Show system status and model availability
  e2e        → End-to-end loop: data → train → space sim until gates pass
  sim        → Space simulation latency/accuracy test only
  sim3d      → Package Blender astronaut/payload-rack digital twin
        """
    )
    parser.add_argument("--mode", choices=["pipeline", "train", "datagen", "tuner", "status", "e2e", "sim", "sim3d"],
                        default="pipeline")
    parser.add_argument("--camera",   type=int,  help="Number of the camera (default: the one set on the page, else 0)")
    parser.add_argument("--activity-checkpoint", help="Preview a BAS activity classifier checkpoint for this run")
    parser.add_argument("--pose-track", type=Path, help="Calibrated multiview NPZ for the reference video")
    parser.add_argument("--start-step", type=int, help="First expected step ID for a partial video recording")
    shown = parser.add_mutually_exclusive_group()
    shown.add_argument("--video",    type=str,  default=None, help="Watch a video file instead of the camera")
    samples = Path(__file__).resolve().parent / "samples"
    shown.add_argument("--demo", dest="video", action="store_const", const=str(samples / "complete_run_spacesuit.mp4"),
                       help="Watch the sample in which all eight steps are done")
    shown.add_argument("--deviation", dest="video", action="store_const",
                       const=str(samples / "step_3_left_out_then_corrected.mp4"),
                       help="Watch the sample in which a step is left out, then corrected")
    parser.add_argument("--pick-video", action="store_true",
                        help="Choose the video in a file dialog")
    parser.add_argument("--setup-project", action="store_true", help="Create an offline checklist in the project editor")
    parser.add_argument("--project", type=Path, help="JSON procedure, activity checkpoint and voice settings")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--gui", choices=["web", "qt"], default="web",
                        help="web: a page in your browser (default). qt: the older PyQt6 window")
    parser.add_argument("--share", action="store_true",
                        help="Let everyone in this network watch the page. They cannot control it, and nothing is encrypted")
    parser.add_argument("--port", type=int, default=8321, help="Of the page; the next free one is taken")
    parser.add_argument("--every-frame", action="store_true",
                        help="Analyse every frame of a video, which then plays slower than it was filmed. "
                             "Otherwise it plays at its own speed and the analysis takes the newest frame, as with a camera")
    parser.add_argument("--voice", action=argparse.BooleanOptionalAction,
                        help="Enable or mute spoken procedure guidance, including headless runs")
    parser.add_argument("--listen", action="store_true",
                        help="Turn on the microphone: the crew can ask for help and confirm its steps by voice. The page has a button for it")
    parser.add_argument("--stream",   action="store_true",
                        help="Also push video to --stream-host:--stream-port via ffmpeg")
    parser.add_argument("--stream-host", type=str, default=None,
                        help="Overrides config.STREAM_HOST")
    parser.add_argument("--stream-port", type=int, default=None,
                        help="Overrides config.STREAM_PORT")
    parser.add_argument("--cnn-ensemble", action="store_true",
                        help="Fuse the CNN's frame-level prediction with the LSTM's "
                            "(overrides config.CNN_ENSEMBLE_ENABLED=True). Off by "
                            "default — retrain the CNN with the current (leakage-fixed) "
                            "train/train_cnn.py before relying on this in production.")
    parser.add_argument("--show-3d-panel", action="store_true",
                        help="Only with --viz-3d blazepose: draw a corner panel showing the camera frame's body converted "
                            "to a live, slowly-rotating 3D pose (train/hmr3d_model.py). "
                            "Display-only - never touches the LSTM's actual features, and "
                            "costs one extra model call per HMR re-run regardless of "
                            "config.HMR_BACKEND. Off by default.")
    parser.add_argument("--detector-weights", help="YOLO payload checkpoint for this run")
    parser.add_argument("--viz-3d", choices=["body", "blazepose", "hmr", "lift", "refined"], default="body",
                        help="Source of the monitor's 3D view: a posed 3D body on every person (body, default), BlazePose world "
                            "landmarks, BAS skeleton depth (lift), skeleton and RGB depth (hmr), or calibrated BAS pose (refined). "
                            "Display-only either way.")
    parser.add_argument("--mock",     action="store_true",
                        help="Use mock data (no Gemini API needed)")
    parser.add_argument("--render", action="store_true",
                        help="For sim3d, rebuild and render all Blender frames before packaging")
    args = parser.parse_args()
    if args.pick_video:
        if args.video or args.headless or args.setup_project or args.mode != "pipeline":
            parser.error("--pick-video opens a file dialog for the live monitor; drop --video, --headless and --setup-project")
        from gui.pick_video import pick_video
        chosen = pick_video()
        if chosen is None:
            sys.exit(0)
        args.video = str(chosen)
    if args.setup_project:
        if args.project or args.headless or args.mode != "pipeline":
            parser.error("--setup-project opens the interactive project editor")
        from PyQt6.QtWidgets import QApplication
        from gui.project_setup import setup
        setup_app = QApplication.instance() or QApplication(sys.argv)
        args.project = setup()
        if not args.project:
            sys.exit(0)
    if args.project and args.mode != "pipeline":
        parser.error("--project selects a live project. Train it with train/train_lstm.py --project.")

    if args.mode == "status":
        sys.exit(0 if print_status() else 1)

    elif args.mode == "pipeline":
        if args.listen:
            from pipeline.voice_input import missing
            if absent := missing():
                parser.error(absent)
        project = None
        if args.project:
            from config.project import load_project
            try:
                project = load_project(args.project)
            except ValueError as exc:
                parser.error(str(exc))
            if any(step.get("manual") for step in project.steps) and args.gui == "qt" and not args.headless:
                try:
                    from gui.qt_dashboard import Dashboard
                except ImportError:
                    parser.error("Crew confirmation requires PyQt6. Install the project GUI dependencies.")
            if args.headless and not args.listen and any(step.get("manual") for step in project.steps):
                parser.error("Crew-confirmed steps need the page, so remove --headless, or a microphone: add --listen.")
            if not project.checkpoint.is_file():
                parser.error(f"Project checkpoint is missing at {project.checkpoint}. Train it first.")
            if args.cnn_ensemble:
                parser.error("The bundled BAS CNN cannot be used with a project classifier")
        if args.activity_checkpoint and project:
            parser.error("Set the activity checkpoint in the selected project's JSON")
        if args.pose_track and not args.video:
            parser.error("--pose-track requires the matching --video")
        if args.start_step is not None and not args.video:
            parser.error("--start-step requires --video")
        source = args.video if args.video else args.camera
        # None (not just-False) when the flag is absent, so an operator who
        # flips ENABLE_STREAMING/CNN_ENSEMBLE_ENABLED to True in config isn't
        # silently overridden back to False by argparse's default — only an
        # explicit --stream/--cnn-ensemble forces it on, matching
        # HARPipeline's own `None means use the config default` contract.
        run_pipeline(source, headless=args.headless,
                    enable_streaming=True if args.stream else None,
                    stream_host=args.stream_host, stream_port=args.stream_port,
                    enable_cnn_ensemble=True if args.cnn_ensemble else None,
                    show_3d_panel=args.show_3d_panel, viz_3d=args.viz_3d,
                    detector_weights=args.detector_weights, enable_voice=args.voice, project=project, start_step=args.start_step,
                    activity_checkpoint=args.activity_checkpoint, pose_track=args.pose_track,
                    gui=args.gui, share=args.share, port=args.port, every_frame=args.every_frame, listen=args.listen)

    elif args.mode == "train":
        run_training()

    elif args.mode == "datagen":
        run_data_generation(use_mock=args.mock)

    elif args.mode == "tuner":
        run_hsv_tuner(args.camera or 0)

    elif args.mode == "e2e":
        from end_to_end_loop import run_loop
        result = run_loop()
        sys.exit(0 if result.get("passed") else 1)

    elif args.mode == "sim":
        from simulation.space_sim import run_full_space_sim
        import json
        report = run_full_space_sim(test_sequences_dir="dataset/skeleton_sequences_test")
        print(json.dumps({k: v for k, v in report.items() if k != "sm_statuses"},
                         indent=2, default=str))

    elif args.mode == "sim3d":
        import json
        print(json.dumps(run_blender_digital_twin(render=args.render), indent=2))
