#!/usr/bin/env python3
"""Audit repository module imports, app syntax and optional runtime dependencies."""
from __future__ import annotations

import importlib
import importlib.util
import json
import py_compile
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def audit() -> dict:
    modules = {
        "M3_video_io": ("src.video_io.reader", "load_frames"),
        "M3_face_detection": ("src.face_detection.detector", "detect_and_crop"),
        "M4_anti_spoof": ("src.anti_spoof.predictor", "predict_spoof"),
        "M5_deepfake": ("src.deepfake.predictor", "predict_deepfake"),
        "M1_decision": ("src.decision.aggregator", "aggregate_decision"),
        "M1_pipeline": ("src.pipeline", "run_pipeline"),
    }
    module_status = {}
    for label, (module_name, attr) in modules.items():
        try:
            mod = importlib.import_module(module_name)
            ready = callable(getattr(mod, attr, None))
            module_status[label] = {
                "ready": ready,
                "detail": f"{module_name}.{attr} " + ("available" if ready else "missing"),
            }
        except Exception as exc:
            module_status[label] = {"ready": False, "detail": f"{type(exc).__name__}: {exc}"}

    app_path = ROOT / "app" / "app.py"
    try:
        py_compile.compile(str(app_path), doraise=True)
        module_status["M6_streamlit_app_syntax"] = {"ready": True, "detail": "app/app.py syntax OK"}
    except py_compile.PyCompileError as exc:
        module_status["M6_streamlit_app_syntax"] = {"ready": False, "detail": str(exc.msg)}

    dependencies = {}
    for package in ("streamlit", "transformers", "torch", "facenet_pytorch", "cv2", "yaml"):
        try:
            found = importlib.util.find_spec(package) is not None
        except (ImportError, ValueError):
            found = False
        dependencies[package] = {"available_in_audit_environment": found}

    return {
        "scope": "static_import_and_syntax_audit_only",
        "note": "This audit does not download model weights, access datasets, or run inference.",
        "module_audit": module_status,
        "dependencies": dependencies,
        "all_core_modules_ready": all(v["ready"] for k, v in module_status.items() if k != "M6_streamlit_app_syntax"),
        "app_syntax_ready": module_status["M6_streamlit_app_syntax"]["ready"],
    }


def main() -> None:
    result = audit()
    out = ROOT / "results" / "repo_readiness_audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    for key, value in result["module_audit"].items():
        print(f"[{'READY' if value['ready'] else 'BLOCKED'}] {key}: {value['detail']}")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
