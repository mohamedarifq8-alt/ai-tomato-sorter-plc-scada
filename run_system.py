"""
AgroVision Line 04 - One-Click System Launcher
=============================================
Starts:
1. Virtual PLC (Soft-PLC) on Modbus TCP (default 127.0.0.1:5020)
2. Vision Server & WebSocket Gateway on http://localhost:8000
3. Optionally opens the Digital Twin SCADA HMI in your web browser

Options:
    --no-browser            Run headless (also controlled by AGROVISION_NO_BROWSER=1)
"""

import argparse
import os
import signal
import subprocess
import sys
import time
import webbrowser

try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass


def find_python_executable(base_dir: str) -> str:
    """Detect local .venv Python cross-platform, falling back to sys.executable."""
    candidates = [
        os.path.join(base_dir, ".venv", "Scripts", "python.exe"),
        os.path.join(base_dir, ".venv", "bin", "python"),
    ]
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    return sys.executable


def terminate_process(proc: subprocess.Popen, name: str, timeout: float = 5.0) -> None:
    """Gracefully terminate a child process, escalating to kill if needed."""
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        print(f"[SHUTDOWN] {name} did not exit in {timeout:.0f}s; killing forcefully...")
        proc.kill()
        try:
            proc.wait(timeout=2.0)
        except Exception:
            pass
    except Exception as exc:
        print(f"[SHUTDOWN] Error stopping {name}: {exc}")


def main() -> int:
    parser = argparse.ArgumentParser(description="AgroVision Line 04 System Launcher")
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the web browser on startup.",
    )
    args = parser.parse_args()

    env_no_browser = os.getenv("AGROVISION_NO_BROWSER", "").strip().lower() in ("1", "true", "yes")
    no_browser = args.no_browser or env_no_browser

    print("=" * 65)
    print("🌱 AGROVISION LINE 04 - INTEGRATED SYSTEM LAUNCHER")
    print("=" * 65)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    python_exe = find_python_executable(base_dir)
    plc_host = os.getenv("PLC_BIND_HOST", "127.0.0.1")
    plc_port = os.getenv("PLC_PORT", "5020")

    print(f"\n[1/3] Starting Virtual Soft-PLC (Modbus TCP {plc_host}:{plc_port})...")
    plc_process = subprocess.Popen([python_exe, "virtual_plc.py"], cwd=base_dir)
    time.sleep(1.5)  # Wait for PLC to bind port

    print("\n[2/3] Starting Vision Server & WebSocket Gateway (Port 8000)...")
    vision_process = subprocess.Popen([python_exe, "vision_server.py"], cwd=base_dir)
    time.sleep(2.0)  # Wait for FastAPI to bind

    shutdown_requested = False

    def _handle_signal(signum, _frame):
        nonlocal shutdown_requested
        if not shutdown_requested:
            print(f"\n[SHUTDOWN] Received signal {signum}. Stopping all processes...")
        shutdown_requested = True

    signal.signal(signal.SIGINT, _handle_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_signal)

    if no_browser:
        print("\n[3/3] Headless mode active (--no-browser); skipping browser launch.")
    else:
        print("\n[3/3] Opening AgroVision SCADA HMI in your web browser...")
        try:
            webbrowser.open("http://localhost:8000/")
        except Exception as exc:
            print(f"[WARN] Could not open browser automatically: {exc}")

    print("\n" + "=" * 65)
    print("🚀 SYSTEM IS FULLY OPERATIONAL!")
    print("   - Web HMI:        http://localhost:8000/")
    print("   - WebSocket API:  ws://localhost:8000/ws")
    print(f"   - Modbus TCP PLC: {plc_host}:{plc_port}")
    print("Press Ctrl+C to terminate all processes.")
    print("=" * 65 + "\n")

    exit_code = 0
    try:
        while not shutdown_requested:
            plc_rc = plc_process.poll()
            vision_rc = vision_process.poll()
            if plc_rc is not None:
                print(f"\n[ERROR] Virtual PLC exited unexpectedly with code {plc_rc}.")
                exit_code = plc_rc if plc_rc != 0 else 1
                break
            if vision_rc is not None:
                print(f"\n[ERROR] Vision Server exited unexpectedly with code {vision_rc}.")
                exit_code = vision_rc if vision_rc != 0 else 1
                break
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n[SHUTDOWN] KeyboardInterrupt received. Stopping all processes...")
    finally:
        terminate_process(vision_process, "Vision Server")
        terminate_process(plc_process, "Virtual PLC")
        print("[SHUTDOWN] System stopped cleanly.")

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
