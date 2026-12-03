import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parent.parent
VENV = REPOSITORY / ".venv-meetings"
AAVAAZ = VENV / "bin" / "aavaaz"
OLLAMA_URL = "http://127.0.0.1:11434"
NOTES_MODEL = "qwen3:4b-instruct-2507-q4_K_M"
OLLAMA_LOG = Path(tempfile.gettempdir()) / "aavaaz-ollama.log"


def responds(url):
    try:
        with urllib.request.urlopen(url, timeout=2):
            return True
    except OSError:
        return False


def wait_until_up(url, process, name):
    for _ in range(120):
        if responds(url):
            return
        if process.poll() is not None:
            raise SystemExit(f"{name} exited, see its output above")
        time.sleep(1)
    raise SystemExit(f"{name} did not start within two minutes")


def install():
    if not VENV.exists():
        subprocess.run(["uv", "venv", "--python", "3.13", str(VENV)], check=True)
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--quiet",
            "--python",
            str(VENV / "bin" / "python"),
            "-e",
            ".[whisper,sdk]",
        ],
        cwd=REPOSITORY,
        check=True,
    )


def discrete_vulkan_device():
    if not shutil.which("vulkaninfo"):
        return None
    summary = subprocess.run(["vulkaninfo", "--summary"], capture_output=True, text=True).stdout
    for index, block in re.findall(r"^GPU(\d+):\n(.*?)(?=^GPU\d+:|\Z)", summary, re.M | re.S):
        if "DISCRETE_GPU" in block:
            return index
    return None


def start_ollama():
    if responds(f"{OLLAMA_URL}/api/version"):
        print("Using the Ollama that is already running")
        return None
    environment = dict(os.environ)
    device = discrete_vulkan_device()
    # ggml numbers vulkan devices in vulkaninfo's order, an integrated gpu otherwise gets the model
    if device is not None:
        environment["GGML_VK_VISIBLE_DEVICES"] = device
    print(f"Starting Ollama, log in {OLLAMA_LOG}")
    ollama = subprocess.Popen(
        ["ollama", "serve"], env=environment, stdout=OLLAMA_LOG.open("w"), stderr=subprocess.STDOUT
    )
    wait_until_up(f"{OLLAMA_URL}/api/version", ollama, "Ollama")
    return ollama


def check_notes_model_on_gpu():
    request = urllib.request.Request(
        f"{OLLAMA_URL}/api/generate",
        data=json.dumps({"model": NOTES_MODEL, "prompt": "ok", "stream": False}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=300):
        pass
    loaded = subprocess.run(["ollama", "ps"], capture_output=True, text=True, check=True).stdout
    if "100% GPU" not in loaded:
        print(loaded)
        print("WARNING: the notes model is not fully on the GPU, so notes time out.")
        print("Stop the Ollama above and see 'Set up the notes model' in docs/MEETINGS.md.")


def main():
    parser = argparse.ArgumentParser(description="Install and run Aavaaz live meeting notes")
    parser.add_argument(
        "--organizer", default="local-organizer", help="Name that owns your meetings"
    )
    parser.add_argument("--language", help="Meeting language code such as en")
    parser.add_argument(
        "--host", help="Address to serve other users on, your tailnet IP from tailscale ip -4"
    )
    args = parser.parse_args()

    if not shutil.which("uv"):
        raise SystemExit(
            "Install uv first: https://docs.astral.sh/uv/getting-started/installation/"
        )
    ollama_path = shutil.which("ollama")
    if not ollama_path:
        raise SystemExit("Install Ollama first: https://docs.ollama.com/linux")
    ollama_from_rpm = shutil.which("rpm") and (
        subprocess.run(["rpm", "-qf", ollama_path], capture_output=True).returncode == 0
    )
    if (
        ollama_from_rpm
        and discrete_vulkan_device() is not None
        and subprocess.run(["rpm", "-q", "ollama-vulkan"], capture_output=True).returncode != 0
    ):
        raise SystemExit(
            "This Ollama package runs only on the CPU. Run: sudo dnf install ollama-vulkan"
        )

    install()
    ollama = start_ollama()
    subprocess.run(["ollama", "pull", NOTES_MODEL], check=True)
    check_notes_model_on_gpu()

    environment = dict(os.environ)
    environment.update(
        AAVAAZ_MEETINGS_LLM_URL=f"{OLLAMA_URL}/v1",
        AAVAAZ_MEETINGS_LLM_MODEL=NOTES_MODEL,
        AAVAAZ_MEETINGS_LLM_INPUT_CHARS="12000",
        AAVAAZ_MEETINGS_REFRESH_SECONDS="10",
        AAVAAZ_MEETINGS_PUBLIC_URL=f"http://{args.host or 'localhost'}:8002",
    )
    language = ["--language", args.language] if args.language else []
    host = ["--host", args.host] if args.host else []
    meetings = subprocess.Popen(
        [str(AAVAAZ), "meetings", *language, *host], cwd=REPOSITORY, env=environment
    )
    try:
        wait_until_up(
            f"{environment['AAVAAZ_MEETINGS_PUBLIC_URL']}/api/config", meetings, "aavaaz meetings"
        )
        link = subprocess.run(
            [str(AAVAAZ), "meetings-sign-in-link", args.organizer],
            cwd=REPOSITORY,
            env=environment,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        print(f"\nAavaaz is running. Sign in with this one-time link:\n\n  {link}\n")
        print("Load the extension from aavaaz/meetings/extension, see docs/MEETINGS.md.")
        print("Press Ctrl+C to stop.\n")
        meetings.wait()
    except KeyboardInterrupt:
        pass
    finally:
        for process in (meetings, ollama):
            if process and process.poll() is None:
                process.terminate()
                process.wait()


if __name__ == "__main__":
    sys.exit(main())
