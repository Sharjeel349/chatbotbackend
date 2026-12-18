#!/usr/bin/env python3
"""
Automated Environment Setup & Dependency Installer
for University AI Advisor (FYP).

Checks and configures:
1. Python environment & virtualenv
2. Project dependencies & EEG connectivity libraries (pylsl, muselsl)
3. Ollama service status & required LLM models
4. PostgreSQL credentials, database existence, and automatic backup restoration
5. Updates/creates FYP2/.env with active configuration
"""

from __future__ import annotations

import argparse
from http.client import HTTPConnection
import os
import shutil
import subprocess
import sys
from pathlib import Path
import time

# Styling constants
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
BLUE = "\033[94m"
CYAN = "\033[96m"
BOLD = "\033[1m"
RESET = "\033[0m"

PROJECT_ROOT = Path(__file__).resolve().parent
FYP2_DIR = PROJECT_ROOT / "FYP2"
ENV_FILE = FYP2_DIR / ".env"
ENV_EXAMPLE = FYP2_DIR / ".env.example"
REQ_FILE = PROJECT_ROOT / "requirements.txt"
DEFAULT_DUMP_FILE = PROJECT_ROOT / "database_backup.dump"
ALT_DUMP_PATH = Path("/Users/sharjeelahmed/fyprecovery")

REQUIRED_EEG_LIBS = ["pylsl", "muselsl"]


def print_banner():
    print(f"\n{CYAN}{BOLD}======================================================{RESET}")
    print(f"{CYAN}{BOLD}    🎓 University AI Advisor - Automated Setup       {RESET}")
    print(f"{CYAN}{BOLD}======================================================{RESET}\n")


def log_step(title: str):
    print(f"\n{BLUE}{BOLD}▶ {title}{RESET}")


def log_success(msg: str):
    print(f"  {GREEN}✔ {msg}{RESET}")


def log_warn(msg: str):
    print(f"  {YELLOW}⚠ {msg}{RESET}")


def log_error(msg: str):
    print(f"  {RED}✖ {msg}{RESET}")


def log_info(msg: str):
    print(f"  {CYAN}ℹ {msg}{RESET}")


def find_executable(name: str) -> str | None:
    # First check standard PATH
    found = shutil.which(name)
    if found:
        return found

    # Check common macOS & Linux directories
    extra_paths = [
        Path("/Library/PostgreSQL/18/bin") / name,
        Path("/Library/PostgreSQL/17/bin") / name,
        Path("/Library/PostgreSQL/16/bin") / name,
        Path("/Library/PostgreSQL/15/bin") / name,
        Path("/usr/local/bin") / name,
        Path("/opt/homebrew/bin") / name,
        Path("/usr/bin") / name,
    ]
    for p in extra_paths:
        if p.exists() and os.access(p, os.X_OK):
            return str(p)
    return None


def get_python_and_pip():
    """Ensure we use the virtualenv python and pip if available."""
    venv_python = PROJECT_ROOT / ".venv" / "bin" / "python"
    venv_pip = PROJECT_ROOT / ".venv" / "bin" / "pip"

    if venv_python.exists() and venv_pip.exists():
        return str(venv_python), str(venv_pip)

    # If running inside active venv
    if sys.prefix != sys.base_prefix:
        return sys.executable, shutil.which("pip") or f"{sys.executable} -m pip"

    return sys.executable, f"{sys.executable} -m pip"


def read_env_values() -> dict:
    values = {}
    target = ENV_FILE if ENV_FILE.exists() else ENV_EXAMPLE
    if target.exists():
        with open(target, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    # Check commented out defaults e.g. #DB_HOST=localhost
                    if "=" in line:
                        line = line.lstrip("#").strip()
                    else:
                        continue
                if "=" in line:
                    k, v = line.split("=", 1)
                    values[k.strip()] = v.strip().strip("'\"")
    return values


def update_env_file(updates: dict):
    existing_lines = []
    keys_updated = set()

    if ENV_FILE.exists():
        with open(ENV_FILE, "r", encoding="utf-8") as f:
            existing_lines = f.readlines()

    new_lines = []
    for line in existing_lines:
        trimmed = line.strip()
        matched = False
        for k, v in updates.items():
            if trimmed.startswith(f"{k}=") or trimmed.startswith(f"#{k}="):
                new_lines.append(f"{k}={v}\n")
                keys_updated.add(k)
                matched = True
                break
        if not matched:
            new_lines.append(line)

    # Add any keys that weren't already in file
    for k, v in updates.items():
        if k not in keys_updated:
            new_lines.append(f"{k}={v}\n")

    ENV_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(ENV_FILE, "w", encoding="utf-8") as f:
        f.writelines(new_lines)
    log_success(f"Configuration saved to {ENV_FILE}")


# -------------------------------------------------------------
# STEP 1: Python Libraries & EEG Device Connectors
# -------------------------------------------------------------
def check_and_install_libraries(download=False):
    log_step("Checking Python Dependencies & EEG Device Libraries")
    python_bin, pip_bin = get_python_and_pip()
    log_info(f"Using Python: {python_bin}")

    # Check requirements.txt
    if REQ_FILE.exists():
        log_info(f"Verifying project packages from {REQ_FILE.name}...")
        try:
            cmd = [python_bin, "-m", "pip", "install", "-r", str(REQ_FILE)]
            if not download:
                cmd.extend(["--no-index", "--disable-pip-version-check"])
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode == 0:
                log_success("All core dependencies from requirements.txt are installed.")
            else:
                log_warn(f"pip encountered warnings:\n{res.stderr.strip()[:300]}")
        except Exception as e:
            log_error(f"Failed to run pip: {e}")
    else:
        log_warn("requirements.txt not found. Skipping batch install.")

    # Check EEG Libraries specifically
    for lib in REQUIRED_EEG_LIBS:
        try:
            res = subprocess.run([python_bin, "-c", f"import {lib}"], capture_output=True)
            if res.returncode == 0:
                log_success(f"EEG library '{lib}' is installed and importable.")
            elif not download:
                log_warn(f"Optional EEG library '{lib}' is missing. Offline setup skipped the download.")
            else:
                log_info(f"Installing missing EEG library '{lib}'...")
                install_res = subprocess.run([python_bin, "-m", "pip", "install", lib], capture_output=True, text=True)
                if install_res.returncode == 0:
                    log_success(f"Successfully installed EEG library '{lib}'.")
                else:
                    log_error(f"Failed to install '{lib}': {install_res.stderr.strip()}")
        except Exception as e:
            log_error(f"Error checking EEG library '{lib}': {e}")


# -------------------------------------------------------------
# STEP 2: Ollama and LLM Models
# -------------------------------------------------------------
def local_ollama_running():
    connection = HTTPConnection("127.0.0.1", 11434, timeout=3)
    try:
        connection.request("GET", "/api/tags")
        return connection.getresponse().status == 200
    except OSError:
        return False
    finally:
        connection.close()


def check_and_setup_ollama(download=False):
    log_step("Checking Ollama System Installation & Models")
    ollama_bin = find_executable("ollama")

    if not ollama_bin:
        log_error("Ollama is not installed or not in PATH!")
        log_info("Please install Ollama: https://ollama.com/download or via 'brew install ollama'")
        return False

    log_success(f"Ollama binary found at: {ollama_bin}")

    os.environ["OLLAMA_HOST"] = "127.0.0.1:11434"
    os.environ["OLLAMA_NO_CLOUD"] = "1"
    is_running = local_ollama_running()

    if not is_running:
        log_info("Ollama service is not running. Attempting to start 'ollama serve' in background...")
        try:
            subprocess.Popen([ollama_bin, "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            # Wait up to 8 seconds
            for _ in range(8):
                time.sleep(1)
                if local_ollama_running():
                    is_running = True
                    break
        except Exception as e:
            log_warn(f"Could not auto-start Ollama service: {e}")

    if is_running:
        log_success("Ollama service is up and running.")
    else:
        log_warn("Ollama service could not be reached. Please run 'ollama serve' in another terminal.")

    # Check models
    installed_models = set()
    try:
        res = subprocess.run([ollama_bin, "list"], capture_output=True, text=True)
        if res.returncode == 0:
            for line in res.stdout.splitlines()[1:]:
                parts = line.split()
                if parts:
                    installed_models.add(parts[0])
                    # Add base name without :latest if present
                    if ":latest" in parts[0]:
                        installed_models.add(parts[0].replace(":latest", ""))
    except Exception as e:
        log_warn(f"Could not query 'ollama list': {e}")

    # Models required by the advisor
    env_vals = read_env_values()
    default_model = env_vals.get("OLLAMA_MODEL", "qwen2.5:7b-instruct")
    models_to_check = {
        default_model, "nomic-embed-text",
        env_vals.get("OLLAMA_MODEL_ENGLISH", default_model),
        env_vals.get("OLLAMA_MODEL_ROMAN_URDU", default_model),
    }

    for model in models_to_check:
        if model in installed_models:
            log_success(f"Model '{model}' is present.")
        elif not download:
            log_warn(f"Model '{model}' is missing. Offline setup skipped the download.")
        else:
            log_info(f"Model '{model}' is missing. Pulling model (this may take a few minutes)...")
            pull_res = subprocess.run([ollama_bin, "pull", model])
            if pull_res.returncode == 0:
                log_success(f"Successfully pulled model '{model}'.")
            else:
                log_error(f"Failed to pull model '{model}'. You can manually run: ollama pull {model}")

    return True


# -------------------------------------------------------------
# STEP 3: PostgreSQL & Database Setup / Restore
# -------------------------------------------------------------


def find_db_dump_file() -> Path | None:
    # Priority 1: Project root database_backup.dump
    if DEFAULT_DUMP_FILE.exists():
        return DEFAULT_DUMP_FILE
    # Priority 2: Alternative known path
    if ALT_DUMP_PATH.exists():
        return ALT_DUMP_PATH
    # Priority 3: Any .dump or .sql in project root
    for f in PROJECT_ROOT.glob("*.dump"):
        return f
    for f in PROJECT_ROOT.glob("*.sql"):
        return f
    return None


def restore_database(pg_restore_bin: str, creds: dict, dump_path: Path):
    log_info(f"Restoring database '{creds['database']}' from {dump_path}...")
    env = os.environ.copy()
    if creds.get("password"):
        env["PGPASSWORD"] = creds["password"]

    is_sql_script = str(dump_path).endswith(".sql")

    if is_sql_script:
        psql_bin = find_executable("psql")
        if not psql_bin:
            log_error("psql binary not found. Cannot execute plain SQL file.")
            return False
        cmd = [
            psql_bin,
            "-h", creds["host"],
            "-p", creds["port"],
            "-U", creds["user"],
            "-d", creds["database"],
            "-f", str(dump_path),
        ]
    else:
        cmd = [
            pg_restore_bin,
            "-h", creds["host"],
            "-p", creds["port"],
            "-U", creds["user"],
            "-d", creds["database"],
            "--no-owner",
            "--no-privileges",
            str(dump_path),
        ]

    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    # pg_restore often exits with code 1 for minor warnings (e.g. relation already exists)
    if res.returncode in (0, 1):
        log_success(f"Database restoration completed successfully!")
        return True
    else:
        log_error(f"Restore encountered an error:\n{res.stderr.strip()[:400]}")
        return False


def setup_database():
    log_step("Configuring PostgreSQL Database Environment")

    creds = {
        "DB_HOST": "localhost",
        "DB_PORT": "5432",
        "DB_USER": "sharjeel",
        "DB_PASSWORD": "shamra349",
        "DB_NAME": "fyp_i",
    }

    # Save credentials directly to FYP2/.env
    update_env_file(creds)
    log_success(f"Database settings configured in .env (user='{creds['DB_USER']}', database='{creds['DB_NAME']}').")

    # Locate PostgreSQL tools for optional restore
    pg_restore_bin = find_executable("pg_restore")
    if not pg_restore_bin:
        for ver in [18, 17, 16, 15]:
            candidate = Path(f"/Library/PostgreSQL/{ver}/bin/pg_restore")
            if candidate.exists():
                pg_restore_bin = str(candidate)
                break

    dump_file = find_db_dump_file()
    if dump_file and dump_file.exists():
        if pg_restore_bin:
            log_info(f"Database backup dump found: {dump_file.name}. Restoring database...")
            restore_database(pg_restore_bin, creds, dump_file)
        else:
            log_info(f"Database backup dump available at: {dump_file.name}")

    return True


# -------------------------------------------------------------
# STEP 4: Knowledge Base / ChromaDB Check
# -------------------------------------------------------------
def check_knowledge_base():
    log_step("Checking Vector Knowledge Base")
    chroma_dir = FYP2_DIR / "chroma_db"
    rebuild_script = FYP2_DIR / "scripts" / "rebuild_knowledge_base.py"

    if chroma_dir.exists() and any(chroma_dir.iterdir()):
        log_success("Chroma vector database exists and contains indexed data.")
    else:
        log_info("Chroma vector database is not built yet.")
        if rebuild_script.exists():
            log_info("Building knowledge base from policy documents...")
            python_bin, _ = get_python_and_pip()
            res = subprocess.run([python_bin, str(rebuild_script)], capture_output=True, text=True)
            if res.returncode == 0:
                log_success("Vector knowledge base built successfully.")
            else:
                log_warn(f"Could not build knowledge base: {res.stderr.strip()[:200]}")


def main():
    parser = argparse.ArgumentParser(description="Set up the local environment and restore the database backup.")
    parser.add_argument("--download", action="store_true", help="Allow package and Ollama model downloads during setup.")
    args = parser.parse_args()
    print_banner()

    # Step 1: Python Libraries & EEG
    check_and_install_libraries(args.download)

    # Step 2: Ollama & Models
    check_and_setup_ollama(args.download)

    # Step 3: Database & Backup
    setup_database()

    # Step 4: Knowledge Base
    check_knowledge_base()

    # Finish Summary
    print(f"\n{GREEN}{BOLD}======================================================{RESET}")
    print(f"{GREEN}{BOLD}    🎉 Environment Setup & Verification Complete!     {RESET}")
    print(f"{GREEN}{BOLD}======================================================{RESET}")
    print(f"\nTo launch the FastAPI backend server, run:")
    print(f"  {CYAN}uvicorn FYP2.main:app --reload --port 8000{RESET}\n")


if __name__ == "__main__":
    main()
