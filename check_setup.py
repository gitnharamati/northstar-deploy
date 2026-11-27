"""Setup checker for the NorthStar dashboard. Standard library only, so it runs before anything is installed.

    python check_setup.py            # check Python, the virtual environment, packages and LLM settings
    python check_setup.py --install  # same, then run pip install -r requirements.txt and explain failures
"""
from __future__ import annotations

import importlib.metadata as md
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
WIN = os.name == "nt"
MIN, NEWEST_TESTED = (3, 10), (3, 14)
PY = ".".join(map(str, sys.version_info[:3]))
PACKAGES = ["numpy", "scikit-learn", "pandas", "PyYAML", "gradio", "matplotlib", "pytest"]


def ok(msg): print(f"  [ok]   {msg}")
def warn(msg): print(f"  [warn] {msg}")
def bad(msg): print(f"  [fail] {msg}")


def env_cmd(var, value):
    return f'$env:{var}="{value}"' if WIN else f"export {var}={value}"


def new_venv_steps(version="3.13") -> str:
    if WIN:
        return ("    deactivate; Remove-Item -Recurse -Force .venv\n"
                f"    winget install -e --id Python.Python.{version}   # if  py -0  doesn't list {version}\n"
                f"    py -{version} -m venv .venv; .venv\\Scripts\\activate\n"
                "    python check_setup.py --install")
    return (f"    deactivate; rm -rf .venv; python{version} -m venv .venv; source .venv/bin/activate\n"
            "    python check_setup.py --install")


def check_python() -> bool:
    print(f"Python {PY} at {sys.executable}")
    if sys.version_info[:2] < MIN:
        bad(f"Python {MIN[0]}.{MIN[1]} or newer is required. Recreate the virtual environment:\n"
            + new_venv_steps())
        return False
    if sys.version_info[:2] > NEWEST_TESTED:
        warn(f"Python {sys.version_info[0]}.{sys.version_info[1]} is newer than the team tested "
             f"(up to {NEWEST_TESTED[0]}.{NEWEST_TESTED[1]}). It installs Gradio 6 instead of 5. "
             "If anything misbehaves, use Python 3.13 (steps below).")
    else:
        ok("Python version is supported")
    if sys.prefix == sys.base_prefix:
        warn("No virtual environment is active, so packages go into the system Python. Recommended:\n"
             + ("    py -3.13 -m venv .venv; .venv\\Scripts\\activate" if WIN
                else "    python3 -m venv .venv; source .venv/bin/activate"))
    else:
        ok(f"virtual environment active: {sys.prefix}")
    return True


def check_packages() -> bool:
    missing = []
    for name in PACKAGES:
        try:
            ok(f"{name} {md.version(name)}")
        except md.PackageNotFoundError:
            missing.append(name)
    if missing:
        bad(f"not installed: {', '.join(missing)}. Run  python check_setup.py --install")
    return not missing


def check_llm():
    gen = os.environ.get("RAG_GENERATOR", "").lower() or "(not set)"
    model = os.environ.get("RAG_LLM_MODEL")
    print(f"Baseline answer writer: RAG_GENERATOR={gen}")
    if os.environ.get("AGENT_LLM", "").strip().lower() in ("anthropic", "claude"):
        if not os.environ.get("ANTHROPIC_API_KEY"):
            bad("AGENT_LLM=anthropic needs ANTHROPIC_API_KEY (the agent stays offline without it)")
        if model and not model.startswith("claude"):
            bad(f"AGENT_LLM=anthropic but RAG_LLM_MODEL={model} is not a Claude model; clear it or set a Claude model")
    if gen in ("(not set)", "auto"):
        ok("baseline uses the agent's LLM if one is connected, otherwise offline extractive answers")
        if os.environ.get("ANTHROPIC_API_KEY"):
            if os.environ.get("AGENT_LLM", "").strip().lower() in ("anthropic", "claude"):
                ok("AGENT_LLM=anthropic: Claude plans the agent's tools and writes both answers")
            else:
                warn("ANTHROPIC_API_KEY is set but the dashboard ignores it unless you opt in with  "
                     + env_cmd("AGENT_LLM", "anthropic") + "  (agent + baseline) or  "
                     + env_cmd("RAG_GENERATOR", "anthropic") + "  (baseline only)")
    elif gen == "anthropic":
        if not os.environ.get("ANTHROPIC_API_KEY"):
            bad("RAG_GENERATOR=anthropic needs ANTHROPIC_API_KEY")
        if model and not model.startswith("claude"):
            bad(f"RAG_LLM_MODEL={model} is not a Claude model, so Claude will answer HTTP 400. "
                "Clear it (" + ("Remove-Item Env:RAG_LLM_MODEL" if WIN else "unset RAG_LLM_MODEL") + ") "
                "or set a Claude model such as claude-sonnet-5-5")
        print("  [info] Claude calls are billed to that API key's account; HTTP 400 'credit balance' means it has no credit")
    elif gen == "extractive":
        ok("offline answers (no LLM, no account). Fine for demos; not for baseline-vs-protected evaluation")
    elif model and model.startswith("claude"):
        warn(f"RAG_LLM_MODEL={model} is a Claude model but RAG_GENERATOR={gen}; the OpenAI-compatible "
             "server will reject it")


FAILURE_HINTS = [
    (("does not support Python", "PyO3's maximum supported version", "Failed building wheel"),
     "A package has no prebuilt wheel for Python {py}, so pip tried to compile it and failed. "
     "This is a Python-version problem, not a problem with this project. Use Python 3.13:\n{steps}"),
    (("Microsoft Visual C++", "error: Microsoft", "cargo", "rustc"),
     "pip tried to compile a package from source and your machine lacks the compiler. "
     "Use a Python version that has prebuilt wheels (3.13 is safest):\n{steps}"),
    (("Could not find a version that satisfies", "No matching distribution"),
     "pip found no compatible version for Python {py}. Check your internet connection, then try Python 3.13:\n{steps}"),
    (("Permission denied", "Access is denied", "WinError 5"),
     "pip couldn't write the files. Close programs that use the virtual environment (including a running "
     "dashboard) and make sure the venv is activated, then retry."),
    (("Connection", "timed out", "SSLError", "ProxyError"),
     "pip couldn't download packages. Check your internet connection or proxy settings, then retry."),
]


def install() -> bool:
    cmd = [sys.executable, "-m", "pip", "install", "-r", str(REPO / "requirements.txt")]
    print("\nRunning: " + " ".join(cmd) + "\n")
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          encoding="utf-8", errors="replace")
    print(proc.stdout[-4000:])
    if proc.returncode == 0:
        print("\nInstall finished. Start the dashboard with:  python dashboard/app.py")
        return True
    print("\n" + "=" * 72 + "\nINSTALL FAILED: what it means\n" + "=" * 72)
    for needles, text in FAILURE_HINTS:
        if any(n in proc.stdout for n in needles):
            print(text.format(py=PY, steps=new_venv_steps()))
            break
    else:
        print("pip failed for a reason this checker doesn't recognise. The last lines above show the error.")
    return False


def main() -> int:
    print("NorthStar setup check\n")
    if not check_python():
        return 1
    if "--install" in sys.argv[1:]:
        if not install():
            return 1
    print()
    pkgs = check_packages()
    print()
    check_llm()
    return 0 if pkgs else 1


if __name__ == "__main__":
    sys.exit(main())
