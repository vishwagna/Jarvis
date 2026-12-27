"""macOS tools: open or quit approved apps (optionally on a file or folder), report system status.

There is deliberately NO generic "run a command" or "run AppleScript" tool.
Each tool runs one fixed program, and commands are passed as argument LISTS
(never shell=True), so text from the model is only ever data, not shell code.
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import time
from pathlib import Path

from security.permissions import Risk
from tools.files import TEXT_SUFFIXES, make_safe_path
from tools.registry import Tool

_GB = 1024 ** 3

# Documents and media only. Anything macOS might EXECUTE when opened (.app,
# .command, .sh, .pkg, .dmg ...) is absent on purpose.
OPENABLE_SUFFIXES = TEXT_SUFFIXES | {
    ".pdf", ".ipynb", ".docx", ".xlsx", ".pptx", ".png", ".jpg", ".jpeg", ".gif",
    ".heic", ".mp3", ".m4a", ".wav", ".mp4", ".mov",
}


def _run(args: list[str], timeout: float = 10) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=timeout,
                              stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired as exc:
        raise ValueError(f"{os.path.basename(args[0])} took longer than {timeout:g}s") from exc


# Use the running instance only. A normal quit allows unsaved-work prompts.
_QUIT_APP = """
ObjC.import('AppKit')
function run(argv) {
    const apps = $.NSWorkspace.sharedWorkspace.runningApplications
    if (!Number(apps.count)) return 'unavailable'
    const matches = []
    for (let i = 0; i < apps.count; i++) {
        const app = apps.objectAtIndex(i)
        // JXA can bridge NSApplicationActivationPolicyRegular as the string "0".
        if (Number(app.activationPolicy) === 0 && ObjC.unwrap(app.localizedName) === argv[0])
            matches.push(app)
    }
    if (!matches.length) return 'absent'
    if (matches.length !== 1) return 'ambiguous'
    const app = matches[0]
    const pid = Number(app.processIdentifier)
    if (!(pid > 1)) return 'unavailable'
    if (argv[1] !== 'quit') return 'running:' + pid
    if (!app.terminate) return 'refused'
    return 'requested:' + pid
}
"""


def _app_status(name: str, action: str) -> str:
    done = _run(["/usr/bin/osascript", "-l", "JavaScript", "-e", _QUIT_APP, name, action])
    if done.returncode:
        raise ValueError(f"macOS couldn't check {name}")
    return done.stdout.strip()


def _quit_status(name: str) -> str:
    result = _app_status(name, "quit")
    if result == "absent":
        return result
    status, _, raw_pid = result.partition(":")
    if status != "requested" or not raw_pid.isdecimal() or int(raw_pid) <= 1:
        raise ValueError(f"Could not safely quit {name} ({status}).")
    # A normal quit is asynchronous. Signal 0 checks existence without sending a signal.
    pid = int(raw_pid)
    for _ in range(20):
        time.sleep(0.1)
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            # A fresh workspace lookup also catches an immediate relaunch.
            if _app_status(name, "check") == "absent":
                return "closed"
            return "unverified"
        except PermissionError:
            return "unverified"
    return "requested"


def parse_battery(text: str) -> dict:
    """Parse `pmset -g batt`. Kept separate from _run so it can be tested alone."""
    percent = re.search(r"(\d+)%;\s*([^;]+)", text)
    if not percent:
        return {"present": False}
    remaining = re.search(r"(\d+:\d\d) remaining", text)
    return {
        "present": True,
        "percent": int(percent.group(1)),
        "state": percent.group(2).strip(),
        "power_source": "AC" if "'AC Power'" in text else "battery",
        "time_remaining": remaining.group(1) if remaining else None,
    }


def get_system_status() -> dict:
    disk = shutil.disk_usage(os.path.expanduser("~"))
    mem = _run(["/usr/sbin/sysctl", "-n", "hw.memsize"]).stdout.strip()
    return {
        "battery": parse_battery(_run(["/usr/bin/pmset", "-g", "batt"]).stdout),
        "macos_version": platform.mac_ver()[0],
        "chip": platform.machine(),
        "memory_total_gb": round(int(mem) / _GB, 1) if mem.isdigit() else None,
        "disk_free_gb": round(disk.free / _GB, 1),
        "disk_total_gb": round(disk.total / _GB, 1),
        "cpu_cores": os.cpu_count(),
        "load_average_1min": round(os.getloadavg()[0], 2),
    }


def macos_tools(allowed_apps: tuple[str, ...],
                allowed_dirs: tuple[Path, ...] = ()) -> list[Tool]:
    safe_path = make_safe_path(allowed_dirs)

    def open_app(name: str) -> dict:
        # The registry already enforced the enum; re-check at the point of use.
        if name not in allowed_apps:
            raise ValueError(f"{name!r} is not in ALLOWED_APPS")
        done = _run(["/usr/bin/open", "-a", name])
        if done.returncode != 0:
            raise ValueError(done.stderr.strip() or f"could not open {name}")
        return {"opened": name}

    closable = [name for name in allowed_apps if name.casefold() != "finder"]

    def close_app(name: str) -> dict:
        if name not in closable:
            raise ValueError(f"Cannot quit {name}")
        return {"app": name, "status": _quit_status(name)}

    def open_in_app(path: str, app: str) -> dict:
        if app not in allowed_apps:
            raise ValueError(f"{app!r} is not in ALLOWED_APPS")
        target = safe_path(path)
        if not target.exists():
            raise ValueError("no such file or folder")
        if not target.is_dir() and target.suffix.lower() not in OPENABLE_SUFFIXES:
            raise ValueError(f"{target.suffix or 'this type'} files cannot be opened by JARVIS")
        if app == "Finder" and (target.is_file() or target.suffix):
            # Finder passes files and bundles (.app) to their default handler,
            # which can RUN them. -R only shows the item in its folder.
            args = ["/usr/bin/open", "-R", str(target)]
        else:
            args = ["/usr/bin/open", "-a", app, str(target)]
        done = _run(args)
        if done.returncode != 0:
            raise ValueError(done.stderr.strip() or f"could not open it in {app}")
        return {"opened": str(target), "app": app}

    tools = [
        Tool(
            name="get_system_status",
            description="Get this Mac's battery, disk space, memory size, CPU load and macOS version.",
            parameters={"type": "object", "properties": {}, "required": []},
            func=get_system_status,
        ),
    ]
    if allowed_apps:
        tools.append(Tool(
            name="open_app",
            description=("Open an approved Mac app by itself. Only the listed apps are possible. "
                         "To open a file or folder, use open_in_app instead."),
            parameters={
                "type": "object",
                "properties": {"name": {"type": "string", "enum": list(allowed_apps)}},
                "required": ["name"],
            },
            func=open_app,
            risk=Risk.SAFE,          # the allowlist is the approval
            side_effects=True,
        ))
    if closable:
        tools.append(Tool(
            name="close_app",
            description=("Request a normal quit of one running app. Only use on explicit "
                         "request. Status requested means exit is pending, absent means "
                         "already stopped, closed means exit verified."),
            parameters={
                "type": "object",
                "properties": {"name": {"type": "string", "enum": closable}},
                "required": ["name"],
            },
            func=close_app,
            risk=Risk.CONFIRM,
            approval_note="Quit the whole app, including all its windows.",
            side_effects=True,
        ))
    if allowed_apps and allowed_dirs:
        tools.append(Tool(
            name="open_in_app",
            description=("Open a file or folder in an approved Mac app, e.g. a project folder "
                         "in Visual Studio Code. Use the exact path from search_files."),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Full path of the file or folder."},
                    "app": {"type": "string", "enum": list(allowed_apps)},
                },
                "required": ["path", "app"],
            },
            func=open_in_app,
            risk=Risk.CONFIRM,       # the human checks it is the right path
            approval_note="Check that this is the file or folder you meant.",
            side_effects=True,
        ))
    return tools
