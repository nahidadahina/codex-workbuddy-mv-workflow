"""Local producer registration and read-only publisher preflight. Python 3.10+."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

PLATFORMS = ("douyin", "xiaohongshu", "bilibili")
MANIFEST = Path("_handoff/publish_manifest.json")


def read_json(path, default):
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else default


def save_json(path, data):
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        json.dump(data, tmp, ensure_ascii=False, indent=2)
        tmp.write("\n")
        tmp.flush()
        os.fsync(tmp.fileno())
    os.replace(tmp.name, path)


@contextmanager
def manifest_lock(root):
    lock = root / "_handoff" / "manifest.lock"
    lock.parent.mkdir(exist_ok=True)
    with lock.open("x"):
        pass
    try:
        yield
    finally:
        lock.unlink()


def fingerprint(path):
    sha1, sha256 = hashlib.sha1(), hashlib.sha256()
    size = 0
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            size += len(chunk)
            sha1.update(chunk)
            sha256.update(chunk)
    return size, sha1.hexdigest()[:8], sha256.hexdigest()


def check_asset(folder, entry):
    check = folder / "check_log.txt"
    log = check.read_text(encoding="utf-8-sig") if check.exists() else ""
    video = folder / "final_video.mp4"
    if not video.is_file() or video.is_symlink():
        return "MISSING_OR_LINKED_VIDEO", None
    size, short, digest = fp = fingerprint(video)
    if entry and (entry.get("bytes") != size or str(entry.get("sha1_8")).lower() != short):
        return "MANUAL_REVIEW_FINGERPRINT", fp
    if "GENERATE_FAILED" in log or "GENERATE_SUCCESS" not in log:
        return "CHECK_LOG_INELIGIBLE", fp
    if not size:
        return "EMPTY_VIDEO", fp
    result = subprocess.run([os.environ.get("FFMPEG", "ffmpeg"), "-nostdin", "-v", "error",
                             "-xerror", "-i", str(video), "-map", "0:v:0", "-map", "0:a:0",
                             "-f", "null", "-"], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    return ("OK" if result.returncode == 0 else "DECODE_OR_STREAM_FAILURE"), fp


def load_manifest(root):
    manifest = read_json(root / MANIFEST, {"schema": 1, "items": []})
    keys = [item["key"] for item in manifest["items"]]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate manifest keys require reconciliation")
    return manifest


def register(root, key, model):
    if Path(key).name != key or key.startswith(("_", ".")):
        raise ValueError("Select a direct song folder")
    folder = root / key
    if folder.resolve().parent != root.resolve():
        raise ValueError("Song folder resolves outside archive")
    with manifest_lock(root):
        manifest = load_manifest(root)
        entry = next((e for e in manifest["items"] if e["key"] == key), None)
        status, fp = check_asset(folder, entry)
        if status != "OK":
            raise ValueError(status)
        if entry is not None:
            return {"key": key, "registered": False, "reason": "already registered"}
        size, short, _ = fp
        manifest["items"].append({"key": key, "video": "final_video.mp4", "bytes": size,
                                  "sha1_8": short, "video_generation_model": model or "未确认",
                                  "status": "pending", "attempts": 0, "platforms": {}})
        save_json(root / MANIFEST, manifest)
    return {"key": key, "registered": True}


def platform_hint(platform, state, entry):
    values = []
    for source in (state, entry or {}):
        p = source.get("platforms", {}).get(platform)
        if isinstance(p, dict):
            p = p.get("status") or "UNRECOGNIZED"
        if p:
            values.append(str(p).upper())
    if any(v in {"PUBLISHED", "PUBLISHED_MANUAL"} for v in values):
        return "SKIP_PUBLISHED"
    if values or (entry or {}).get("status") in {"published", "claimed", "skipped"}:
        return "RECONCILE_EXISTING_STATE"
    return "CHECK_LEDGERS_ACCOUNT_AND_DRAFTS"


def scan(root):
    entries = {e["key"]: e for e in load_manifest(root)["items"]}
    rows = []
    ordered = sorted(root.iterdir(), key=lambda p: (getattr(p.stat(), "st_birthtime",
                                                            p.stat().st_ctime), p.name))
    for folder in ordered:
        if not folder.is_dir():
            continue
        row = {"folder": folder.name}
        rows.append(row)
        if folder.name.startswith(("_", ".")) or folder.is_symlink() or folder.resolve().parent != root.resolve():
            row["result"] = "EXCLUDED_DIRECTORY"
            continue
        entry = entries.get(folder.name)
        try:
            result, fp = check_asset(folder, entry)
            row["result"] = result
            state = read_json(folder / "codex_multi_confirmation_state.json", {})
            row["batch_id"] = state.get("batch_id") or (f"{folder.name}-{fp[2]}" if fp else None)
            row["video_generation_model"] = (entry or {}).get("video_generation_model") or "未确认"
            if result == "OK":
                row["platforms"] = {p: platform_hint(p, state, entry) for p in PLATFORMS}
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            row.update(result="MANUAL_REVIEW", reason=str(exc))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path, help="Private music video archive")
    commands = parser.add_subparsers(dest="command", required=True)
    reg = commands.add_parser("register")
    reg.add_argument("folder")
    reg.add_argument("--model", default="未确认", help="Model from this asset's generation record")
    commands.add_parser("scan")
    args = parser.parse_args()
    result = register(args.root, args.folder, args.model) if args.command == "register" else scan(args.root)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, TypeError, KeyError) as error:
        sys.exit(str(error))
