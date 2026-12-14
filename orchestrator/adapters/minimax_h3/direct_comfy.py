"""Prepare a direct Easy browser workflow and supervise its isolated Comfy server.

Never submits a prompt. The creator queues work from the actual Comfy frontend.
"""
from __future__ import annotations

import argparse
import copy
import json
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any

_BOOTSTRAP_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_BOOTSTRAP_ROOT))
from orchestrator.adapters.minimax_h3 import local_h3
from orchestrator.domain.seeds import derive_seed
from orchestrator.platform.containment import ProjectRoot
from orchestrator.platform.runtime_locations import (
    LEGACY_RUNTIME_PATHS,
    default_repository_root,
    resolve_runtime_directory,
)

ROOT = default_repository_root()
PROJECT = ProjectRoot(ROOT)
RUNTIME_DIRECTORY = resolve_runtime_directory("minimax_h3")
BASE = "_work/direct_comfy"
RUNTIME = "local_runtime"
COMFY = RUNTIME + "/source/ComfyUI"
PLUGIN = COMFY + "/custom_nodes/ComfyUI-MiniMaxH3-Easy"
PORT = 8298
URL = f"http://127.0.0.1:{PORT}"
GIB = 2**30
# Exact source snapshots present in retained prepared.json receipts before package relocation.
# These are provenance anchors only; newly prepared sessions record current package identities.
_LEGACY_SOURCE_IDENTITIES = {
    "direct_comfy.py": frozenset({
        (19277, "9385f41deaa0447cde06e261d7b82b7dfd7c6ae7423d8e58208d0d4cc59531f6"),
        (19389, "4b40c2aa516f88dd3c96b7fb7e3e81ab02c7026a9ed4cdacb46965c07ca258f8"),
    }),
    "local_h3.py": frozenset({
        (82955, "8783207c2ba05777538c2e8b6d55be76c39e3546b87233bd5c2427b25a8b6331"),
        (87034, "0ee803b5bc16e133222bc73eecbc16a2179f214af58cd7fe4704f90d230cffb4"),
    }),
}
PROMPT = ("Use <Video 1> as the visual reference. A realistic fixed security-camera view of an empty room. "
          "Preserve the room layout, furniture, lighting, camera position and quiet atmosphere. "
          "Audio: clearly audible continuous low electrical room hum and soft ventilation airflow throughout "
          "the entire eight seconds, naturally matched to this indoor room. No speech, voices or music. "
          "No cuts, camera movement, new people or dramatic sound events.")


def configure(runtime_dir: Path | None = None, project_root: Path | None = None) -> None:
    global PROJECT, RUNTIME_DIRECTORY
    RUNTIME_DIRECTORY = resolve_runtime_directory("minimax_h3", runtime_dir)
    PROJECT = ProjectRoot((project_root or ROOT).expanduser().resolve(strict=False))
    local_h3.configure(RUNTIME_DIRECTORY)


def h3_module() -> Any:
    local_h3.configure(RUNTIME_DIRECTORY)
    return local_h3


def project_identity(rel: str, *, project_root: ProjectRoot | None = None) -> dict[str, Any]:
    root = project_root or PROJECT
    path = root.resolve(rel)
    return {"path": rel, "bytes": path.stat().st_size, "sha256": h3_module().digest(path)}


def check_project_record(
    record: dict[str, Any], *, session_root: ProjectRoot, project_root: ProjectRoot
) -> None:
    recorded_path = record["path"]
    normalized = str(recorded_path).replace("\\", "/")
    legacy_runtime_rel = LEGACY_RUNTIME_PATHS["minimax_h3"].replace("\\", "/").rstrip("/")
    legacy_record_prefix = legacy_runtime_rel + "/direct_comfy/"
    legacy_runtime_path = (ROOT / legacy_runtime_rel).resolve(strict=False)
    if session_root.path == legacy_runtime_path:
        if not normalized.startswith(legacy_record_prefix):
            raise ValueError(f"Legacy project record is not repository-relative: {recorded_path}")
        record_root = ProjectRoot(ROOT)
    else:
        if normalized.startswith(legacy_record_prefix):
            raise ValueError(f"Project session record unexpectedly uses a legacy path: {recorded_path}")
        record_root = project_root
    observed = project_identity(recorded_path, project_root=record_root)
    if observed["bytes"] != record.get("bytes") or observed["sha256"] != record.get("sha256"):
        raise ValueError(f"Project session identity differs: {recorded_path}")


def check_package_record(record: dict[str, Any], name: str) -> None:
    observed = h3_module().package_identity(name)
    if observed["bytes"] == record.get("bytes") and observed["sha256"] == record.get("sha256"):
        return
    legacy = _LEGACY_SOURCE_IDENTITIES.get(name, frozenset())
    recorded = (record.get("bytes"), record.get("sha256"))
    if Path(str(record.get("path", ""))).name == name and recorded in legacy:
        return
    raise ValueError(f"Packaged H3 source identity differs: {name}")


def write_json(rel: str, obj: Any, *, project_root: ProjectRoot | None = None) -> None:
    root = project_root or PROJECT
    root.write_text(rel, json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def read_json(rel: str, *, project_root: ProjectRoot | None = None) -> Any:
    root = project_root or PROJECT
    return json.loads(root.read_text(rel))


def optimizer_disabled() -> None:
    # The backend global config, not the UI checkbox, controls optimize-on-run.
    path = h3_module().runtime_path(PLUGIN + "/prompt_optimizer.json")
    if path.exists() and bool(json.loads(path.read_text(encoding="utf-8")).get("optimize_on_run", False)):
        raise ValueError("Easy backend prompt optimization is enabled; no source/config mutation performed")


def resolve_session(
    rel: str, *, project_root: ProjectRoot | None = None
) -> tuple[ProjectRoot, str]:
    active_project = project_root or PROJECT
    normalized = str(rel).replace("\\", "/")
    legacy_runtime_rel = LEGACY_RUNTIME_PATHS["minimax_h3"].replace("\\", "/").rstrip("/")
    legacy_prefix = legacy_runtime_rel + "/direct_comfy/"

    if normalized.startswith(legacy_prefix):
        repository = ProjectRoot(ROOT)
        legacy_runtime = ProjectRoot(repository.resolve(legacy_runtime_rel))
        legacy_base = legacy_runtime.resolve("direct_comfy")
        legacy_path = repository.resolve(normalized)
        if legacy_path.parent == legacy_base and legacy_path.is_dir():
            return legacy_runtime, str(legacy_path.relative_to(legacy_runtime.path)).replace("\\", "/")

    path = active_project.resolve(normalized)
    project_base = active_project.resolve(BASE)
    if path.parent == project_base and path.is_dir():
        return active_project, str(path.relative_to(active_project.path)).replace("\\", "/")

    if normalized.startswith("direct_comfy/"):
        repository = ProjectRoot(ROOT)
        legacy_runtime = ProjectRoot(repository.resolve(legacy_runtime_rel))
        legacy_base = legacy_runtime.resolve("direct_comfy")
        legacy_path = legacy_runtime.resolve(normalized)
        if legacy_path.parent == legacy_base and legacy_path.is_dir():
            return legacy_runtime, str(legacy_path.relative_to(legacy_runtime.path)).replace("\\", "/")
    raise ValueError("Expected an existing direct_comfy session beneath the project or retained runtime")


def session_path(rel: str, *, project_root: ProjectRoot | None = None) -> str:
    """Return a contained session-relative name without changing the active project."""
    return resolve_session(rel, project_root=project_root)[1]


def prepare() -> str:
    h3 = h3_module()
    optimizer_disabled()
    run = BASE + "/" + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "_" + uuid.uuid4().hex[:8]
    PROJECT.make_dir(run)
    for leaf in ("input", "output", "temp", "user/default/workflows", "previews", "database"):
        PROJECT.make_dir(run + "/" + leaf)
    components = []
    for row in h3.catalog()["components"]:
        actual = h3.identity(h3.MODEL + "/" + row["model_relative_path"])
        if (actual["bytes"], actual["sha256"]) != (row["expected_bytes"], row["expected_sha256"]):
            raise ValueError("Model identity differs: " + row["role"])
        components.append({"role": row["role"], **actual})
    prior = "local_runs/20261110T060837Z_aadcfd60"
    generation_rel = prior + "/generation.json"
    generation_path = h3.runtime_path(generation_rel)
    if not generation_path.is_file():
        raise FileNotFoundError(f"Required prior MiniMax H3 proxy run is missing: {generation_path}")
    generation = h3.read_json(generation_rel)
    proxy = generation["sources"]["proxy"]
    h3.checked(proxy)
    h3.check_silent(
        h3.probe(proxy["path"], run, "source_proxy_probe", evidence_root=PROJECT), 384, 288
    )
    PROJECT.write_bytes(run + "/input/model_proxy.mp4", h3.runtime_path(proxy["path"]).read_bytes())
    manifest = h3.read_json(h3.INPUT)
    write_json(run + "/input/source_manifest.json", manifest)
    write_json(run + "/input/source_provenance.json", generation["sources"])
    write_json(run + "/input/rights_notices.json", h3.source_notices(manifest))
    info = h3.read_json(RUNTIME + "/receipts/object_info_easy.json")
    maximum = min(info["RandomNoise"]["input"]["required"]["noise_seed"][1]["max"], 2**53 - 1)
    seed = derive_seed("s1", 0, "minimax_h3_ambience", max_value=maximum)
    names = {row["role"]: Path(row["path"]).name for row in components}
    graph = {
        "1": {"class_type": "MiniMaxH3EasyLoader", "inputs": {
            "fl2va_model": "none", "ref2va_model": names["diffusion"], "text_encoder": names["text_encoder"],
            "video_vae": names["video_vae"], "audio_vae": names["audio_vae"]}},
        "2": {"class_type": "MiniMaxH3Easy", "inputs": {
            "h3_bundle": ["1", 0], "media": ["41", 0], "mode": "reference", "prompt": PROMPT,
            "resolution": "custom", "aspect_ratio": "4:3", "width": 384, "height": 288, "seconds": 8.0,
            "advanced": True, "fps": 24.0, "keyframe_role": "first", "ref_image_size": "match",
            "reference_mention_mode": "index", "prompt_optimizer_settings": False,
            "prompt_optimizer_scene_guide": "none"}},
        "13": {"class_type": "MiniMaxH3EasyOutput", "inputs": {"h3_context": ["2", 1]}},
        "4": {"class_type": "BasicGuider", "inputs": {"model": ["2", 0], "conditioning": ["13", 0]}},
        "5": {"class_type": "BasicScheduler", "inputs": {"model": ["2", 0], "scheduler": "simple", "steps": 20, "denoise": 1.0}},
        "6": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "7": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "res_multistep"}},
        "8": {"class_type": "SamplerCustomAdvanced", "inputs": {
            "noise": ["6", 0], "guider": ["4", 0], "sampler": ["7", 0], "sigmas": ["5", 0], "latent_image": ["13", 1]}},
        "9": {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["13", 2]}},
        "10": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["8", 0], "vae": ["13", 3]}},
        "11": {"class_type": "CreateVideo", "inputs": {"images": ["9", 0], "audio": ["10", 0], "fps": ["13", 4]}},
        "12": {"class_type": "SaveVideo", "inputs": {"video": ["11", 0], "filename_prefix": "direct_easy", "format": "mp4", "format.codec": "h264"}},
        "40": {"class_type": "LoadVideo", "inputs": {"file": "model_proxy.mp4"}},
        "41": {"class_type": "MiniMaxH3EasyMediaBridge", "inputs": {"image_count": 0, "video_count": 1, "audio_count": 0, "video_1": ["40", 0]}},
    }
    template_rel = PLUGIN + "/workflow/1.MiniMax_H3_Easy.json"
    workflow = copy.deepcopy(h3.read_json(template_rel))
    workflow["id"] = str(uuid.uuid4())
    workflow["revision"] = 0
    workflow["nodes"] = [n for n in workflow["nodes"] if n["id"] not in (15, 24, 25, 34)]
    workflow["links"] = [l for l in workflow["links"] if l[0] not in (27, 28, 36)]
    for link in workflow["links"]:
        if link[0] == 12:
            link[2] = 0
        if link[0] in (37, 38):
            link[1:3] = [2, 0]
    by_id = {n["id"]: n for n in workflow["nodes"]}
    by_id[1]["widgets_values"] = list(graph["1"]["inputs"].values())
    named = {k: v for k, v in graph["2"]["inputs"].items() if k not in ("h3_bundle", "media")}
    by_id[2]["widgets_values_named"] = named
    by_id[2]["widgets_values"] = ["reference", PROMPT, None, "custom", "4:3", 384, 288, 8.0, True, 24.0, "first", "match", "index", False, "none"]
    by_id[2]["properties"] = {"Node name for S&R": "MiniMaxH3Easy",
        "minimax_h3_prompt_reference_doc": {"version": 1, "text": PROMPT, "parts": [{"type": "text", "text": PROMPT}]},
        "minimax_h3_prompt_optimizer": {"enabled": False, "read_media": False, "scene_guide": "none"}}
    by_id[2]["inputs"][1]["link"] = 41
    by_id[2]["outputs"][0]["links"] = [37, 38]
    by_id[6]["widgets_values"] = [seed, "fixed"]
    by_id[5]["widgets_values"] = ["simple", 20, 1.0]
    by_id[7]["widgets_values"] = ["res_multistep"]
    by_id[8]["outputs"][0]["links"] = [11, 12]
    by_id[8]["outputs"][1]["links"] = []
    by_id[11]["outputs"][0]["links"] = [17]
    by_id[11]["widgets_values"] = [24.0]
    by_id[12]["widgets_values"] = ["direct_easy", "mp4", "h264"]
    by_id[2]["size"] = [460, 650]
    bridge_inputs = [{"name": f"{kind}_{i}", "type": "*", "link": 40 if (kind, i) == ("video", 1) else None}
                     for kind, count in (("image", 9), ("video", 3), ("audio", 3)) for i in range(1, count + 1)]
    workflow["nodes"].extend([
        {"id": 40, "type": "LoadVideo", "pos": [-1000, 0], "size": [320, 300], "flags": {}, "order": 0, "mode": 0,
         "inputs": [], "outputs": [{"name": "VIDEO", "type": "VIDEO", "links": [40]}], "properties": {"Node name for S&R": "LoadVideo"}, "widgets_values": ["model_proxy.mp4"]},
        {"id": 41, "type": "MiniMaxH3EasyMediaBridge", "pos": [-600, 0], "size": [300, 360], "flags": {}, "order": 1, "mode": 0,
         "inputs": bridge_inputs, "outputs": [{"name": "media_bundle", "type": "MINIMAX_H3_MEDIA_BUNDLE", "links": [41]}],
         "properties": {"Node name for S&R": "MiniMaxH3EasyMediaBridge"}, "widgets_values": [0, 1, 0]},
    ])
    workflow["links"].extend([[40, 40, 0, 41, 9, "VIDEO"], [41, 41, 0, 2, 1, "MINIMAX_H3_MEDIA_BUNDLE"]])
    workflow["last_node_id"] = 41
    workflow["last_link_id"] = 41
    workflow["groups"] = []
    workflow["extra"] = {"ds": {"scale": 0.65, "offset": [1050, 650]}}
    PROJECT.write_text(run + "/prompt.txt", PROMPT + "\n")
    write_json(run + "/workflow.json", workflow)
    write_json(run + "/api_graph.json", graph)
    for leaf in ("output", "temp", "user/default/workflows", "previews", "database"):
        PROJECT.make_dir(run + "/" + leaf)
    write_json(run + "/user/default/workflows/MiniMaxH3_Easy_Direct.json", workflow)
    receipt = {"status": "prepared_not_queued", "session": run, "created_utc": h3.utc(), "url": URL,
               "source_template": h3.identity(template_rel), "workflow": project_identity(run + "/workflow.json"),
               "api_graph": project_identity(run + "/api_graph.json"), "proxy": project_identity(run + "/input/model_proxy.mp4"),
               "models": components, "seed": {"shot_id": "s1", "degrade_seed": 0, "stage": "minimax_h3_ambience", "max_value": maximum, "value": seed},
               "comparison": "New direct Easy browser test, not a same-seed controlled A/B; browser seed clamped to JS safe integer range.",
               "memory": "Easy retains clip and VAEs and loads diffusion before conditioning; this direct route has no pipeline stage-release nodes and memory fit is unverified.",
               "optimizer": "Backend config absent or optimize_on_run false; workflow optimizer disabled; offline launch.",
               "notes": ["Removed unused image, RAMCleanup, turbo LoRA and attention patch", "Only downloaded Ref2VA NVFP4 weights selected; FL2VA none", "Explicit silent video MediaBridge, no audio input", "Custom384x288x192 at24fps; res_multistep20/simple/denoise1", "Both decoders use sampler output0; joint audio/video MP4 h264", "No generation queued"],
               "code": h3.package_identity("direct_comfy.py"), "helper": h3.package_identity("local_h3.py")}
    write_json(run + "/prepared.json", receipt)
    PROJECT.write_text(run + "/README.txt", f"Open {URL}; load workflow.json (also saved in workflow browser). Press Run once to test.\nOutput is under this session/output. No inference has been queued by preparation.\nServer stops on RAM safety floor, per-job30min deadline or2h idle.\nStop via: python -m orchestrator.adapters.minimax_h3.direct_comfy stop --session {run}\n")
    print(json.dumps({"status": receipt["status"], "session": run, "url": URL}), flush=True)
    return run


def http(endpoint: str, timeout: float = 3.0) -> Any:
    request = urllib.request.Request(URL + endpoint)
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=timeout) as response:
        return json.loads(response.read())


def serve(rel: str, *, session_root: ProjectRoot, project_root: ProjectRoot) -> None:
    run = rel
    h3 = h3_module()
    optimizer_disabled()
    prep = read_json(run + "/prepared.json", project_root=session_root)
    check_package_record(prep["code"], "direct_comfy.py")
    check_package_record(prep["helper"], "local_h3.py")
    for item in [prep["workflow"], prep["api_graph"], prep["proxy"]]:
        check_project_record(item, session_root=session_root, project_root=project_root)
    if session_root.resolve(run + "/started.json").exists():
        raise ValueError("Session already served; prepare a fresh session instead of replacing lifecycle evidence")
    with socket.socket() as check:
        check.bind(("127.0.0.1", PORT))
    gpu = h3.PynvmlProbe()
    baseline = h3.resources(gpu)
    if baseline["ram_available_bytes"] < 6 * GIB:
        raise MemoryError("Available RAM below6GiB admission floor; no server started")
    env = h3.clean_env(run, output_root=session_root)
    args = [str(h3.resolve_h3_interpreter()), "-B", str(h3.runtime_path(COMFY + "/main.py")),
            "--listen", "127.0.0.1", "--port", str(PORT), "--offline", "--disable-all-custom-nodes",
            "--whitelist-custom-nodes", "ComfyUI-MiniMaxH3-Easy", "--cuda-device", "0", "--use-pytorch-cross-attention",
            "--fast-disk", "--disable-pinned-memory", "--cache-none", "--base-directory", str(h3.runtime_path(COMFY)),
            "--models-directory", str(h3.runtime_path(h3.MODEL))]
    for leaf in ("input", "output", "temp", "user", "previews"):
        args.extend([f"--{leaf}-directory", str(session_root.resolve(run + "/" + leaf))])
    args.extend(["--database-url", "sqlite:///" + str(session_root.resolve(run + "/database/comfy.db")).replace("\\", "/")])
    stop = threading.Event()
    # Direct Easy startup reached frontend import at180s without model work; allow a bounded600s import window.
    state: dict[str, Any] = {"phase": "startup", "deadline": time.monotonic() + 600, "failure": None}
    tree = None
    process = None
    watchdog = None
    result: dict[str, Any] = {"status": "starting", "started_utc": h3.utc(), "session": run, "url": URL,
                              "command": args, "baseline": baseline, "queued_by_launcher": False}
    def watch() -> None:
        low = 0
        while not stop.is_set():
            try:
                snapshot = tree.refresh()
                if not any(p["live_identity_verified"] for p in snapshot):
                    raise RuntimeError("Owned Comfy process tree exited")
                reading = h3.resources(gpu, tree)
                session_root.append_line(run + "/resources.jsonl", json.dumps(reading))
                low = low + 1 if reading["ram_available_bytes"] < 2 * GIB else 0
                if low >= 3:
                    raise MemoryError("Available RAM below2GiB for3samples")
                if session_root.resolve(run + "/STOP").exists():
                    raise InterruptedError("Creator requested session stop")
                if time.monotonic() > state["deadline"]:
                    raise TimeoutError("Session deadline exceeded during " + state["phase"])
            except Exception as exc:  # noqa: BLE001 - watchdog retains and stops on every observation failure.
                state["failure"] = {"type": type(exc).__name__, "error": str(exc), "utc": h3.utc()}
                stop.set()
                try:
                    tree.stop()
                except Exception as cleanup_error:  # noqa: BLE001 - cleanup errors retained separately.
                    state["watchdog_cleanup_error"] = str(cleanup_error)
                return
            stop.wait(1.0)
    try:
        session_root.write_bytes(run + "/server.log", b"")
        with session_root.resolve(run + "/server.log").open("ab") as log:
            process = subprocess.Popen(args, cwd=h3.runtime_path(COMFY), env=env, stdout=log, stderr=subprocess.STDOUT,
                                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            tree = h3.OwnedProcessTree(process)
            tree.refresh()
            result["owned_process_identities"] = tree.snapshot()
            write_json(run + "/started.json", result, project_root=session_root)
            watchdog = threading.Thread(target=watch, daemon=True)
            watchdog.start()
            while not stop.is_set():
                try:
                    stats = http("/system_stats")
                    break
                except (OSError, ValueError):
                    stop.wait(0.5)
            if stop.is_set():
                raise RuntimeError("Server startup failed: " + json.dumps(state["failure"]))
            if not any("RTX 5070 Ti Laptop" in d.get("name", "") and d.get("type") == "cuda" for d in stats.get("devices", [])):
                raise RuntimeError("Comfy did not report the expected CUDA GPU; no CPU fallback accepted")
            info = http("/object_info", timeout=30)
            graph = read_json(run + "/api_graph.json", project_root=session_root)
            missing = sorted({v["class_type"] for v in graph.values()} - set(info))
            if missing:
                raise ValueError("Runtime lacks required workflow nodes: " + ",".join(missing))
            write_json(run + "/object_info.json", info, project_root=session_root)
            result.update({"status": "ready_not_queued", "ready_utc": h3.utc(), "system_stats": stats,
                           "owned_process_identities": tree.snapshot(), "queue_at_ready": http("/queue")})
            state.update({"phase": "browser_idle", "deadline": time.monotonic() + 7200})
            write_json(run + "/ready.json", result, project_root=session_root)
            print(json.dumps({"status": "ready_not_queued", "session": run, "url": URL}), flush=True)
            active = False
            while not stop.wait(1.0):
                queue = http("/queue")
                busy = bool(queue.get("queue_running") or queue.get("queue_pending"))
                if busy and not active:
                    state.update({"phase": "browser_execution", "deadline": time.monotonic() + 1800})
                    session_root.append_line(run + "/queue_events.jsonl", json.dumps({"utc": h3.utc(), "event": "creator_queue_active", "queue": queue}))
                elif active and not busy:
                    state.update({"phase": "browser_idle", "deadline": time.monotonic() + 7200})
                    session_root.append_line(run + "/queue_events.jsonl", json.dumps({"utc": h3.utc(), "event": "creator_queue_finished"}))
                active = busy
    except BaseException as exc:
        result["error"] = {"type": type(exc).__name__, "error": str(exc)}
        raise
    finally:
        stop.set()
        if watchdog is not None:
            watchdog.join(timeout=25)
        result["watchdog_failure"] = state["failure"]
        result["watchdog_cleanup_error"] = state.get("watchdog_cleanup_error")
        try:
            if tree is not None:
                result["cleanup"] = tree.stop()
        finally:
            result.update({"status": "stopped", "finished_utc": h3.utc(), "watchdog_joined": watchdog is None or not watchdog.is_alive()})
            write_json(run + "/stopped.json", result, project_root=session_root)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "serve", "stop"))
    parser.add_argument("--session")
    parser.add_argument("--runtime-dir", type=Path)
    parser.add_argument("--project-root", type=Path)
    args = parser.parse_args()
    configure(args.runtime_dir, args.project_root)
    if args.action == "prepare":
        prepare()
    else:
        if not args.session:
            parser.error("--session required for serve/stop")
        project_root = PROJECT
        session_root, run = resolve_session(args.session, project_root=project_root)
        if args.action == "serve":
            serve(run, session_root=session_root, project_root=project_root)
        else:
            session_root.write_text(run + "/STOP", "Creator requested stop\n")
            print(json.dumps({"status": "stop_requested", "session": run}), flush=True)


if __name__ == "__main__":
    main()
