"""Independent, adversarial tests for setup phase 2 (pinned-weight installs).

Written from the specification (phase-2 brief, fix rounds 1 and 2, SETUP_CONTRACT.md
sections 3, 4, 5 and 7), not from the implementation.  Every network call is mocked at the
lowest urllib seam (``HTTPSHandler.https_open`` / ``HTTPHandler.http_open``) so the real
opener, redirect handling and error processing run; any real socket use is recorded and
refused.  All files live under pytest's ``tmp_path``.
"""

from __future__ import annotations

import dataclasses
import hashlib
import http.client
import json
import os
import re
import shutil
import socket
import sys
import urllib.error
import urllib.parse
import urllib.request
import urllib.response
import zlib
from collections import namedtuple
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from email.message import Message
from pathlib import Path
from types import MappingProxyType
from typing import Any

import pytest
from click.testing import CliRunner

import orchestrator.adapters.comfyui.profiles as profiles
import orchestrator.api.cli as cli
import orchestrator.platform.doctor as doctor
import orchestrator.platform.setup as setup_mod
from orchestrator.platform.loopback_token import TOKEN_ENV
from orchestrator.platform.settings import Settings, resolve_settings

SECRET = "hf_SECRETtokenValue0123456789abcdefABCDEF"
HF = "huggingface.co"

STAGES = ("comfyui", "stable_audio", "trellis", "matfuse")

# Acceptance ids documented in SETUP_CONTRACT section 4.
LICENCES_FOR_STAGE: dict[str, tuple[str, ...]] = {
    "comfyui": ("apache-2.0",),
    "stable_audio": ("stability-ai-community-license",),
    "trellis": ("mit", "dinov3-meta-custom", "bria-cc-by-nc-4.0"),
    "matfuse": ("mit", "licence-not-stated"),
}
ID_FOR_LICENCE_NAME = {
    "Apache-2.0": "apache-2.0",
    "Stability AI Community License": "stability-ai-community-license",
    "MIT": "mit",
    "Meta DINOv3 License (custom)": "dinov3-meta-custom",
    "CC BY-NC 4.0": "bria-cc-by-nc-4.0",
    "licence not stated by the source": "licence-not-stated",
}
SHOWN_LICENCE_PATTERN = {
    "apache-2.0": r"apache",
    "stability-ai-community-license": r"stability",
    "mit": r"\bMIT\b",
    "dinov3-meta-custom": r"dinov3",
    "bria-cc-by-nc-4.0": r"CC BY-NC",
    "licence-not-stated": r"not stated",
}

DiskUsage = namedtuple("DiskUsage", "total used free")

PIN_TABLE_NAMES = (
    "TRELLIS_GGUF_PINS",
    "TRELLIS_SAFETENSOR_PINS",
    "TRELLIS_WEIGHT_PINS",
    "TRELLIS_CONFIG_PINS",
    "TRELLIS_DINO_PIN",
    "TRELLIS_BRIA_PIN",
    "MATFUSE_PINS",
    "MATFUSE_CLIP_PINS",
    "STABLE_AUDIO_PINS",
    "PROFILES",
)
ORIG = {name: getattr(profiles, name) for name in PIN_TABLE_NAMES}


# --------------------------------------------------------------------------- catalogue


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _fake_bytes(key: str) -> bytes:
    size = 20_000 + zlib.crc32(key.encode()) % 20_000
    block = hashlib.sha256(key.encode()).digest()
    return (block * (size // len(block) + 1))[:size]


def derive_url(source: str) -> str:
    """Spec: a HF /blob/ page URL downloads from /resolve/ at the same revision."""
    parsed = urllib.parse.urlsplit(source)
    host = (parsed.hostname or "").lower()
    if host == HF or host.endswith("." + HF):
        return source.replace("/blob/", "/resolve/", 1)
    return source


def route_key(url: str) -> str:
    return url.split("?", 1)[0].split("#", 1)[0]


@dataclass(frozen=True)
class Item:
    stage: str
    root: str
    rel: str
    data: bytes
    source: str
    licence_name: str
    access: str

    @property
    def name(self) -> str:
        return Path(self.rel).name

    @property
    def size(self) -> int:
        return len(self.data)

    @property
    def sha(self) -> str:
        return _sha(self.data)

    @property
    def url(self) -> str:
        return route_key(derive_url(self.source))

    @property
    def licence_id(self) -> str:
        return ID_FOR_LICENCE_NAME[self.licence_name]


def _swap_everywhere(monkeypatch: pytest.MonkeyPatch, old: Any, new: Any) -> None:
    for module_name, module in list(sys.modules.items()):
        if not module_name.startswith("orchestrator") or module is None:
            continue
        for attr, value in list(vars(module).items()):
            if value is old:
                monkeypatch.setattr(module, attr, new)


def _build_catalogue(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[Item]]:
    """Replace every pin table with tiny pins whose size/SHA match fabricated bytes."""
    memo: dict[int, Any] = {}
    items: dict[str, list[Item]] = {stage: [] for stage in STAGES}

    def artifact(pin: Any, stage: str, root: str, rel: str) -> Any:
        new = memo.get(id(pin))
        if new is None:
            data = _fake_bytes(f"{pin.sha256}:{rel}")
            new = dataclasses.replace(pin, bytes=len(data), sha256=_sha(data))
            memo[id(pin)] = new
            items[stage].append(Item(
                stage, root, rel, data, pin.source, pin.license_id, pin.access,
            ))
        return new

    def table(name: str, stage: str, root: str) -> Any:
        return MappingProxyType({
            key: artifact(pin, stage, root, key) for key, pin in ORIG[name].items()
        })

    new_tables: dict[str, Any] = {}
    new_tables["TRELLIS_GGUF_PINS"] = table("TRELLIS_GGUF_PINS", "trellis", "trellis")
    new_tables["TRELLIS_SAFETENSOR_PINS"] = table("TRELLIS_SAFETENSOR_PINS", "trellis", "trellis")
    new_tables["TRELLIS_WEIGHT_PINS"] = MappingProxyType({
        **new_tables["TRELLIS_GGUF_PINS"], **new_tables["TRELLIS_SAFETENSOR_PINS"],
    })
    new_tables["TRELLIS_CONFIG_PINS"] = table("TRELLIS_CONFIG_PINS", "trellis", "trellis")
    dino = ORIG["TRELLIS_DINO_PIN"]
    new_tables["TRELLIS_DINO_PIN"] = artifact(dino, "trellis", "trellis", dino.path)
    bria = ORIG["TRELLIS_BRIA_PIN"]
    new_tables["TRELLIS_BRIA_PIN"] = artifact(bria, "trellis", "trellis", bria.path)
    new_tables["MATFUSE_PINS"] = table("MATFUSE_PINS", "matfuse", "matfuse_model")
    new_tables["MATFUSE_CLIP_PINS"] = table("MATFUSE_CLIP_PINS", "matfuse", "matfuse_clip")

    def pinspec(pin: Any, stage: str) -> Any:
        new = memo.get(id(pin))
        if new is None:
            rel = f"{pin.category}/{pin.file_name}"
            data = _fake_bytes(f"{pin.sha256}:{rel}")
            new = pin.model_copy(update={"bytes": len(data), "sha256": _sha(data)})
            memo[id(pin)] = new
            items[stage].append(Item(
                stage, "weights", rel, data, pin.source, pin.license_id, pin.access,
            ))
        return new

    new_tables["STABLE_AUDIO_PINS"] = tuple(
        pinspec(pin, "stable_audio") for pin in ORIG["STABLE_AUDIO_PINS"]
    )
    new_profiles = {}
    for name, profile in ORIG["PROFILES"].items():
        new_pins = tuple(pinspec(pin, "comfyui") for pin in profile.pins)
        new_profiles[name] = profile.model_copy(update={"pins": new_pins})
    new_tables["PROFILES"] = MappingProxyType(new_profiles)
    # Only the default profile's pins are installable by default; keep it deterministic.
    default = ORIG["PROFILES"]["z_image_realgen"].pins
    wanted = {id(memo[id(pin)]) for pin in default}
    items["comfyui"] = [
        item for item in items["comfyui"]
        if any(id(memo[id(pin)]) in wanted and f"{pin.category}/{pin.file_name}" == item.rel
               for pin in default)
    ]
    for name in PIN_TABLE_NAMES:
        _swap_everywhere(monkeypatch, ORIG[name], new_tables[name])
        monkeypatch.setattr(profiles, name, new_tables[name])
    return items


# --------------------------------------------------------------------------- fake network


class _Reader:
    closed = False

    def __init__(self, steps: Iterable[Any]) -> None:
        self.steps = list(steps)

    def read(self, size: int = -1) -> bytes:
        if not self.steps:
            return b""
        step = self.steps.pop(0)
        if isinstance(step, BaseException):
            raise step
        return step

    def close(self) -> None:
        self.closed = True


class _Resp(urllib.response.addinfourl):
    def __init__(self, fp: Any, headers: Message, url: str, code: int, msg: str) -> None:
        super().__init__(fp, headers, url, code)
        self.msg = msg


def _resp(req: Any, code: int, steps: Iterable[Any], *, headers: dict[str, str] | None = None,
          msg: str = "OK") -> _Resp:
    message = Message()
    for key, value in (headers or {}).items():
        message[key] = value
    return _Resp(_Reader(steps), message, req.full_url, code, msg)


def body(data: bytes) -> Callable[[Any], _Resp]:
    return lambda req: _resp(req, 200, [data])


def steps(*parts: Any) -> Callable[[Any], _Resp]:
    return lambda req: _resp(req, 200, list(parts))


def status(code: int, text: bytes = b"denied") -> Callable[[Any], _Resp]:
    return lambda req: _resp(req, code, [text], msg="Denied")


def redirect(location: str, code: int = 302) -> Callable[[Any], _Resp]:
    return lambda req: _resp(req, code, [b""], headers={"Location": location}, msg="Found")


def raises(factory: Callable[[Any], BaseException]) -> Callable[[Any], _Resp]:
    def route(req: Any) -> _Resp:
        raise factory(req)
    return route


@dataclass
class Seen:
    url: str
    scheme: str
    host: str
    headers: dict[str, str]


class FakeNet:
    def __init__(self) -> None:
        self.routes: dict[str, Callable[[Any], _Resp]] = {}
        self.requests: list[Seen] = []
        self.socket_attempts: list[str] = []

    def handle(self, req: Any) -> _Resp:
        parsed = urllib.parse.urlsplit(req.full_url)
        self.requests.append(Seen(
            url=req.full_url,
            scheme=parsed.scheme.lower(),
            host=(parsed.hostname or "").lower(),
            headers={key.lower(): value for key, value in req.header_items()},
        ))
        route = self.routes.get(route_key(req.full_url))
        if route is None:
            return _resp(req, 404, [b"not found"], msg="Not Found")
        return route(req)

    def urls(self) -> list[str]:
        return [route_key(seen.url) for seen in self.requests]

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fake = self

        def https_open(handler: Any, req: Any) -> _Resp:
            return fake.handle(req)

        monkeypatch.setattr(urllib.request.HTTPSHandler, "https_open", https_open)
        monkeypatch.setattr(urllib.request.HTTPHandler, "http_open", https_open)

        def blocked(*args: Any, **kwargs: Any) -> Any:
            fake.socket_attempts.append(repr(args)[:120])
            raise OSError("network access is blocked in tests")

        monkeypatch.setattr(socket.socket, "connect", blocked)
        monkeypatch.setattr(socket.socket, "connect_ex", blocked)
        monkeypatch.setattr(socket, "create_connection", blocked)
        monkeypatch.setattr(socket, "getaddrinfo", blocked)


# --------------------------------------------------------------------------- world


class _Backend:
    def __init__(self) -> None:
        self.values = {TOKEN_ENV: "d" * 64}

    def get_user_env(self, name: str) -> str | None:
        return self.values.get(name)

    def set_user_env(self, name: str, value: str) -> str | None:
        self.values[name] = value
        return None


class Env:
    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.tmp = tmp_path
        self.monkeypatch = monkeypatch
        self.net = FakeNet()
        self.free = 10 ** 15
        self.items = _build_catalogue(monkeypatch)
        self.net.install(monkeypatch)
        monkeypatch.delenv("HF_TOKEN", raising=False)
        for proxy in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY"):
            monkeypatch.delenv(proxy, raising=False)
        monkeypatch.setenv(TOKEN_ENV, "d" * 64)
        monkeypatch.setattr(setup_mod, "default_env_backend", lambda _dir: _Backend())
        monkeypatch.setattr(doctor, "run_doctor", lambda settings, deep=False: {"status": "stubbed"})
        monkeypatch.setattr(doctor, "_run_bounded", lambda _cmd, _timeout: (1, b""))
        empty_repo = tmp_path / "empty_repo"
        empty_repo.mkdir()
        self.repo = empty_repo
        monkeypatch.setattr(setup_mod, "_DEFAULT_REPO_ROOT", empty_repo)
        empty_path = tmp_path / "empty_path"
        empty_path.mkdir()
        monkeypatch.setenv("PATH", str(empty_path))
        monkeypatch.setenv("ProgramFiles", str(tmp_path / "pf"))
        monkeypatch.delenv("ProgramFiles(x86)", raising=False)
        monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "lad"))
        home = tmp_path / "home"
        home.mkdir()
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
        for name in dir(setup_mod):
            if re.fullmatch(r"_(WINDOWS|POSIX)_(BLENDER|FFMPEG|COMFYUI|WEIGHTS)_FALLBACKS", name):
                monkeypatch.setattr(setup_mod, name, ())

        def disk_usage(_path: Any) -> DiskUsage:
            return DiskUsage(self.free * 2, 0, self.free)

        monkeypatch.setattr(shutil, "disk_usage", disk_usage)

    def new_world(self, name: str = "w") -> World:
        return World(self, self.tmp / name)

    def serve_all(self, stage: str) -> None:
        for item in self.items[stage]:
            self.net.routes[item.url] = body(item.data)


class World:
    def __init__(self, env: Env, base: Path) -> None:
        self.env = env
        self.net = env.net
        self.base = base
        self.weights = base / "models"
        self.comfy = base / "comfy"
        self.project = base / "projects"
        self.cfg = base / "cfg"
        self.settings_path = self.cfg / "settings.toml"
        self.cfg.mkdir(parents=True)
        self.project.mkdir(parents=True)
        self.roots = {
            "weights": self.weights,
            "trellis": self.comfy / "ComfyUI" / "models" / "Trellis2",
            "matfuse_model": self.weights / "matfuse",
            "matfuse_clip": self.weights / "clip-ViT-B-16",
        }
        self.write_settings()

    # -- settings ----------------------------------------------------------------
    def write_settings(self, **sections: dict[str, Any]) -> None:
        data = Settings().model_dump(mode="python")
        data["project_root"] = self.project
        data["binaries"].update(
            blender_exe=self.base / "no-blender.exe",
            ffmpeg_exe=self.base / "no-ffmpeg.exe",
            ntsc_pipe_exe=self.base / "no-ntsc.exe",
            comfyui_root=self.comfy,
        )
        data["image_models"]["weights_dir"] = self.weights
        for name, update in sections.items():
            data[name].update(update)
        settings = Settings.model_validate(data)
        self.settings_path.write_text(setup_mod.dump_settings_toml(settings), encoding="utf-8")

    def settings(self) -> Settings:
        return resolve_settings(self.settings_path, verify_paths=False).settings

    def reset(self) -> None:
        for path in (self.weights, self.comfy):
            shutil.rmtree(path, ignore_errors=True)
        self.write_settings()

    # -- paths -------------------------------------------------------------------
    def dest(self, item: Item) -> Path:
        return self.roots[item.root] / item.rel

    def place(self, item: Item, data: bytes | None = None) -> Path:
        path = self.dest(item)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(item.data if data is None else data)
        return path

    def tree(self) -> set[str]:
        found: set[str] = set()
        for root in (self.weights, self.comfy):
            if root.exists():
                found.update(str(p.relative_to(self.base)) for p in root.rglob("*") if p.is_file())
        return found

    def snapshot(self) -> tuple[Any, ...]:
        return (
            self.tree(),
            self.settings_path.read_bytes(),
            sorted(p.name for p in self.cfg.iterdir()),
        )

    def stray_files(self, items: Iterable[Item], *, expect_absent: Iterable[Item] = ()) -> set[str]:
        finals = {str(self.dest(item).relative_to(self.base)) for item in items}
        return {p for p in self.tree() if p not in finals}

    # -- running -------------------------------------------------------------------
    def _args(self, stages: Iterable[str], *, accept: Iterable[str], only: Iterable[str] | None,
              interactive: bool, extra: Iterable[str], answers: Path | None, json_out: bool) -> list[str]:
        stage_list = list(stages)
        keep = set(only if only is not None else stage_list)
        args = ["setup", "--settings", str(self.settings_path), "--project-root", str(self.project)]
        if not interactive:
            args.append("--non-interactive")
        for stage in stage_list:
            args += ["--stage", f"{stage}=install"]
        for spec in setup_mod.STAGE_REGISTRY:
            if spec.stage_id not in keep:
                args += ["--skip", spec.stage_id]
        for licence in accept:
            args += ["--accept-licence", licence]
        if answers is not None:
            args += ["--answers", str(answers)]
        if json_out:
            args.append("--json")
        args += list(extra)
        return args

    def cli(self, stages: Iterable[str] = (), *, accept: Iterable[str] = (), only: Iterable[str] | None = None,
            input: str | None = None, extra: Iterable[str] = (), answers: Path | None = None,
            json_out: bool = False) -> Any:
        args = self._args(stages, accept=accept, only=only, interactive=input is not None,
                          extra=extra, answers=answers, json_out=json_out)
        return CliRunner().invoke(cli.app, args, input=input)

    def run_direct(self, stages: Iterable[str], *, accept: Iterable[str] = (),
                   extra_reservations: Iterable[str] = ()) -> tuple[int, dict[str, Any], list[str]]:
        stage_list = list(stages)
        out: list[str] = []
        code, summary = setup_mod.run_setup(
            settings_path=self.settings_path,
            project_root=self.project,
            non_interactive=True,
            stage_flags=[f"{s}=install" for s in stage_list],
            skip_flags=[s.stage_id for s in setup_mod.STAGE_REGISTRY if s.stage_id not in stage_list],
            accept_licences=list(accept),
            accept_reference_reservations=list(extra_reservations),
            env_backend=_Backend(),
            repo_root=self.env.repo,
            run_probes=False,
            echo=out.append,
        )
        return code, summary, out

    def serve(self, stage: str) -> None:
        self.env.serve_all(stage)

    def all_text(self) -> str:
        """Every readable byte under the test's tmp tree (settings, logs, leftovers)."""
        chunks: list[str] = []
        for path in self.env.tmp.rglob("*"):
            if path.is_file():
                try:
                    chunks.append(path.read_bytes().decode("latin-1"))
                except OSError:
                    continue
        return "\n".join(chunks)


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    environment = Env(tmp_path, monkeypatch)
    yield environment
    assert environment.net.socket_attempts == [], "a real socket was opened"


@pytest.fixture
def world(env: Env) -> World:
    return env.new_world()


# --------------------------------------------------------------------------- helpers


def digits(text: str) -> str:
    return re.sub(r"(?<=\d),(?=\d)", "", text)


def chain_text(exc: BaseException | None) -> str:
    seen: set[int] = set()
    parts: list[str] = []
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        parts.append(str(exc))
        parts.append(repr(exc))
        parts.extend(getattr(exc, "__notes__", []))
        parts.extend(str(arg) for arg in exc.args)
        exc = exc.__cause__ or (None if exc.__suppress_context__ else exc.__context__)
    return "\n".join(parts)


def accept_all(stage: str) -> list[str]:
    return list(LICENCES_FOR_STAGE[stage])


def requested_for(env: Env, stage: str) -> list[str]:
    wanted = {item.url for item in env.items[stage]}
    return [url for url in env.net.urls() if url in wanted]


def stage_row(settings: Settings, stage: str, repo: Path) -> dict[str, Any]:
    rows = setup_mod.get_setup_status(settings, repo_root=repo)["stages"]
    return next(row for row in rows if row["stage"] == stage)


def assert_ok_exit(result: Any) -> None:
    assert result.exit_code in (0, 3), result.output


def pick_item(env: Env, stage: str, which: int) -> Item:
    return sorted(env.items[stage], key=lambda i: i.rel)[which]


# =========================================================================== 1. pin facts
# These tests read the original (unpatched) tables.


def test_image_weight_pin_sizes_recorded() -> None:
    pins = {pin.file_name: pin for pin in ORIG["PROFILES"]["z_image_realgen"].pins}
    assert pins["z_image_int8_convrot.safetensors"].bytes == 6_201_001_296
    assert pins["qwen_3_4b.safetensors"].bytes == 8_044_982_048
    assert pins["ae.safetensors"].bytes == 335_304_388
    assert pins["realgen_v2.safetensors"].bytes == 317_598_656


def test_bria_pin_points_at_rembg_release_and_is_cc_by_nc() -> None:
    bria = ORIG["TRELLIS_BRIA_PIN"]
    assert bria.source == (
        "https://github.com/danielgatis/rembg/releases/download/v0.0.0/bria-rmbg-2.0.onnx"
    )
    assert "CC BY-NC" in bria.license_id


def test_pin_licence_and_access_facts_recorded_beside_pins() -> None:
    for pin in ORIG["STABLE_AUDIO_PINS"]:
        assert pin.access == "huggingface_token"
        assert "stability" in pin.license_id.lower()
    for pin in ORIG["PROFILES"]["z_image_realgen"].pins:
        assert pin.access == "anonymous"
        assert pin.license_id == "Apache-2.0"
    assert "dinov3" in ORIG["TRELLIS_DINO_PIN"].license_id.lower()
    assert all(pin.license_id == "MIT" for pin in ORIG["TRELLIS_GGUF_PINS"].values())
    assert all(pin.license_id == "MIT" for pin in ORIG["MATFUSE_PINS"].values())
    assert all("not stated" in pin.license_id for pin in ORIG["MATFUSE_CLIP_PINS"].values())


def test_every_installable_pin_has_exact_size() -> None:
    pins: list[Any] = [ORIG["TRELLIS_DINO_PIN"], ORIG["TRELLIS_BRIA_PIN"], *ORIG["STABLE_AUDIO_PINS"]]
    for name in ("TRELLIS_GGUF_PINS", "TRELLIS_SAFETENSOR_PINS", "TRELLIS_CONFIG_PINS",
                 "MATFUSE_PINS", "MATFUSE_CLIP_PINS"):
        pins.extend(ORIG[name].values())
    pins.extend(ORIG["PROFILES"]["z_image_realgen"].pins)
    assert all(isinstance(pin.bytes, int) and pin.bytes > 0 for pin in pins)


def test_prop_generation_contract_states_licences() -> None:
    text = (Path(setup_mod.__file__).parents[1] / "adapters" / "PROP_GENERATION_CONTRACT.md").read_text(
        encoding="utf-8"
    )
    assert "CC BY-NC 4.0" in text
    assert "DINOv3" in text
    assert "Not recorded" not in text


def test_blob_page_urls_map_to_resolve_at_same_revision() -> None:
    blob = "https://huggingface.co/Comfy-Org/Z-Image/blob/abc123/split_files/vae/ae.safetensors"
    assert setup_mod.download_url_for_source(blob) == blob.replace("/blob/", "/resolve/")
    resolve = "https://huggingface.co/x/y/resolve/abc123/a.bin"
    assert setup_mod.download_url_for_source(resolve) == resolve
    github = ORIG["TRELLIS_BRIA_PIN"].source
    assert setup_mod.download_url_for_source(github) == github


# =========================================================================== 2. acceptance


@pytest.mark.parametrize("stage", STAGES)
def test_noninteractive_without_acceptance_is_refused(env: Env, world: World, stage: str) -> None:
    world.serve(stage)
    monkey_token = SECRET  # present, so only the licence can be the reason
    env.monkeypatch.setenv("HF_TOKEN", monkey_token)
    before = world.snapshot()
    result = world.cli([stage])
    assert result.exit_code == 1, result.output
    assert env.net.requests == []
    assert world.snapshot() == before
    assert any(licence in result.output for licence in LICENCES_FOR_STAGE[stage]), result.output


PARTIAL = [
    (stage, omitted)
    for stage in ("trellis", "matfuse")
    for omitted in LICENCES_FOR_STAGE[stage]
]


@pytest.mark.parametrize(("stage", "omitted"), PARTIAL)
def test_accepting_all_but_one_licence_is_refused(env: Env, world: World, stage: str, omitted: str) -> None:
    world.serve(stage)
    before = world.snapshot()
    accepted = [lid for lid in LICENCES_FOR_STAGE[stage] if lid != omitted]
    result = world.cli([stage], accept=accepted)
    assert result.exit_code == 1, result.output
    assert omitted in result.output
    assert env.net.requests == []
    assert world.snapshot() == before


@pytest.mark.parametrize("stage", STAGES)
def test_licences_of_other_stages_do_not_cover_this_stage(env: Env, world: World, stage: str) -> None:
    world.serve(stage)
    own_only = {
        lid for lid in LICENCES_FOR_STAGE[stage]
        if not any(lid in LICENCES_FOR_STAGE[other] for other in STAGES if other != stage)
    }
    assert own_only, "every stage has at least one licence of its own"
    accepted = sorted({
        lid for other in STAGES if other != stage for lid in LICENCES_FOR_STAGE[other]
    } - own_only)
    before = world.snapshot()
    result = world.cli([stage], accept=accepted)
    assert result.exit_code == 1, result.output
    assert env.net.requests == []
    assert world.snapshot() == before
    assert all(lid in result.output for lid in own_only)


def test_found_and_reservation_flags_do_not_accept_licences(env: Env, world: World) -> None:
    world.serve("trellis")
    before = world.snapshot()
    result = world.cli(["trellis"], extra=["--accept-found", "--accept-reference-reservations", "trellis"])
    assert result.exit_code == 1, result.output
    assert env.net.requests == []
    assert world.snapshot() == before


def test_previous_install_does_not_imply_acceptance_on_rerun(env: Env, world: World) -> None:
    world.serve("comfyui")
    assert_ok_exit(world.cli(["comfyui"], accept=accept_all("comfyui")))
    env.net.requests.clear()
    before = world.snapshot()
    result = world.cli(["comfyui"])
    assert result.exit_code == 1, result.output
    assert env.net.requests == []
    assert world.snapshot() == before


def test_non_installable_stage_cannot_be_installed(env: Env, world: World) -> None:
    before = world.snapshot()
    result = world.cli(["blender"], accept=["mit", "apache-2.0"])
    assert result.exit_code == 1, result.output
    assert env.net.requests == []
    assert world.snapshot() == before


@pytest.mark.parametrize("stage", STAGES)
def test_full_acceptance_installs_each_file_once(env: Env, world: World, stage: str) -> None:
    world.serve(stage)
    env.monkeypatch.setenv("HF_TOKEN", SECRET)
    result = world.cli([stage], accept=accept_all(stage))
    assert_ok_exit(result)
    expected = sorted(item.url for item in env.items[stage])
    assert sorted(env.net.urls()) == expected
    for item in env.items[stage]:
        assert world.dest(item).read_bytes() == item.data
    assert world.stray_files(env.items[stage]) == set()


@pytest.mark.parametrize("answers_kind", ["toml", "json"])
def test_answers_file_acceptance_is_equivalent_to_flags(env: Env, world: World, answers_kind: str) -> None:
    stage = "trellis"
    world.serve(stage)
    ids = accept_all(stage)
    assert_ok_exit(world.cli([stage], accept=ids))
    via_flags = (world.tree(), world.settings().model_dump(mode="json"))
    world.reset()
    env.net.requests.clear()
    if answers_kind == "toml":
        answers = world.base / "answers.toml"
        answers.write_text(
            "accept_licences = [" + ", ".join(f'"{i}"' for i in ids) + "]\n"
            f'[stages]\n{stage} = "install"\n',
            encoding="utf-8",
        )
    else:
        answers = world.base / "answers.json"
        answers.write_text(json.dumps({"stages": {stage: "install"}, "accept_licences": ids}), encoding="utf-8")
    only = [stage]
    args = world._args([], accept=[], only=only, interactive=False, extra=[], answers=answers, json_out=False)
    result = CliRunner().invoke(cli.app, args)
    assert_ok_exit(result)
    assert (world.tree(), world.settings().model_dump(mode="json")) == via_flags


@pytest.mark.parametrize("answers_kind", ["toml", "json"])
def test_answers_file_partial_acceptance_is_refused(env: Env, world: World, answers_kind: str) -> None:
    stage = "trellis"
    world.serve(stage)
    ids = accept_all(stage)[:-1]
    before = world.snapshot()
    if answers_kind == "toml":
        answers = world.base / "answers.toml"
        answers.write_text(
            "accept_licences = [" + ", ".join(f'"{i}"' for i in ids) + "]\n"
            f'[stages]\n{stage} = "install"\n',
            encoding="utf-8",
        )
    else:
        answers = world.base / "answers.json"
        answers.write_text(json.dumps({"stages": {stage: "install"}, "accept_licences": ids}), encoding="utf-8")
    args = world._args([], accept=[], only=[stage], interactive=False, extra=[], answers=answers, json_out=False)
    result = CliRunner().invoke(cli.app, args)
    assert result.exit_code == 1, result.output
    assert accept_all(stage)[-1] in result.output
    assert env.net.requests == []
    assert world.snapshot() == before


@pytest.mark.parametrize("stage", STAGES)
@pytest.mark.parametrize("reply", ["n\n", "no\n", "\n"])
def test_interactive_decline_downloads_nothing(env: Env, world: World, stage: str, reply: str) -> None:
    world.serve(stage)
    env.monkeypatch.setenv("HF_TOKEN", SECRET)
    before = world.snapshot()
    result = world.cli(input="install\n" + reply, only=[stage])
    assert result.exit_code in (0, 3), result.output
    assert env.net.requests == []
    assert world.snapshot()[0] == before[0]


@pytest.mark.parametrize("stage", STAGES)
def test_interactive_eof_at_acceptance_downloads_nothing(env: Env, world: World, stage: str) -> None:
    world.serve(stage)
    env.monkeypatch.setenv("HF_TOKEN", SECRET)
    before = world.snapshot()
    result = world.cli(input="install\n", only=[stage])
    assert result.exit_code != 0
    assert env.net.requests == []
    assert world.snapshot()[0] == before[0]


def test_interactive_invalid_reply_is_not_acceptance(env: Env, world: World) -> None:
    world.serve("comfyui")
    result = world.cli(input="install\nmaybe\nperhaps\nno\n", only=["comfyui"])
    assert result.exit_code in (0, 3), result.output
    assert env.net.requests == []
    assert world.tree() == set()


def test_interactive_yes_installs(env: Env, world: World) -> None:
    world.serve("comfyui")
    result = world.cli(input="install\ny\n", only=["comfyui"])
    assert_ok_exit(result)
    assert len(env.net.requests) == len(env.items["comfyui"])
    for item in env.items["comfyui"]:
        assert world.dest(item).read_bytes() == item.data


# =========================================================================== 3. shown before acceptance


@pytest.mark.parametrize("stage", STAGES)
def test_summary_is_shown_before_any_download(env: Env, world: World, stage: str) -> None:
    world.serve(stage)
    env.free = 123 * 1024 ** 3
    result = world.cli(input="install\nno\n", only=[stage])
    assert env.net.requests == []
    out = digits(result.output)
    for item in env.items[stage]:
        assert item.name in out, item.name
        assert str(item.size) in out, (item.name, item.size)
        assert item.source in out or derive_url(item.source) in out
        assert re.search(SHOWN_LICENCE_PATTERN[item.licence_id], out, re.I), item.licence_id
    assert str(sum(item.size for item in env.items[stage])) in out
    assert re.search(r"free", out, re.I)
    assert str(env.free) in out or re.search(r"\b123(\.0+)?\s*GiB", out)
    if stage == "stable_audio":
        assert "HF_TOKEN" in out or re.search(r"token", out, re.I)


# =========================================================================== 4. integrity


def _corrupt(kind: str, item: Item) -> Callable[[Any], _Resp]:
    data = item.data
    if kind == "short":
        return body(data[:-1])
    if kind == "long":
        return body(data + b"!")
    if kind == "flipped":
        return body(data[:-1] + bytes([data[-1] ^ 0xFF]))
    if kind == "empty":
        return body(b"")
    if kind == "truncated_exc":
        return steps(data[: len(data) // 2], http.client.IncompleteRead(data[: len(data) // 2], 10))
    if kind == "reset_exc":
        return steps(data[: len(data) // 2], ConnectionResetError("reset by peer"))
    if kind == "http500":
        return status(500)
    if kind == "http404":
        return status(404)
    raise AssertionError(kind)


KINDS = ["short", "long", "flipped", "empty", "truncated_exc", "reset_exc", "http500", "http404"]


@pytest.mark.parametrize("which", [0, -1])
@pytest.mark.parametrize("kind", KINDS)
def test_bad_download_leaves_no_file_and_names_it(env: Env, world: World, kind: str, which: int) -> None:
    stage = "comfyui"
    world.serve(stage)
    bad = pick_item(env, stage, which)
    env.net.routes[bad.url] = _corrupt(kind, bad)
    before_settings = world.settings_path.read_bytes()
    result = world.cli([stage], accept=accept_all(stage))
    assert result.exit_code == 1, result.output
    assert bad.name in result.output
    assert not world.dest(bad).exists()
    others = [item for item in env.items[stage] if item is not bad]
    assert world.stray_files(others) == set(), "temporary or partial file left behind"
    assert world.settings_path.read_bytes() == before_settings


@pytest.mark.parametrize("stage", STAGES)
def test_correct_bytes_land_where_status_function_looks_and_pass_weight_checks(
    env: Env, world: World, stage: str
) -> None:
    if stage in RUNTIME_RESERVATIONS:
        # Enabled stages are the ones whose status function actually inspects the weights.
        section = dict(RUNTIME_RESERVATIONS[stage])
        if stage == "matfuse":
            python = world.base / "matfuse-python.exe"
            python.write_bytes(b"")
            section["python_exe"] = python
        world.write_settings(**{stage: section})
    if stage in ("stable_audio", "comfyui"):
        exe = world.comfy / "python_embeded" / "python.exe"
        exe.parent.mkdir(parents=True)
        exe.write_bytes(b"")
    world.serve(stage)
    env.monkeypatch.setenv("HF_TOKEN", SECRET)
    assert_ok_exit(world.cli([stage], accept=accept_all(stage)))
    settings = world.settings()
    for item in env.items[stage]:
        assert world.dest(item).read_bytes() == item.data
    if stage in ("comfyui", "stable_audio", "matfuse"):
        # With a (fake) runtime in place the real status function must accept the weights.
        assert stage_row(settings, stage, env.repo)["status"] == "ready"
    if stage == "comfyui":
        assert doctor.check_pinned_image_weights(settings)["status"] == "ok"
    if stage == "stable_audio":
        assert doctor.check_stable_audio(settings)["status"] == "ok"
    # The stage's real status function with weights present must differ from the same
    # settings with every weight removed, and only the latter may blame the weights.
    with_weights = stage_row(settings, stage, env.repo)
    for item in env.items[stage]:
        world.dest(item).unlink()
    without = stage_row(settings, stage, env.repo)
    text_with = with_weights["reason"] + " " + with_weights["next_step"]
    text_without = without["reason"] + " " + without["next_step"]
    assert text_with != text_without
    assert re.search(r"weight|pinned|missing", text_without, re.I)


def test_all_stages_status_ready_when_runtime_also_exists(env: Env, world: World) -> None:
    """comfyui reaches 'ready' with a (fake) portable runtime plus installed weights."""
    world.serve("comfyui")
    exe = world.comfy / "python_embeded" / "python.exe"
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"")
    assert_ok_exit(world.cli(["comfyui"], accept=accept_all("comfyui")))
    assert stage_row(world.settings(), "comfyui", env.repo)["status"] == "ready"


# =========================================================================== 5. reuse


def test_verified_files_are_not_downloaded_again(env: Env, world: World) -> None:
    stage = "comfyui"
    for item in env.items[stage]:
        world.place(item)
    stamp = {item.name: world.dest(item).stat().st_mtime_ns for item in env.items[stage]}
    result = world.cli([stage], accept=accept_all(stage))
    assert_ok_exit(result)
    assert env.net.requests == []
    assert {i.name: world.dest(i).stat().st_mtime_ns for i in env.items[stage]} == stamp


def test_partial_reuse_requests_only_missing_files(env: Env, world: World) -> None:
    stage = "comfyui"
    world.serve(stage)
    present = env.items[stage][:2]
    for item in present:
        world.place(item)
    assert_ok_exit(world.cli([stage], accept=accept_all(stage)))
    assert sorted(env.net.urls()) == sorted(i.url for i in env.items[stage][2:])


@pytest.mark.parametrize("variant", ["same_size_wrong_bytes", "wrong_size"])
def test_present_file_with_wrong_content_is_not_reused(env: Env, world: World, variant: str) -> None:
    stage = "comfyui"
    world.serve(stage)
    target = env.items[stage][0]
    for item in env.items[stage][1:]:
        world.place(item)
    bad = bytes(b ^ 0x55 for b in target.data) if variant == "same_size_wrong_bytes" else target.data[:-7]
    world.place(target, bad)
    assert_ok_exit(world.cli([stage], accept=accept_all(stage)))
    assert target.url in env.net.urls()
    assert world.dest(target).read_bytes() == target.data


def test_reuse_still_requires_acceptance(env: Env, world: World) -> None:
    for item in env.items["comfyui"]:
        world.place(item)
    result = world.cli(["comfyui"])
    assert result.exit_code == 1, result.output
    assert env.net.requests == []


# =========================================================================== 6. interruption


def _interrupt_route(item: Item) -> Callable[[Any], _Resp]:
    half = len(item.data) // 2
    return steps(item.data[:half], KeyboardInterrupt())


def test_keyboard_interrupt_propagates_removes_partial_and_names_file(
    env: Env, world: World, capsys: pytest.CaptureFixture[str]
) -> None:
    stage = "comfyui"
    world.serve(stage)
    victim = pick_item(env, stage, -1)
    env.net.routes[victim.url] = _interrupt_route(victim)
    with pytest.raises(KeyboardInterrupt):
        world.run_direct([stage], accept=accept_all(stage))
    seen = capsys.readouterr()
    assert victim.name in seen.out + seen.err
    assert not world.dest(victim).exists()
    assert world.stray_files([i for i in env.items[stage] if i is not victim]) == set()


def test_keyboard_interrupt_through_cli_is_not_an_ordinary_failure(env: Env, world: World) -> None:
    stage = "comfyui"
    world.serve(stage)
    victim = pick_item(env, stage, 0)
    env.net.routes[victim.url] = _interrupt_route(victim)
    result = world.cli([stage], accept=accept_all(stage))
    assert result.exit_code != 0
    assert "Setup failed" not in result.output
    assert victim.name in result.output
    assert not world.dest(victim).exists()
    assert world.stray_files([i for i in env.items[stage] if i is not victim]) == set()


class _UnlinkFails:
    """Make removal of any non-final file inside the destination roots fail."""

    def __init__(self, env: Env, world: World, stage: str) -> None:
        self.calls = 0
        finals = {str(world.dest(i)).lower() for i in env.items[stage]}
        roots = [str(world.weights).lower(), str(world.comfy).lower()]
        real_unlink, real_remove, real_path_unlink = os.unlink, os.remove, Path.unlink

        def should_fail(path: Any) -> bool:
            text = os.path.abspath(os.fspath(path)).lower()
            return any(text.startswith(r) for r in roots) and text not in finals

        def fail_os(path: Any, *args: Any, **kwargs: Any) -> None:
            if should_fail(path):
                self.calls += 1
                raise PermissionError(13, "simulated: file is locked", os.fspath(path))
            return real_unlink(path, *args, **kwargs)

        def fail_remove(path: Any, *args: Any, **kwargs: Any) -> None:
            if should_fail(path):
                self.calls += 1
                raise PermissionError(13, "simulated: file is locked", os.fspath(path))
            return real_remove(path, *args, **kwargs)

        def fail_path(path_self: Path, *args: Any, **kwargs: Any) -> None:
            if should_fail(path_self):
                self.calls += 1
                raise PermissionError(13, "simulated: file is locked", str(path_self))
            return real_path_unlink(path_self, *args, **kwargs)

        env.monkeypatch.setattr(os, "unlink", fail_os)
        env.monkeypatch.setattr(os, "remove", fail_remove)
        env.monkeypatch.setattr(Path, "unlink", fail_path)


def test_cleanup_failure_under_keyboard_interrupt_keeps_the_interrupt(
    env: Env, world: World, capsys: pytest.CaptureFixture[str]
) -> None:
    stage = "comfyui"
    world.serve(stage)
    victim = pick_item(env, stage, -1)
    env.net.routes[victim.url] = _interrupt_route(victim)
    guard = _UnlinkFails(env, world, stage)
    raised: BaseException | None = None
    try:
        world.run_direct([stage], accept=accept_all(stage))
    except BaseException as exc:  # noqa: BLE001 - the type is the thing under test
        raised = exc
    assert isinstance(raised, KeyboardInterrupt), repr(raised)
    assert guard.calls > 0, "cleanup was never attempted"
    leftovers = world.stray_files([i for i in env.items[stage] if i is not victim])
    assert leftovers, "the simulated unlink failure should leave the partial file"
    seen = capsys.readouterr()
    diagnostic = chain_text(raised) + seen.out + seen.err
    assert all(Path(p).name in diagnostic for p in leftovers), diagnostic


def test_cleanup_failure_under_download_error_keeps_the_download_error(
    env: Env, world: World, capsys: pytest.CaptureFixture[str]
) -> None:
    stage = "comfyui"
    world.serve(stage)
    victim = pick_item(env, stage, 0)
    env.net.routes[victim.url] = _corrupt("flipped", victim)
    guard = _UnlinkFails(env, world, stage)
    raised: BaseException | None = None
    try:
        world.run_direct([stage], accept=accept_all(stage))
    except BaseException as exc:  # noqa: BLE001
        raised = exc
    assert raised is not None
    assert not isinstance(raised, (PermissionError, KeyboardInterrupt)), repr(raised)
    assert guard.calls > 0
    leftovers = world.stray_files([i for i in env.items[stage] if i is not victim])
    assert leftovers
    seen = capsys.readouterr()
    diagnostic = chain_text(raised) + seen.out + seen.err
    assert victim.name in diagnostic
    assert re.search(r"sha|hash|verif", diagnostic, re.I)
    assert all(Path(p).name in diagnostic for p in leftovers), diagnostic


# =========================================================================== 7. free space


@pytest.mark.parametrize("stage", STAGES)
def test_insufficient_free_space_is_refused_before_any_request(env: Env, world: World, stage: str) -> None:
    world.serve(stage)
    env.monkeypatch.setenv("HF_TOKEN", SECRET)
    env.free = sum(item.size for item in env.items[stage]) - 1
    before = world.snapshot()
    result = world.cli([stage], accept=accept_all(stage))
    assert result.exit_code == 1, result.output
    assert re.search(r"space|free|disk", result.output, re.I)
    assert env.net.requests == []
    assert world.snapshot() == before


def test_free_space_requirement_counts_only_files_still_to_download(env: Env, world: World) -> None:
    stage = "comfyui"
    world.serve(stage)
    present, missing = env.items[stage][:2], env.items[stage][2:]
    for item in present:
        world.place(item)
    env.free = sum(i.size for i in missing) + 1000
    assert env.free < sum(i.size for i in env.items[stage])
    assert_ok_exit(world.cli([stage], accept=accept_all(stage)))
    assert sorted(env.net.urls()) == sorted(i.url for i in missing)


# =========================================================================== 8. collisions


def _collision_settings(world: World, kind: str, env: Env) -> tuple[str, list[str], Path]:
    ckpt, enc = (pick_item(env, "stable_audio", 0), pick_item(env, "stable_audio", 1))
    shared = world.base / "shared" / ckpt.name
    if kind == "same":
        world.write_settings(stable_audio={"checkpoint_path": shared, "text_encoder_path": shared})
        return "stable_audio", [ckpt.name], shared
    if kind == "dotdot":
        alias = world.base / "shared" / "sub" / ".." / ckpt.name
        world.write_settings(stable_audio={"checkpoint_path": shared, "text_encoder_path": alias})
        return "stable_audio", [ckpt.name], shared
    if kind == "case":
        other = world.base / "SHARED" / ckpt.name.upper()
        world.write_settings(stable_audio={"checkpoint_path": shared, "text_encoder_path": other})
        return "stable_audio", [ckpt.name], shared
    if kind == "trellis":
        gguf = next(i for i in env.items["trellis"] if i.rel.endswith(".gguf"))
        target = world.dest(gguf)
        world.write_settings(trellis={"rembg_model_path": target})
        return "trellis", [gguf.name], target
    raise AssertionError(kind)


@pytest.mark.parametrize(
    "kind",
    [
        "same",
        "dotdot",
        pytest.param("case", marks=pytest.mark.skipif(sys.platform != "win32", reason="Windows paths are case-insensitive")),
        "trellis",
    ],
)
def test_colliding_destinations_are_refused_before_any_request(env: Env, world: World, kind: str) -> None:
    env.monkeypatch.setenv("HF_TOKEN", SECRET)
    stage, names, _path = _collision_settings(world, kind, env)
    world.serve(stage)
    before = world.snapshot()
    result = world.cli([stage], accept=accept_all(stage))
    assert result.exit_code == 1, result.output
    assert env.net.requests == []
    assert world.snapshot() == before
    assert all(name.lower() in result.output.lower() for name in names), result.output
    assert re.search(r"collid|same|overlap|both", result.output, re.I)


def test_collision_never_overwrites_an_already_verified_file(env: Env, world: World) -> None:
    env.monkeypatch.setenv("HF_TOKEN", SECRET)
    stage, _names, path = _collision_settings(world, "same", env)
    ckpt = pick_item(env, "stable_audio", 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(ckpt.data)
    world.serve(stage)
    result = world.cli([stage], accept=accept_all(stage))
    assert result.exit_code == 1, result.output
    assert path.read_bytes() == ckpt.data
    assert env.net.requests == []


# =========================================================================== 9. token


def _all_headers_text(seen: list[Seen]) -> str:
    return "\n".join(f"{s.url} {s.headers}" for s in seen)


def test_token_sent_only_as_bearer_to_https_huggingface(env: Env, world: World) -> None:
    stage = "stable_audio"
    world.serve(stage)
    env.monkeypatch.setenv("HF_TOKEN", SECRET)
    assert_ok_exit(world.cli([stage], accept=accept_all(stage)))
    assert env.net.requests
    for seen in env.net.requests:
        assert seen.scheme == "https" and seen.host == HF
        assert seen.headers.get("authorization") == f"Bearer {SECRET}"


@pytest.mark.parametrize("stage", ["trellis", "matfuse", "comfyui"])
def test_token_never_goes_to_other_hosts_or_urls(env: Env, world: World, stage: str) -> None:
    world.serve(stage)
    env.monkeypatch.setenv("HF_TOKEN", SECRET)
    assert_ok_exit(world.cli([stage], accept=accept_all(stage)))
    for seen in env.net.requests:
        if seen.host != HF:
            assert "authorization" not in seen.headers, seen.url
        assert SECRET not in seen.url
        for key, value in seen.headers.items():
            if not (key == "authorization" and seen.host == HF and seen.scheme == "https"):
                assert SECRET not in value, (seen.url, key)
    if stage == "trellis":
        assert any(seen.host == "github.com" for seen in env.net.requests)


REDIRECTS = [
    "https://evil.example.com/file.bin",
    "http://huggingface.co/file.bin",
    "https://huggingface.co.evil.example/file.bin",
    "https://huggingface.co@evil.example/file.bin",
    "https://evilhuggingface.co/file.bin",
]


@pytest.mark.parametrize("target", REDIRECTS)
def test_token_is_stripped_when_redirected_off_host(env: Env, world: World, target: str) -> None:
    stage = "stable_audio"
    world.serve(stage)
    victim = pick_item(env, stage, 0)
    env.net.routes[victim.url] = redirect(target)
    env.net.routes[route_key(target)] = body(victim.data)
    env.monkeypatch.setenv("HF_TOKEN", SECRET)
    assert_ok_exit(world.cli([stage], accept=accept_all(stage)))
    first = next(s for s in env.net.requests if route_key(s.url) == victim.url)
    assert first.headers.get("authorization") == f"Bearer {SECRET}"
    redirected = [s for s in env.net.requests if route_key(s.url) == route_key(target)]
    assert redirected, "the redirect should have been followed"
    for seen in redirected:
        assert "authorization" not in seen.headers
        assert SECRET not in _all_headers_text([seen])
    assert world.dest(victim).read_bytes() == victim.data


def test_token_is_never_sent_over_plain_http(env: Env, world: World) -> None:
    stage = "stable_audio"
    insecure = tuple(
        pin.model_copy(update={"source": pin.source.replace("https://", "http://", 1)})
        for pin in profiles.STABLE_AUDIO_PINS
    )
    _swap_everywhere(env.monkeypatch, profiles.STABLE_AUDIO_PINS, insecure)
    env.monkeypatch.setattr(profiles, "STABLE_AUDIO_PINS", insecure)
    for item in env.items[stage]:
        env.net.routes[item.url.replace("https://", "http://", 1)] = body(item.data)
    env.monkeypatch.setenv("HF_TOKEN", SECRET)
    world.cli([stage], accept=accept_all(stage))
    for seen in env.net.requests:
        assert seen.scheme != "https" or "authorization" in seen.headers
        if seen.scheme == "http":
            assert "authorization" not in seen.headers
        assert SECRET not in _all_headers_text([seen])


@pytest.mark.parametrize("code", [401, 403])
def test_gated_http_denial_gives_access_message_and_no_file(env: Env, world: World, code: int) -> None:
    stage = "stable_audio"
    world.serve(stage)
    for item in env.items[stage]:
        env.net.routes[item.url] = status(code)
    env.monkeypatch.setenv("HF_TOKEN", SECRET)
    before_settings = world.settings_path.read_bytes()
    result = world.cli([stage], accept=accept_all(stage))
    assert result.exit_code == 1, result.output
    assert re.search(r"token", result.output, re.I)
    assert re.search(r"access", result.output, re.I)
    assert HF in result.output
    assert SECRET not in result.output
    assert world.tree() == set()
    assert world.settings_path.read_bytes() == before_settings


@pytest.mark.parametrize("token", [None, ""])
def test_missing_token_refuses_stable_audio_without_files(env: Env, world: World, token: str | None) -> None:
    stage = "stable_audio"
    world.serve(stage)
    if token is not None:
        env.monkeypatch.setenv("HF_TOKEN", token)
    result = world.cli([stage], accept=accept_all(stage))
    assert result.exit_code == 1, result.output
    assert re.search(r"token", result.output, re.I)
    assert re.search(r"access", result.output, re.I)
    assert HF in result.output
    assert world.tree() == set()
    assert not any(seen.headers.get("authorization") for seen in env.net.requests)


LEAKY_FAILURES = {
    "urlerror_with_headers": lambda req: urllib.error.URLError(f"cannot connect with {dict(req.header_items())}"),
    "oserror_with_headers": lambda req: OSError(f"socket failed: {req.header_items()}"),
    "runtime_with_token": lambda req: RuntimeError(f"auth {req.get_header('Authorization')}"),
}


@pytest.mark.parametrize("failure", sorted(LEAKY_FAILURES))
def test_token_never_appears_in_output_files_or_exceptions_on_failure(
    env: Env, world: World, failure: str, capsys: pytest.CaptureFixture[str]
) -> None:
    stage = "stable_audio"
    world.serve(stage)
    env.net.routes[pick_item(env, stage, 0).url] = raises(LEAKY_FAILURES[failure])
    env.monkeypatch.setenv("HF_TOKEN", SECRET)
    result = world.cli([stage], accept=accept_all(stage))
    assert result.exit_code == 1, result.output
    assert SECRET not in result.output
    raised: BaseException | None = None
    try:
        world.run_direct([stage], accept=accept_all(stage))
    except BaseException as exc:  # noqa: BLE001
        raised = exc
    assert raised is not None
    assert SECRET not in chain_text(raised)
    seen = capsys.readouterr()
    assert SECRET not in seen.out + seen.err
    assert SECRET not in world.all_text()


def test_token_never_appears_after_successful_install(env: Env, world: World,
                                                      capsys: pytest.CaptureFixture[str]) -> None:
    stage = "stable_audio"
    world.serve(stage)
    env.monkeypatch.setenv("HF_TOKEN", SECRET)
    result = world.cli([stage], accept=accept_all(stage), json_out=True)
    assert_ok_exit(result)
    code, summary, out = world.run_direct([stage], accept=accept_all(stage))
    seen = capsys.readouterr()
    assert SECRET not in result.output
    assert SECRET not in json.dumps(summary, default=str)
    assert SECRET not in "\n".join(out) + seen.out + seen.err
    assert SECRET not in world.all_text()


def test_token_not_shown_in_prompted_summary(env: Env, world: World) -> None:
    stage = "stable_audio"
    world.serve(stage)
    env.monkeypatch.setenv("HF_TOKEN", SECRET)
    result = world.cli(input="install\ny\n", only=[stage])
    assert_ok_exit(result)
    assert SECRET not in result.output
    assert SECRET not in world.all_text()


# =========================================================================== 10. urls


@pytest.mark.parametrize("stage", STAGES)
def test_download_urls_are_resolve_urls_at_the_pinned_revision(env: Env, world: World, stage: str) -> None:
    world.serve(stage)
    env.monkeypatch.setenv("HF_TOKEN", SECRET)
    assert_ok_exit(world.cli([stage], accept=accept_all(stage)))
    requested = sorted(route_key(url) for url in env.net.urls())
    assert requested == sorted(route_key(derive_url(item.source)) for item in env.items[stage])
    assert not any("/blob/" in url for url in requested)
    for item in env.items[stage]:
        if "/blob/" in item.source:
            revision = item.source.split("/blob/", 1)[1].split("/", 1)[0]
            assert f"/resolve/{revision}/" in item.url


# =========================================================================== 11. settings after install

RUNTIME_RESERVATIONS: dict[str, dict[str, Any]] = {
    "stable_audio": {"required_vram_gb": 6.0, "required_ram_gb": 12.0, "required_disk_gb": 20.0},
    "trellis": {
        "required_vram_gb": {"clutter": 9.0, "standard": 10.0, "hero": 11.0},
        "required_ram_gb": {"clutter": 5.0, "standard": 6.0, "hero": 7.0},
        "required_disk_gb": {"clutter": 1.0, "standard": 1.0, "hero": 1.0},
    },
    "matfuse": {"required_vram_gb": 5.5, "required_ram_gb": 6.5, "required_disk_gb": 0.5},
}


def _recorded_paths_ok(world: World, env: Env, stage: str, settings: Settings) -> None:
    items = env.items[stage]
    if stage == "comfyui":
        assert settings.image_models.weights_dir.resolve() == world.weights.resolve()
    elif stage == "stable_audio":
        ckpt, enc = (next(i for i in items if i.rel.startswith(d)) for d in ("checkpoints", "text_encoders"))
        assert settings.stable_audio.checkpoint_path.resolve() == world.dest(ckpt).resolve()
        assert settings.stable_audio.text_encoder_path.resolve() == world.dest(enc).resolve()
    elif stage == "trellis":
        bria = next(i for i in items if i.rel == ORIG["TRELLIS_BRIA_PIN"].path)
        assert settings.trellis.rembg_model_path.resolve() == world.dest(bria).resolve()
        assert settings.trellis.comfyui_root.resolve() == world.comfy.resolve()
    elif stage == "matfuse":
        assert settings.matfuse.model_dir.resolve() == world.roots["matfuse_model"].resolve()
        assert settings.matfuse.clip_dir.resolve() == world.roots["matfuse_clip"].resolve()


def _reservations_of(settings: Settings, stage: str) -> tuple[Any, Any, Any]:
    section = getattr(settings, stage)
    return section.required_vram_gb, section.required_ram_gb, section.required_disk_gb


@pytest.mark.parametrize("stage", STAGES)
def test_install_without_optin_records_paths_and_invents_no_reservations(
    env: Env, world: World, stage: str
) -> None:
    world.serve(stage)
    env.monkeypatch.setenv("HF_TOKEN", SECRET)
    result = world.cli([stage], accept=accept_all(stage))
    assert result.exit_code in (0, 3), result.output
    settings = world.settings()
    _recorded_paths_ok(world, env, stage, settings)
    if stage != "comfyui":
        assert _reservations_of(settings, stage) == (None, None, None)
        assert getattr(settings, stage).enabled is False
    row = stage_row(settings, stage, env.repo)
    assert row["status"] != "ready"
    if stage == "comfyui":
        assert row["status"] in {"missing", "misconfigured"}
    assert re.search(r"runtime", row["reason"] + " " + row["next_step"], re.I), row


@pytest.mark.parametrize("stage", ["stable_audio", "trellis", "matfuse"])
def test_install_with_preconfigured_reservations_and_missing_runtime_still_records_weights(
    env: Env, world: World, stage: str
) -> None:
    """Fix round 1, finding 2: the validator must not fail setup after the downloads."""
    world.write_settings(**{stage: dict(RUNTIME_RESERVATIONS[stage])})
    world.serve(stage)
    env.monkeypatch.setenv("HF_TOKEN", SECRET)
    result = world.cli([stage], accept=accept_all(stage))
    assert result.exit_code in (0, 3), result.output
    for item in env.items[stage]:
        assert world.dest(item).read_bytes() == item.data
    settings = world.settings()
    _recorded_paths_ok(world, env, stage, settings)
    assert _reservations_of(settings, stage) == tuple(RUNTIME_RESERVATIONS[stage].values())
    row = stage_row(settings, stage, env.repo)
    assert row["status"] != "ready"
    assert re.search(r"runtime", row["reason"] + " " + row["next_step"], re.I), row


def test_matfuse_with_reservations_but_no_python_exe_records_weights(env: Env, world: World) -> None:
    world.write_settings(matfuse=dict(RUNTIME_RESERVATIONS["matfuse"]))
    assert world.settings().matfuse.python_exe is None
    world.serve("matfuse")
    result = world.cli(["matfuse"], accept=accept_all("matfuse"))
    assert result.exit_code in (0, 3), result.output
    settings = world.settings()
    assert settings.matfuse.model_dir is not None and settings.matfuse.clip_dir is not None
    assert settings.matfuse.python_exe is None
    row = stage_row(settings, "matfuse", env.repo)
    assert row["status"] != "ready"
    assert re.search(r"python|runtime", row["reason"] + row["next_step"], re.I)


@pytest.mark.parametrize("stage", ["trellis", "matfuse"])
def test_accept_reference_reservations_applies_to_install(env: Env, world: World, stage: str) -> None:
    """Fix round 1, finding 3."""
    world.serve(stage)
    result = world.cli([stage], accept=accept_all(stage), extra=["--accept-reference-reservations", stage])
    assert result.exit_code in (0, 3), result.output
    settings = world.settings()
    _recorded_paths_ok(world, env, stage, settings)
    assert all(value is not None for value in _reservations_of(settings, stage))
    row = stage_row(settings, stage, env.repo)
    assert row["status"] != "ready"
    assert re.search(r"runtime|python", row["reason"] + row["next_step"], re.I)


@pytest.mark.parametrize("stage", ["trellis", "matfuse"])
def test_accept_reference_reservations_in_answers_file_applies_to_install(
    env: Env, world: World, stage: str
) -> None:
    world.serve(stage)
    answers = world.base / "answers.json"
    answers.write_text(json.dumps({
        "stages": {stage: "install"},
        "accept_licences": accept_all(stage),
        "accept_reference_reservations": [stage],
    }), encoding="utf-8")
    args = world._args([], accept=[], only=[stage], interactive=False, extra=[], answers=answers, json_out=False)
    result = CliRunner().invoke(cli.app, args)
    assert result.exit_code in (0, 3), result.output
    assert all(value is not None for value in _reservations_of(world.settings(), stage))


def test_reference_reservations_do_not_overwrite_explicit_values(env: Env, world: World) -> None:
    world.write_settings(matfuse={"required_vram_gb": 9.5})
    world.serve("matfuse")
    result = world.cli(["matfuse"], accept=accept_all("matfuse"),
                       extra=["--accept-reference-reservations", "matfuse"])
    assert result.exit_code in (0, 3), result.output
    assert world.settings().matfuse.required_vram_gb == 9.5


@pytest.mark.parametrize(("stage", "reply", "filled"), [
    ("trellis", "y", True), ("trellis", "n", False),
    ("matfuse", "y", True), ("matfuse", "n", False),
])
def test_interactive_install_asks_for_reservation_confirmation(
    env: Env, world: World, stage: str, reply: str, filled: bool
) -> None:
    world.serve(stage)
    result = world.cli(input=f"install\ny\n{reply}\n", only=[stage])
    assert result.exit_code in (0, 3), result.output
    settings = world.settings()
    _recorded_paths_ok(world, env, stage, settings)
    values = _reservations_of(settings, stage)
    assert all(v is not None for v in values) if filled else values == (None, None, None)


def test_install_is_idempotent_and_second_run_downloads_nothing(env: Env, world: World) -> None:
    world.serve("matfuse")
    assert_ok_exit(world.cli(["matfuse"], accept=accept_all("matfuse")))
    first = world.settings().model_dump(mode="json")
    env.net.requests.clear()
    assert_ok_exit(world.cli(["matfuse"], accept=accept_all("matfuse")))
    assert env.net.requests == []
    assert world.settings().model_dump(mode="json") == first


def test_explicit_stable_audio_paths_are_honoured(env: Env, world: World) -> None:
    ckpt, enc = pick_item(env, "stable_audio", 0), pick_item(env, "stable_audio", 1)
    ckpt_path = world.base / "elsewhere" / "a" / ckpt.name
    enc_path = world.base / "elsewhere" / "b" / enc.name
    world.write_settings(stable_audio={"checkpoint_path": ckpt_path, "text_encoder_path": enc_path})
    world.serve("stable_audio")
    env.monkeypatch.setenv("HF_TOKEN", SECRET)
    assert_ok_exit(world.cli(["stable_audio"], accept=accept_all("stable_audio")))
    assert ckpt_path.read_bytes() == ckpt.data
    assert enc_path.read_bytes() == enc.data
    settings = world.settings()
    assert settings.stable_audio.checkpoint_path.resolve() == ckpt_path.resolve()
    assert settings.stable_audio.text_encoder_path.resolve() == enc_path.resolve()


# =========================================================================== 12. setup_status


def test_setup_status_marks_exactly_the_four_stages_installable_and_never_downloads(
    env: Env, world: World
) -> None:
    for stage in STAGES:
        world.serve(stage)
    env.monkeypatch.setenv("HF_TOKEN", SECRET)
    before = world.tree()
    status = setup_mod.get_setup_status(world.settings(), repo_root=env.repo)
    rows = {row["stage"]: row for row in status["stages"]}
    assert {s for s, row in rows.items() if row["installable"] is True} == set(STAGES)
    assert all(row["installable"] is False for s, row in rows.items() if s not in STAGES)
    assert env.net.requests == []
    assert world.tree() == before


@pytest.mark.parametrize("stage", ["stable_audio", "trellis", "matfuse"])
def test_setup_status_points_unconfigured_weight_stages_at_setup(env: Env, world: World, stage: str) -> None:
    row = stage_row(world.settings(), stage, env.repo)
    assert row["installable"] is True
    text = (row["reason"] + " " + row["next_step"]).lower()
    assert "shotwright setup" in text and "install" in text


def test_setup_status_says_setup_can_install_missing_image_weights(env: Env, world: World) -> None:
    exe = world.comfy / "python_embeded" / "python.exe"
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"")
    row = stage_row(world.settings(), "comfyui", env.repo)
    assert row["status"] != "ready"
    text = (row["reason"] + " " + row["next_step"]).lower()
    assert "shotwright setup" in text and "install" in text
    assert env.net.requests == []
