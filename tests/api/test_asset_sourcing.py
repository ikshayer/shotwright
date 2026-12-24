"""HTTP/CLI/manifest conformance for provider sourcing; only HTTP is faked."""

from __future__ import annotations

import hashlib
import importlib
import io
import json
import struct
from pathlib import Path
from typing import ClassVar
from urllib.parse import urlparse

from click.testing import CliRunner
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from orchestrator.domain.entities import Asset, AssetPlacement, Project
from orchestrator.platform.containment import ProjectRoot
from orchestrator.store.json_store import ProjectStore

from .conftest import TOKEN, TOKEN_HEADER, operations
from .test_parity import _cli


def _authed_get(client, *args, **kwargs):
    """Provider reads call out to providers, so they need the loopback token (A3)."""
    return client.get(*args, headers={TOKEN_HEADER: TOKEN}, **kwargs)


class FakeHTTP:
    """Small deterministic Poly Haven fixture; no sockets or external tools."""

    def __init__(self, settings):
        self.calls: list[tuple[str, bool]] = []
        type(self).instances.append(self)

    instances: ClassVar[list[FakeHTTP]] = []

    def get_json(self, url: str, *, authenticated: bool = False):
        self.calls.append((url, authenticated))
        path = urlparse(url).path
        if path == "/search":
            return {"results": [{"slug": "chair-safe", "score": 1.0}]}
        if path == "/taxonomy/textures":
            return {"categories": [{
                "id": "98e4a9f0-9b68-4d81-b0f9-4f60f36fce31",
                "name": "Wood",
                "children": [],
            }]}
        if path.startswith("/info/"):
            return {
                "name": "Chair <script>", "type": 1,
                "authors": {"Fixture Artist": "https://polyhaven.com"},
                "thumbnail_url": "https://cdn.polyhaven.com/thumb.png",
            }
        if path.startswith("/files/"):
            return {
                map_name: {
                    "1k": {
                        "png": {
                            "url": f"https://dl.polyhaven.org/files/{map_name}.png",
                            "size": len(_PNG), "md5": hashlib.md5(_PNG).hexdigest(),
                        },
                    },
                }
                for map_name in ("Diffuse", "nor_gl", "Roughness")
            }
        raise AssertionError(f"unexpected fake metadata request: {url}")

    def get_bytes(self, url: str, *, max_bytes: int, authenticated: bool = False):
        self.calls.append((url, authenticated))
        return _PNG


class FakePolyHavenModelHTTP:
    """Poly Haven glTF model fixture with cheap native bounds in accessor metadata."""

    def __init__(self, _settings):
        vertices = (
            (-0.5, 0.0, -0.75), (0.5, 0.0, -0.75), (0.5, 2.0, 0.75),
            (-0.5, 0.0, -0.75), (0.5, 2.0, 0.75), (-0.5, 2.0, 0.75),
        )
        self.geometry = b"".join(struct.pack("<3f", *vertex) for vertex in vertices)
        self.gltf = json.dumps({
            "asset": {"version": "2.0", "generator": "S1 model geometry fixture"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [{"mesh": 0}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
            "buffers": [{"uri": "geometry.bin", "byteLength": len(self.geometry)}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(self.geometry)}],
            "accessors": [{
                "bufferView": 0,
                "componentType": 5126,
                "count": len(vertices),
                "type": "VEC3",
                "min": [-0.5, 0.0, -0.75],
                "max": [0.5, 2.0, 0.75],
            }],
        }, separators=(",", ":")).encode("utf-8")
        geometry_descriptor = self._descriptor(
            "https://dl.polyhaven.org/files/model-geometry.bin", self.geometry,
        )
        self.files = {
            "gltf": {
                "1k": {
                    "gltf": self._descriptor(
                        "https://dl.polyhaven.org/files/model.gltf", self.gltf,
                        include={"geometry.bin": geometry_descriptor},
                    ),
                },
            },
        }
        self.binary = {
            "https://dl.polyhaven.org/files/model.gltf": self.gltf,
            "https://dl.polyhaven.org/files/model-geometry.bin": self.geometry,
        }

    @staticmethod
    def _descriptor(url: str, data: bytes, *, include: dict | None = None) -> dict:
        descriptor = {
            "url": url,
            "size": len(data),
            "md5": hashlib.md5(data).hexdigest(),
        }
        if include is not None:
            descriptor["include"] = include
        return descriptor

    def get_json(self, url: str, *, authenticated: bool = False):
        del authenticated
        path = urlparse(url).path
        if path == "/info/model-with-bounds":
            return {
                "name": "Model with known dimensions", "type": 2,
                "authors": {"Fixture Artist": "https://polyhaven.com"},
            }
        if path == "/files/model-with-bounds":
            return self.files
        raise AssertionError(f"unexpected model metadata request: {url}")

    def get_bytes(self, url: str, *, max_bytes: int, authenticated: bool = False):
        del authenticated
        payload = self.binary[url]
        assert len(payload) <= max_bytes
        return payload


_png_buffer = io.BytesIO()
Image.new("RGB", (1, 1), (20, 30, 40)).save(_png_buffer, format="PNG")
_PNG = _png_buffer.getvalue()


def _op(app: FastAPI, name: str):
    return next(item for item in operations(app) if item.name == name)


def _seed_project(root: Path, project_id: str = "p1") -> ProjectStore:
    parent = ProjectRoot(root)
    parent.make_dir(project_id)
    store = ProjectStore(ProjectRoot(parent.resolve(project_id)))
    store.save(Project(project_id=project_id, title="Provider tests", output_profile="dvr-2005"), expected_version=0)
    return store


def _fake_http(monkeypatch):
    module = importlib.import_module("orchestrator.adapters.assets.http")
    FakeHTTP.instances.clear()
    fake = FakeHTTP
    monkeypatch.setattr(module, "AssetHTTP", fake)
    service = importlib.import_module("orchestrator.service.sourcing")
    monkeypatch.setattr(service, "AssetHTTP", fake)
    return fake


def test_asset_search_uses_query_fields_and_returns_typed_results(app: FastAPI, client: TestClient, monkeypatch):
    _seed_project(app.state.settings.project_root)
    fake_type = _fake_http(monkeypatch)
    op = _op(app, "search_assets")
    response = _authed_get(client,
        op.path.replace("{project_id}", "p1"),
        params={"provider": "polyhaven", "q": "chair", "asset_type": "texture", "limit": 5, "page": 1},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["provider"] == "polyhaven"
    assert body["results"][0]["source_asset_id"] == "chair-safe"
    assert body["credit"] == "Assets from Poly Haven"
    assert fake_type


def test_asset_browser_escapes_remote_html_and_shows_provider_credit(app: FastAPI, client: TestClient, monkeypatch):
    _seed_project(app.state.settings.project_root)
    _fake_http(monkeypatch)
    browser = _op(app, "asset_browser")
    response = _authed_get(client,
        browser.path.replace("{project_id}", "p1"),
        params={"provider": "polyhaven", "q": "chair", "asset_type": "texture", "limit": 5, "page": 1},
    )
    assert response.status_code == 200, response.text
    assert "text/html" in response.headers["content-type"]
    assert "Assets from Poly Haven" in response.text
    assert "Chair &lt;script&gt;" in response.text
    assert "Chair <script>" not in response.text
    assert "<script>" not in response.text


def test_browser_empty_sketchfab_view_still_shows_saved_credit_and_polyhaven_form_credit(app: FastAPI, client: TestClient, monkeypatch):
    store = _seed_project(app.state.settings.project_root)
    store.save(Asset(
        asset_id="saved-credit", type="texture", generated=False,
        source_url="https://polyhaven.com/a/saved-credit", provider="polyhaven",
        license="CC0-1.0", attribution="Saved Artist â€” Poly Haven",
        attribution_surface_required=True,
    ), expected_version=0)
    fake_type = _fake_http(monkeypatch)
    browser = _op(app, "asset_browser")
    response = _authed_get(client,
        browser.path.replace("{project_id}", "p1"),
        params={"provider": "sketchfab", "asset_type": "model", "limit": 5, "page": 1},
    )
    assert response.status_code == 200, response.text
    assert "Saved Artist â€” Poly Haven" in response.text
    assert "Assets from Poly Haven" in response.text
    assert fake_type.instances == []


def test_acquire_is_token_protected_before_body_parse_or_provider_io(app: FastAPI, client: TestClient, monkeypatch):
    _seed_project(app.state.settings.project_root)
    fake_type = _fake_http(monkeypatch)
    route = _op(app, "acquire_asset")
    response = client.post(route.path.replace("{project_id}", "p1"), content=b"not-json")
    assert response.status_code == 401, response.text
    assert fake_type.instances == []


def test_acquire_requires_expected_version_before_provider_io(app: FastAPI, client: TestClient, monkeypatch):
    _seed_project(app.state.settings.project_root)
    fake_type = _fake_http(monkeypatch)
    route = _op(app, "acquire_asset")
    response = client.post(
        route.path.replace("{project_id}", "p1"), headers={TOKEN_HEADER: TOKEN},
        json={"provider": "polyhaven", "source_asset_id": "chair-safe", "asset_type": "texture"},
    )
    assert response.status_code == 422, response.text
    assert fake_type.instances == []


def test_acquire_registers_provider_rights_and_credit_in_project_store(app: FastAPI, client: TestClient, monkeypatch):
    store = _seed_project(app.state.settings.project_root)
    _fake_http(monkeypatch)
    route = _op(app, "acquire_asset")
    response = client.post(
        route.path.replace("{project_id}", "p1"), headers={TOKEN_HEADER: TOKEN},
        json={"provider": "polyhaven", "source_asset_id": "chair-safe", "asset_id": "chair-texture",
              "asset_type": "texture", "resolution": "1k", "map": "Diffuse", "format": "png",
              "expected_version": 0},
    )
    assert response.status_code == 200, response.text
    registered = Asset.model_validate(response.json())
    reopened = store.load(Asset, "chair-texture")
    assert registered.model_dump(mode="json") == reopened.model_dump(mode="json")
    assert reopened.generated is False
    assert reopened.provider == "polyhaven"
    assert reopened.license == "CC0-1.0"
    assert "Fixture Artist" in reopened.attribution
    assert "polyhaven.com/a/chair-safe" in reopened.source_url
    assert reopened.file_path.startswith("assets/textures/"), reopened.file_path


def test_invalid_texture_map_lists_provider_available_names(
    app: FastAPI, client: TestClient, monkeypatch,
):
    store = _seed_project(app.state.settings.project_root)
    _fake_http(monkeypatch)
    route = _op(app, "acquire_asset")

    response = client.post(
        route.path.replace("{project_id}", "p1"), headers={TOKEN_HEADER: TOKEN},
        json={"provider": "polyhaven", "source_asset_id": "chair-safe", "asset_id": "bad-map",
              "asset_type": "texture", "resolution": "1k", "map": "not_a_map",
              "format": "png", "expected_version": 0},
    )

    assert response.status_code not in {200, 202}, response.text
    message = response.text.casefold()
    for map_name in ("diffuse", "nor_gl", "roughness"):
        assert map_name in message, f"invalid-map error omitted {map_name!r}: {response.text}"
    from orchestrator.store.json_store import RecordNotFound

    try:
        store.load(Asset, "bad-map")
    except RecordNotFound:
        pass
    else:
        raise AssertionError("a request with an invalid provider map registered an Asset")


def test_all_maps_acquires_one_texture_asset_per_provider_map_in_one_call(
    app: FastAPI, client: TestClient, monkeypatch,
):
    store = _seed_project(app.state.settings.project_root)
    fake_type = _fake_http(monkeypatch)
    route = _op(app, "acquire_asset")

    response = client.post(
        route.path.replace("{project_id}", "p1"), headers={TOKEN_HEADER: TOKEN},
        json={"provider": "polyhaven", "source_asset_id": "chair-safe",
              "asset_type": "texture", "resolution": "1k", "all_maps": True,
              "format": "png", "expected_version": 0},
    )

    assert response.status_code == 200, response.text
    rows = response.json()["assets"]
    assets = [Asset.model_validate(row) for row in rows]
    assert len(assets) == 3
    assert len({asset.asset_id for asset in assets}) == 3
    assert all(asset.type == "texture" for asset in assets)
    assert all(asset.file_path and asset.file_path.startswith("assets/textures/") for asset in assets)
    assert all(store.load(Asset, asset.asset_id).model_dump(mode="json") == asset.model_dump(mode="json")
               for asset in assets)
    downloaded = {
        url.rsplit("/", 1)[-1]
        for url, _authenticated in fake_type.instances[-1].calls
        if url.startswith("https://dl.polyhaven.org/files/")
    }
    assert downloaded == {"Diffuse.png", "nor_gl.png", "Roughness.png"}


def test_model_acquisition_returns_measured_native_glb_bounds_and_up_axis(
    app: FastAPI, client: TestClient, monkeypatch,
):
    store = _seed_project(app.state.settings.project_root)
    http_module = importlib.import_module("orchestrator.adapters.assets.http")
    service = importlib.import_module("orchestrator.service.sourcing")
    monkeypatch.setattr(http_module, "AssetHTTP", FakePolyHavenModelHTTP)
    monkeypatch.setattr(service, "AssetHTTP", FakePolyHavenModelHTTP)
    route = _op(app, "acquire_asset")

    response = client.post(
        route.path.replace("{project_id}", "p1"), headers={TOKEN_HEADER: TOKEN},
        json={"provider": "polyhaven", "source_asset_id": "model-with-bounds",
              "asset_id": "measured-model", "asset_type": "model", "resolution": "1k",
              "expected_version": 0},
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert "model_geometry" in body
    assert "measurement_note" in body
    acquired = Asset.model_validate({key: value for key, value in body.items() if key != "measurement_note"})
    reopened = store.load(Asset, "measured-model")
    assert acquired.model_frame is None
    geometry = acquired.model_geometry
    assert geometry is not None, "acquired GLB accessor bounds should be returned with the Asset"
    assert geometry.bounds_min_m == (-0.5, -0.75, 0.0)
    assert geometry.bounds_max_m == (0.5, 0.75, 2.0)
    assert geometry.dimensions_m == (1.0, 1.5, 2.0)
    assert geometry.up_axis == "+Z", "glTF +Y up should be reported as Shotwright +Z up"
    assert geometry.front_axis is None, "native bounds do not establish semantic front"
    assert reopened.model_geometry == geometry
    assert acquired.file_path.startswith("assets/models/measured-model/")


def test_acquire_asset_description_names_poly_haven_maps_formats_and_texture_sets(
    app: FastAPI,
):
    from orchestrator.api import OPERATIONS

    description = next(op for op in OPERATIONS if op.name == "acquire_asset").summary.casefold()
    for cue in (
        "diffuse", "nor_gl", "roughness", "hdri", "jpg", "png", "hdr", "exr", "all_maps",
    ):
        assert cue in description, f"acquire_asset description omitted provider option {cue!r}"


def test_asset_placement_docs_explain_native_dimensions_and_fit_modes():
    placement = " ".join((AssetPlacement.__doc__ or "", str(
        AssetPlacement.model_fields["fit_mode"].description or "",
    ))).casefold()
    scene_path = Path(__file__).resolve().parents[2] / "orchestrator" / "api" / "mcp_resources" / "scene_realism.md"
    scene = scene_path.read_text(encoding="utf-8").casefold()
    for cue in (
        "exact", "contain", "native scale", "dimensions_m", "real-world",
        "up axis", "front axis",
    ):
        assert cue in placement or cue in scene, (
            f"placement guidance omitted native model/fit detail {cue!r}"
        )
    assert "real-world" in scene or "real world" in scene, (
        "scene guidance should recommend native scale for real-world-sized downloads"
    )


def test_asset_operations_appear_in_manifest_and_cli(app: FastAPI):
    names = {o.name for o in operations(app)}
    assert {"search_assets", "acquire_asset", "asset_browser"} <= names
    manifest_module = importlib.import_module("orchestrator.api.manifest")
    manifest = manifest_module.build_manifest(app)
    tools = manifest["tools"] if isinstance(manifest, dict) else manifest
    published = {str(item["name"]).replace("-", "_") for item in tools}
    assert {"search_assets", "acquire_asset", "asset_browser"} <= published


def test_asset_search_cli_uses_typed_data_transport(app: FastAPI, tmp_path: Path, monkeypatch):
    _seed_project(app.state.settings.project_root)
    _seed_project(tmp_path, "p1")
    _fake_http(monkeypatch)
    result = CliRunner().invoke(
        _cli(),
        ["--project-root", str(tmp_path), "search-assets", "--project-id", "p1",
         "--data", json.dumps({"provider": "polyhaven", "q": "chair", "asset_type": "model", "limit": 5, "page": 1}), "--json"],
    )
    assert result.exit_code == 0, result.stderr or result.output
    payload = json.loads(result.stdout)
    assert payload["provider"] == "polyhaven"
    assert payload["credit"] == "Assets from Poly Haven"
