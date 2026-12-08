import errno
import os
import subprocess
import sys
from pathlib import Path

import pytest

from orchestrator.platform.containment import (
    ContainmentError,
    ProjectRoot,
    UploadLimits,
    UploadRejected,
    find_symlink_or_junction_component,
    is_symlink_or_junction,
    sanitize_filename,
    validate_upload,
)

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64
JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 64
WEBP = b"RIFF\x00\x00\x00\x00WEBP" + b"\x00" * 64
MP4 = b"\x00\x00\x00\x18ftypisom" + b"\x00" * 64
MOV = b"\x00\x00\x00\x14ftypqt  " + b"\x00" * 64
WEBM = b"\x1a\x45\xdf\xa3" + b"\x42\x82\x84webm" + b"\x00" * 64
MKV = b"\x1a\x45\xdf\xa3" + b"\x42\x82\x88matroska" + b"\x00" * 64


@pytest.fixture
def root(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    return ProjectRoot(project)


def test_plain_nested_write_lands_inside_root(root):
    written = root.write_text("shots/s01/notes.txt", "hi")
    assert written.read_text() == "hi"
    assert os.path.commonpath([root.path, written]) == str(root.path)


@pytest.mark.parametrize(
    "bad",
    [
        "../escape.txt",
        "a/../../escape.txt",
        "a\\..\\..\\escape.txt",
        "/etc/passwd",
        "\\Windows\\system32",
        "\\\\server\\share\\x",
        "//server/share/x",
        "C:\\Windows\\x",
        "C:x",
        "C:",
        "",
        "   ",
        ".",
        "./",
        "a\x00b",
        "CON",
        "nul.txt",
        "dir/COM1",
        "dir/lpt3.log",
        "aux.tar.gz",
        "file.txt:stream",
        "trailing.",
        "trailing ",
        "PROGRA~1/x",
        'bad"name',
        "bad|name",
    ],
)
def test_rejects_hostile_paths(root, bad):
    with pytest.raises(ContainmentError):
        root.resolve(bad)


def test_rejected_path_writes_nothing(root, tmp_path):
    with pytest.raises(ContainmentError):
        root.write_bytes("../outside.bin", b"x")
    assert not (tmp_path / "outside.bin").exists()


def test_non_string_rejected(root):
    with pytest.raises(ContainmentError):
        root.resolve(None)  # type: ignore[arg-type]


def test_error_names_path_and_fix(root):
    with pytest.raises(ContainmentError) as caught:
        root.resolve("../x")
    assert caught.value.path == "../x"
    assert "traversal" in str(caught.value)


def _symlink_or_skip(link, target):
    """Symlink, or an NTFS junction (needs no privilege) when symlinks are denied."""
    try:
        os.symlink(target, link, target_is_directory=True)
        return
    except (OSError, NotImplementedError) as error:
        if sys.platform != "win32":
            pytest.skip(f"symlinks unavailable here: {error}")
    result = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], capture_output=True, check=False)
    if result.returncode != 0:
        pytest.skip("neither symlink nor junction could be created")


def test_symlink_escaping_root_is_rejected(root, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    _symlink_or_skip(root.path / "link", outside)
    with pytest.raises(ContainmentError, match="outside the project root"):
        root.write_bytes("link/evil.bin", b"x")
    assert not (outside / "evil.bin").exists()


def test_symlink_staying_inside_root_is_allowed(root):
    (root.path / "real").mkdir()
    _symlink_or_skip(root.path / "alias", root.path / "real")
    written = root.write_bytes("alias/ok.bin", b"x")
    assert written.parent == (root.path / "real")


@pytest.mark.skipif(sys.platform != "win32", reason="Windows case-insensitivity")
def test_case_variant_of_root_is_still_inside_on_windows(tmp_path):
    project = tmp_path / "Project"
    project.mkdir()
    root = ProjectRoot(str(project).swapcase())
    assert root.resolve("a.txt").name == "a.txt"


@pytest.mark.skipif(sys.platform != "win32", reason="Windows extended-length paths")
def test_extended_length_prefix_from_a_racing_resolve_is_still_contained(root, monkeypatch):
    # CPython's realpath can return the \\?\ form while another process creates a
    # directory on the path. It names the same file and must not be refused.
    real_resolve = type(root.path).resolve

    def racing_resolve(self, strict=False):
        return type(self)("\\\\?\\" + str(real_resolve(self, strict=strict)))

    monkeypatch.setattr(type(root.path), "resolve", racing_resolve)
    resolved = root.resolve("state/jobs")
    assert str(resolved) == str(root.path / "state" / "jobs")


@pytest.mark.skipif(sys.platform != "win32", reason="Windows extended-length paths")
def test_root_given_in_extended_length_form_still_contains_its_children(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    root = ProjectRoot("\\\\?\\" + str(project))
    assert str(root.path) == str(project.resolve())
    assert root.resolve("state/jobs") == project.resolve() / "state" / "jobs"


@pytest.mark.skipif(sys.platform != "win32", reason="Windows extended-length paths")
def test_extended_length_prefix_does_not_admit_an_outside_path(root, tmp_path, monkeypatch):
    outside = tmp_path / "outside"

    def escaping_resolve(self, strict=False):
        return type(self)("\\\\?\\" + str(outside))

    monkeypatch.setattr(type(root.path), "resolve", escaping_resolve)
    with pytest.raises(ContainmentError, match="outside the project root"):
        root.resolve("state/jobs")


def test_root_must_exist(tmp_path):
    with pytest.raises(ContainmentError, match="create it first"):
        ProjectRoot(tmp_path / "missing")


def test_write_with_hands_writer_a_contained_path(root):
    seen = []
    root.write_with("out/clip.mp4", lambda p: seen.append(p) or p.write_bytes(b"x"))
    assert seen[0] == root.path / "out" / "clip.mp4"


def test_make_dir(root):
    assert root.make_dir("a/b").is_dir()
    with pytest.raises(ContainmentError):
        root.make_dir("../c")


# --- filenames -----------------------------------------------------------------------

@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("../../evil.png", "evil.png"),
        ("C:\\temp\\pic.png", "pic.png"),
        ("we?ird*name.png", "we_ird_name.png"),
        ("pic.png.", "pic.png"),
    ],
)
def test_sanitize_filename(raw, expected):
    assert sanitize_filename(raw) == expected


@pytest.mark.parametrize("raw", ["", "..", "///", "CON.png", "???", "nul"])
def test_sanitize_filename_rejects_unusable(raw):
    with pytest.raises(UploadRejected):
        sanitize_filename(raw)


# --- uploads -------------------------------------------------------------------------

LIMITS = UploadLimits()


@pytest.mark.parametrize(
    ("name", "head", "kind"),
    [
        ("a.png", PNG, "image"),
        ("a.JPG", JPEG, "image"),
        ("a.jpeg", JPEG, "image"),
        ("a.webp", WEBP, "image"),
        ("a.mp4", MP4, "video"),
        ("a.mov", MOV, "video"),
        ("a.webm", WEBM, "video"),
    ],
)
def test_valid_uploads(name, head, kind):
    assert validate_upload(name, head, 1000, LIMITS).kind == kind


@pytest.mark.parametrize(
    ("name", "head"),
    [
        ("a.png", JPEG),
        ("a.jpg", PNG),
        ("a.png", b"MZ\x90\x00" + b"\x00" * 60),
        ("a.mp4", PNG),
        ("a.mp4", MOV),
        ("a.webm", MKV),
        ("a.webp", PNG),
        ("a.png", b""),
    ],
)
def test_magic_bytes_must_agree_with_extension(name, head):
    with pytest.raises(UploadRejected, match="must agree"):
        validate_upload(name, head, 1000, LIMITS)


@pytest.mark.parametrize("name", ["a.exe", "a.svg", "a", "a.png.exe"])
def test_unlisted_extension_rejected(name):
    with pytest.raises(UploadRejected, match="not accepted"):
        validate_upload(name, PNG, 1000, LIMITS)


def test_oversize_image_reports_limit_and_observed():
    with pytest.raises(UploadRejected) as caught:
        validate_upload("a.png", PNG, LIMITS.max_image_bytes + 1, LIMITS)
    assert caught.value.limit_name == "max_image_bytes"
    assert caught.value.limit == LIMITS.max_image_bytes
    assert caught.value.observed == LIMITS.max_image_bytes + 1


def test_oversize_video_and_boundary_accepted():
    validate_upload("a.mp4", MP4, LIMITS.max_video_bytes, LIMITS)
    with pytest.raises(UploadRejected) as caught:
        validate_upload("a.mp4", MP4, LIMITS.max_video_bytes + 1, LIMITS)
    assert caught.value.limit_name == "max_video_bytes"


def test_pixel_and_duration_caps_when_observed():
    with pytest.raises(UploadRejected) as pixels:
        validate_upload("a.png", PNG, 10, LIMITS, image_long_edge_px=9000)
    assert (pixels.value.limit, pixels.value.observed) == (8192, 9000)
    with pytest.raises(UploadRejected) as seconds:
        validate_upload("a.mp4", MP4, 10, LIMITS, duration_seconds=121.5)
    assert (seconds.value.limit, seconds.value.observed) == (120.0, 121.5)


def test_custom_limits_apply():
    tight = UploadLimits(max_image_bytes=10)
    with pytest.raises(UploadRejected):
        validate_upload("a.png", PNG, 11, tight)


def test_upload_filename_is_sanitized():
    assert validate_upload("../../x.png", PNG, 1, LIMITS).safe_filename == "x.png"


def test_find_symlink_or_junction_component_rejects_reserved_device_name(tmp_path):
    with pytest.raises(ContainmentError, match="reserved Windows device name"):
        find_symlink_or_junction_component(tmp_path, "nested/AUX.bin")


@pytest.mark.skipif(sys.platform != "win32", reason="Windows NTFS junction reparse tags")
def test_find_symlink_or_junction_component_detects_mocked_junction(tmp_path, monkeypatch):
    import stat
    from types import SimpleNamespace

    target_file = tmp_path / "a" / "junction_dir" / "file.bin"
    target_file.parent.mkdir(parents=True)
    target_file.write_bytes(b"ok")
    junction_dir = tmp_path / "a" / "junction_dir"

    assert find_symlink_or_junction_component(tmp_path, "a/junction_dir/file.bin") is None

    real_lstat = os.lstat

    def fake_lstat(path, *args, **kwargs):
        st = real_lstat(path, *args, **kwargs)
        if os.path.normcase(os.fspath(path)) == os.path.normcase(str(junction_dir)):
            return SimpleNamespace(
                st_mode=st.st_mode,
                st_size=st.st_size,
                st_reparse_tag=getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003),
            )
        return st

    monkeypatch.setattr(os, "lstat", fake_lstat)
    assert not junction_dir.is_symlink()
    assert find_symlink_or_junction_component(tmp_path, "a/junction_dir/file.bin") == junction_dir


def test_is_symlink_or_junction_propagates_permission_error_and_ignores_missing(tmp_path, monkeypatch):
    target = tmp_path / "guarded" / "file.bin"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"ok")

    # 1. Path.is_symlink raises PermissionError -> guard raises.
    real_is_symlink = Path.is_symlink

    def denied_is_symlink(self):
        if self == target:
            raise PermissionError(errno.EACCES, "is_symlink denied", str(self))
        return real_is_symlink(self)

    monkeypatch.setattr(Path, "is_symlink", denied_is_symlink)
    with pytest.raises(PermissionError, match="is_symlink denied"):
        is_symlink_or_junction(target)
    with pytest.raises(PermissionError, match="is_symlink denied"):
        find_symlink_or_junction_component(tmp_path, "guarded/file.bin")

    # 2. Path.is_symlink raises FileNotFoundError / NotADirectoryError -> False.
    for exc_type in (FileNotFoundError, NotADirectoryError):
        def missing_is_symlink(self, _exc=exc_type):
            if self == target:
                raise _exc(errno.ENOENT, "not found", str(self))
            return real_is_symlink(self)

        monkeypatch.setattr(Path, "is_symlink", missing_is_symlink)
        assert is_symlink_or_junction(target) is False

    # 3. Path.is_symlink returns False, os.lstat raises PermissionError -> guard raises on nt.
    monkeypatch.setattr(Path, "is_symlink", lambda _self: False)
    real_lstat = os.lstat

    def denied_lstat(path, *args, **kwargs):
        if os.path.normcase(os.fspath(path)) == os.path.normcase(str(target)):
            raise PermissionError(errno.EACCES, "lstat denied", os.fspath(path))
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", denied_lstat)
    if os.name == "nt":
        with pytest.raises(PermissionError, match="lstat denied"):
            is_symlink_or_junction(target)
        with pytest.raises(PermissionError, match="lstat denied"):
            find_symlink_or_junction_component(tmp_path, "guarded/file.bin")

    # 4. os.lstat raises FileNotFoundError / NotADirectoryError -> False.
    for exc_type in (FileNotFoundError, NotADirectoryError):
        def missing_lstat(path, *args, _exc=exc_type, **kwargs):
            if os.path.normcase(os.fspath(path)) == os.path.normcase(str(target)):
                raise _exc(errno.ENOENT, "not found", os.fspath(path))
            return real_lstat(path, *args, **kwargs)

        monkeypatch.setattr(os, "lstat", missing_lstat)
        assert is_symlink_or_junction(target) is False
