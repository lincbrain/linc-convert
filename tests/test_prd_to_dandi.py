"""Tests for scripts/prd_to_dandi.py.

The pipeline runs for real on small synthetic scans: discovery, rsync, the
`linc-convert lsm prd` command line, state files, locking and `--delete`.
Only DANDI is faked: a stand-in `dandi` command records each upload, and the
server check is replaced, so nothing reaches the network.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import shlex
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import zarr
from test_lsm_prd import _write_prd_set

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="prd_to_dandi.py uses fcntl (POSIX only)")

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "prd_to_dandi.py"
CONVERTER = shlex.join(
    [sys.executable, "-c", "from linc_convert.cli import main; main()"])

# Stand-in for the `dandi` command: records the arguments, the hashes of the
# files and the folders it was given, then exits with $FAKE_DANDI_RC.
FAKE_DANDI = """\
import hashlib, json, os, sys
args = sys.argv[1:]
files = {a: hashlib.sha256(open(a, "rb").read()).hexdigest()
         for a in args if os.path.isfile(a)}
dirs = [a for a in args if os.path.isdir(a)]
with open(os.environ["FAKE_DANDI_LOG"], "a") as fh:
    fh.write(json.dumps(dict(argv=args, cwd=os.getcwd(), files=files,
                             dirs=dirs)) + "\\n")
sys.exit(int(os.environ.get("FAKE_DANDI_RC", "0")))
"""


def _load_script() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location("prd_to_dandi", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # its dataclasses look the module up
    spec.loader.exec_module(mod)
    return mod


def _snapshot(root: Path) -> dict[str, str]:
    """SHA-256 of every file under `root`, by relative path."""
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


def _files(root: Path) -> list[Path]:
    return [p for p in root.rglob("*") if p.is_file()]


def _write_info_mat(path: Path) -> None:
    from scipy.io import savemat

    cal = {"x_umPerPix": 0.5, "y_umPerPix": 0.3, "z_umPerPix": 0.2}
    savemat(str(path), {"info": {"GUIcalFactors": cal}})


@pytest.fixture
def lab(tmp_path, monkeypatch):
    """A source with two scans, an empty local Dandiset and a staging folder.

    `S/run1` has two sibling files and `S/run1_HR` has one, so
    `run1_HR_info.mat` must be matched to `run1_HR`, not to `run1`.
    """
    src, ds, stage = tmp_path / "src", tmp_path / "ds", tmp_path / "stage"
    vols = {
        "S/run1": _write_prd_set(src / "S" / "run1", [9, 5], 6, 8, seed=1),
        "S/run1_HR": _write_prd_set(src / "S" / "run1_HR", [7], 6, 8, seed=2),
    }
    _write_info_mat(src / "S" / "run1_info.mat")
    _write_info_mat(src / "S" / "run1_HR_info.mat")
    (src / "S" / "run1_notes.txt").write_text("notes\n")
    ds.mkdir()
    stage.mkdir()
    (ds / "dandiset.yaml").write_text("identifier: DANDI:001769\nname: test\n")
    fake_dandi = tmp_path / "fake_dandi.py"
    fake_dandi.write_text(FAKE_DANDI)
    upload_log = tmp_path / "uploads.jsonl"
    monkeypatch.setenv("FAKE_DANDI_LOG", str(upload_log))
    monkeypatch.setenv("DANDI_API_KEY", "not-a-real-key")
    # the converter subprocess imports this checkout's linc_convert
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(
        filter(None, [str(REPO), os.environ.get("PYTHONPATH")])))

    lab = types.SimpleNamespace(
        p2d=_load_script(), src=src, ds=ds, stage=stage, vols=vols,
        meta=ds / ".prd2dandi", verified=[], verify_error=None)

    def fake_verify(args, s, out, files):  # noqa: ANN001, ANN202
        """Stand-in for the server check: the zarr holds the scan's frames."""
        level0 = zarr.open_array(os.path.join(out, "0"), mode="r")[:]
        np.testing.assert_array_equal(level0, vols[s.rel])
        assert all(os.path.isfile(f) for f in files)
        lab.verified.append(s.rel)
        if lab.verify_error:
            raise RuntimeError(lab.verify_error)
        return "fake-zarr-checksum"

    lab.real_verify_upload = lab.p2d.verify_upload
    monkeypatch.setattr(lab.p2d, "verify_upload", fake_verify)

    def run(*extra, staging=True, source=None):  # noqa: ANN001, ANN202
        argv = ["prd_to_dandi.py", "--source", str(source or src),
                "--dandiset", str(ds), "--linc-convert", CONVERTER,
                "--dandi", shlex.join([sys.executable, str(fake_dandi)]), *extra]
        if staging:
            argv += ["--staging", str(stage)]
        monkeypatch.setattr(sys, "argv", argv)
        return lab.p2d.main()

    def uploads():  # noqa: ANN202
        if not upload_log.exists():
            return []
        return [json.loads(line) for line in upload_log.read_text().splitlines()]

    def state(rel):  # noqa: ANN001, ANN202
        key = rel.replace("/", "__")
        return json.loads((lab.meta / "state" / f"{key}.json").read_text())["steps"]

    def log(rel):  # noqa: ANN001, ANN202
        return (lab.meta / "logs" / (rel.replace("/", "__") + ".log")).read_text()

    lab.run, lab.uploads, lab.state, lab.log = run, uploads, state, log
    return lab


# --------------------------------------------------------------------------
# the whole pipeline
# --------------------------------------------------------------------------
def test_pipeline_uploads_verifies_then_deletes_only_copies(lab, capsys):
    """`--delete` removes the staged copy and local outputs, never the source."""
    before = _snapshot(lab.src)
    assert lab.run("--delete") == 0
    assert _snapshot(lab.src) == before
    assert sorted(lab.verified) == ["S/run1", "S/run1_HR"]

    rawdata = lab.ds / "rawdata" / "S"
    sidecars = {"S/run1": ["_info.mat", "_notes.txt"], "S/run1_HR": ["_info.mat"]}
    ups = {Path(u["dirs"][0]).name: u for u in lab.uploads()}
    assert sorted(ups) == ["run1.nii.zarr", "run1_HR.nii.zarr"]
    for rel, names in sidecars.items():
        up = ups[rel.split("/")[1] + ".nii.zarr"]
        assert up["argv"][:8] == ["upload", "-i", "dandi", "-J", "4:8",
                                  "--validation", "require", "--allow-any-path"]
        assert up["cwd"] == str(lab.ds)
        assert up["dirs"] == [str(lab.ds / "rawdata" / f"{rel}.nii.zarr")]
        # sibling files are uploaded next to the zarr, unchanged
        stem = rel.split("/")[1]
        assert up["files"] == {
            str(rawdata / f"{stem}{x}"): before[f"{rel}{x}"] for x in names}

        steps = lab.state(rel)
        assert set(steps) == {"transfer", "convert", "upload", "verify", "delete"}
        assert steps["verify"]["zarr_checksum"] == "fake-zarr-checksum"
        assert steps["delete"]["staged"] is True
    assert not _files(lab.stage)
    assert not _files(lab.ds / "rawdata")

    # a rerun finds both scans finished and does nothing
    capsys.readouterr()
    assert lab.run("--delete") == 0
    assert "2 scan(s) found, 2 already done, 0 to process." in capsys.readouterr().out
    assert len(lab.uploads()) == 2


@pytest.mark.parametrize("fail_at", ["upload", "verify"])
def test_failure_keeps_files_and_rerun_resumes(lab, monkeypatch, fail_at):
    """Nothing is deleted after a failed step; a rerun continues from it."""
    before = _snapshot(lab.src)
    if fail_at == "upload":
        monkeypatch.setenv("FAKE_DANDI_RC", "1")
    else:
        lab.verify_error = "zarr checksum mismatch: local a, server b"
    assert lab.run("--delete", "--include", "HR") == 1

    steps = lab.state("S/run1_HR")
    assert "error" in steps and "delete" not in steps
    done = {"upload": {"transfer", "convert"},
            "verify": {"transfer", "convert", "upload"}}[fail_at]
    assert set(steps) - {"error"} == done
    assert _snapshot(lab.src) == before
    assert _files(lab.stage / "S" / "run1_HR")  # staged copy kept
    assert (lab.stage / "S" / "run1_HR_info.mat").is_file()
    assert (lab.ds / "rawdata" / "S" / "run1_HR.nii.zarr" / "zarr.json").is_file()
    assert (lab.ds / "rawdata" / "S" / "run1_HR_info.mat").is_file()

    monkeypatch.delenv("FAKE_DANDI_RC", raising=False)
    lab.verify_error = None
    assert lab.run("--delete", "--include", "HR") == 0
    steps = lab.state("S/run1_HR")
    assert set(steps) == {"transfer", "convert", "upload", "verify", "delete"}
    log = lab.log("S/run1_HR")
    assert log.count(" lsm prd ") == 1  # converted once
    assert log.count("$ rsync ") == 2  # the scan and its info file, copied once
    assert len(lab.uploads()) == (2 if fail_at == "upload" else 1)
    assert _snapshot(lab.src) == before
    assert not _files(lab.stage)
    assert not _files(lab.ds / "rawdata")


def test_no_stage_delete_keeps_the_source(lab):
    """With `--no-stage` the scan is read in place, so only outputs go."""
    before = _snapshot(lab.src)
    assert lab.run("--no-stage", "--delete", staging=False) == 0
    assert _snapshot(lab.src) == before
    assert sorted(lab.verified) == ["S/run1", "S/run1_HR"]
    assert not _files(lab.stage)
    assert not _files(lab.ds / "rawdata")
    assert lab.state("S/run1")["delete"]["staged"] is False


def test_no_upload_stops_after_conversion(lab):
    assert lab.run("--no-upload") == 0
    for rel in lab.vols:
        assert set(lab.state(rel)) == {"transfer", "convert"}
        out = lab.ds / "rawdata" / f"{rel}.nii.zarr"
        np.testing.assert_array_equal(zarr.open_array(str(out / "0"))[:],
                                      lab.vols[rel])
    assert (lab.ds / "rawdata" / "S" / "run1_notes.txt").read_text() == "notes\n"
    assert not lab.uploads() and not lab.verified


def test_missing_voxel_size_fails_before_copying(lab):
    (lab.src / "S" / "run1_HR_info.mat").unlink()
    assert lab.run("--include", "HR") == 1
    assert "voxel size unknown" in lab.state("S/run1_HR")["error"]
    assert not _files(lab.stage)
    assert not lab.uploads()


def test_dry_run_changes_nothing(lab, capsys):
    (lab.src / "S" / "run1_HR_info.mat").unlink()
    before = _snapshot(lab.src)
    assert lab.run("--dry-run", "--delete") == 0
    out = capsys.readouterr().out
    assert "2 scan(s) found, 0 already done, 2 to process." in out
    assert "voxel size: from _info.mat" in out
    assert "voxel size: MISSING" in out
    assert "$ rsync " in out and " lsm prd " in out
    assert "delete after verified upload: " in out
    assert _snapshot(lab.src) == before
    assert not _files(lab.stage)
    assert not (lab.ds / "rawdata").exists()
    assert not list((lab.meta / "state").glob("*.json"))
    assert not lab.uploads() and not lab.verified


def test_include_and_limit_select_scans(lab, capsys):
    assert lab.run("--dry-run", "--include", "run1$") == 0
    out = capsys.readouterr().out
    assert "1 scan(s) found" in out and "\nS/run1 " in out
    assert lab.run("--dry-run", "--limit", "1") == 0
    assert capsys.readouterr().out.count("  steps: ") == 1


def test_locked_scan_is_skipped(lab, capsys):
    """A scan another run holds the lock of is left alone."""
    import fcntl

    (lab.meta / "state").mkdir(parents=True)
    with open(lab.meta / "state" / "S__run1.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert lab.run("--no-upload") == 0
    assert "S/run1: locked by another run, skipping" in capsys.readouterr().out
    assert not (lab.meta / "state" / "S__run1.json").exists()
    assert set(lab.state("S/run1_HR")) == {"transfer", "convert"}


def test_low_disk_space_stops_the_run(lab, capsys):
    assert lab.run("--no-upload", "--min-free-gb", str(10**9)) == 1
    out = capsys.readouterr().out
    assert "STOP: " in out and "[2/2]" not in out
    assert not _files(lab.stage)


def test_refuses_incomplete_or_unsafe_options(lab, monkeypatch, capsys):
    with pytest.raises(SystemExit):
        lab.run("--delete", "--no-upload")
    assert "--delete needs an upload" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="Give --staging"):
        lab.run(staging=False)
    with pytest.raises(SystemExit, match="--no-stage needs a local"):
        lab.run("--no-stage", staging=False, source="nas:/data")
    monkeypatch.delenv("DANDI_API_KEY")
    with pytest.raises(SystemExit, match="Set DANDI_API_KEY"):
        lab.run()
    (lab.ds / "dandiset.yaml").unlink()
    with pytest.raises(SystemExit, match="dandiset.yaml not found"):
        lab.run("--dry-run")
    assert not lab.meta.exists()


# --------------------------------------------------------------------------
# discovery and command lines
# --------------------------------------------------------------------------
def test_discover_scans_sidecars_and_sizes(lab):
    args = argparse.Namespace(source=f"{lab.src}/", manifest=None,
                              prefix="rawdata", voxel_size=None)
    scans = {s.rel: s for s in lab.p2d.discover(args)}
    assert sorted(scans) == ["S/run1", "S/run1_HR"]
    # `run1_HR_info.mat` belongs to scan `run1_HR`, not to `run1`
    assert sorted(scans["S/run1"].sidecars) == ["_info.mat", "_notes.txt"]
    assert scans["S/run1_HR"].sidecars == ["_info.mat"]
    for rel, s in scans.items():
        assert s.src == f"{lab.src}/{rel}"
        assert s.dandi_path == f"rawdata/{rel}.nii.zarr"
        size = sum(p.stat().st_size for p in _files(lab.src / rel))
        size += sum((lab.src / f"{rel}{x}").stat().st_size for x in s.sidecars)
        assert size <= s.raw_bytes < size + 2**20  # du also counts folders


def test_manifest_selects_scans_and_overrides(lab, tmp_path):
    manifest = tmp_path / "scans.tsv"
    args = argparse.Namespace(source=str(lab.src), manifest=str(manifest),
                              prefix="rawdata", voxel_size=[0.7, 0.7, 2.0])
    manifest.write_text("# scans to upload\nscan\tvoxel_size\tdandi_path\n"
                        "S/run1_HR/\t0.4 0.4 1.5\trawdata/sub-A/sub-A_run-1\n")
    (s,) = lab.p2d.discover(args)
    assert s.rel == "S/run1_HR"
    assert s.dandi_path == "rawdata/sub-A/sub-A_run-1.nii.zarr"
    assert s.voxel_size == [0.4, 0.4, 1.5]
    # empty cells fall back to --voxel-size and to rawdata/<scan>.nii.zarr
    manifest.write_text("scan\tvoxel_size\tdandi_path\nS/run1\t\t\n")
    (s,) = lab.p2d.discover(args)
    assert (s.dandi_path, s.voxel_size) == ("rawdata/S/run1.nii.zarr", [0.7, 0.7, 2.0])
    manifest.write_text("scan\tvoxel_size\nS/run1\t0.4 0.4\n")
    with pytest.raises(SystemExit, match="needs 3 values"):
        lab.p2d.discover(args)
    manifest.write_text("name\nS/run1\n")
    with pytest.raises(SystemExit, match="needs a 'scan' column"):
        lab.p2d.discover(args)


def test_remote_source_is_listed_over_ssh(lab, monkeypatch, capsys):
    """A `host:/path` source is listed with ssh and copied with rsync."""
    real_run = lab.p2d.subprocess.run
    hosts = []

    def fake_run(cmd, **kwargs):  # noqa: ANN001, ANN202
        if cmd[0] == "ssh":  # run the remote snippet here instead
            hosts.append(cmd[1])
            cmd = ["bash", "-c", cmd[2]]
        return real_run(cmd, **kwargs)

    monkeypatch.setattr(lab.p2d.subprocess, "run", fake_run)
    assert lab.run("--dry-run", source=f"nas:{lab.src}") == 0
    assert hosts and set(hosts) == {"nas"}
    out = capsys.readouterr().out
    assert f"nas:{lab.src}/S/run1/ {lab.stage}/S/run1/" in out


def test_command_lines(lab):
    p2d = lab.p2d
    args = argparse.Namespace(
        nice=10, cpus="0-3", linc_convert="linc-convert", workers=8,
        max_memory=4.0, convert_args="--chunk 64 --verify", bwlimit="200M")
    s = p2d.Scan(rel="S/run1", src="/src/S/run1",
                 dandi_path="rawdata/S/run1.nii.zarr", voxel_size=[0.7, 0.7, 2.0])
    assert p2d.convert_cmd(args, s, "/stage/S/run1", "/o.nii.zarr") == [
        "nice", "-n", "10", "taskset", "-c", "0-3", "linc-convert", "lsm", "prd",
        "/stage/S/run1", "--out", "/o.nii.zarr", "--voxel-size", "0.7", "0.7",
        "2.0", "--workers", "8", "--max-memory", "4.0", "--chunk", "64",
        "--verify"]
    assert p2d.rsync_cmd(args, "a/", "b/")[-3:] == ["--bwlimit=200M", "a/", "b/"]
    remote = ["nas:/data", "user@nas:data", "/data", "./a:b"]
    assert [p2d.is_remote(p) for p in remote] == [True, True, False, False]


# --------------------------------------------------------------------------
# state and the server check
# --------------------------------------------------------------------------
def test_state_is_ignored_when_the_target_changes(lab):
    p2d, meta = lab.p2d, str(lab.meta)
    os.makedirs(os.path.join(meta, "state"))
    s = p2d.Scan(rel="S/run1", src="/src/S/run1",
                 dandi_path="rawdata/S/run1.nii.zarr", state={"transfer": {}})
    p2d.save_state(meta, s)
    assert p2d.load_state(meta, s) == {"transfer": {}}
    s.dandi_path = "rawdata/sub-A/run1.nii.zarr"  # e.g. a new manifest
    assert p2d.load_state(meta, s) == {}


@pytest.mark.parametrize("text,ds_id", [
    ("identifier: DANDI:001769\n", "001769"),
    ("name: x\nidentifier: '000123'\n", "000123"),
])
def test_read_dandiset_id(lab, text, ds_id):
    (lab.ds / "dandiset.yaml").write_text(text)
    assert lab.p2d.read_dandiset_id(str(lab.ds)) == ds_id


def test_verify_upload_compares_server_checksums(lab, monkeypatch):
    """The zarr and each sibling file must match the server's checksums.

    `dandi` is replaced by stand-ins with the same API (dandi 0.84), so no
    request is made.
    """
    p2d, verify_upload = lab.p2d, lab.real_verify_upload
    out = lab.ds / "rawdata" / "S" / "run1.nii.zarr"
    out.mkdir(parents=True)
    side = lab.ds / "rawdata" / "S" / "run1_info.mat"
    side.write_bytes(b"info")
    server = {"rawdata/S/run1.nii.zarr": "zarr-ok",
              "rawdata/S/run1_info.mat": "etag-ok"}
    seen = {"paths": []}

    class Asset:
        def __init__(self, path: str) -> None:
            self.path = path

        def get_digest(self):  # noqa: ANN202
            return types.SimpleNamespace(value=server[self.path])

        def get_raw_digest(self):  # noqa: ANN202
            return server[self.path]

    class Dandiset:
        def get_asset_by_path(self, path: str) -> Asset:
            seen["paths"].append(path)
            return Asset(path)

    class Client:
        @classmethod
        def for_dandi_instance(cls, instance, token=None):  # noqa: ANN001, ANN206
            seen.update(instance=instance, token=token)
            return cls()

        def __enter__(self):  # noqa: ANN204
            return self

        def __exit__(self, *exc):  # noqa: ANN002, ANN204
            return False

        def get_dandiset(self, ds_id, version):  # noqa: ANN001, ANN202
            seen.update(ds_id=ds_id, version=version)
            return Dandiset()

    digests = types.ModuleType("dandi.support.digests")
    digests.get_zarr_checksum = lambda path: "zarr-ok"
    digests.get_digest = lambda path, kind: {"dandi-etag": "etag-ok"}[kind]
    api = types.ModuleType("dandi.dandiapi")
    api.DandiAPIClient = Client
    for name, mod in [("dandi", types.ModuleType("dandi")),
                      ("dandi.support", types.ModuleType("dandi.support")),
                      ("dandi.support.digests", digests), ("dandi.dandiapi", api)]:
        monkeypatch.setitem(sys.modules, name, mod)

    args = argparse.Namespace(dandiset=str(lab.ds), dandi_instance="dandi")
    s = p2d.Scan(rel="S/run1", src="", dandi_path="rawdata/S/run1.nii.zarr")
    assert verify_upload(args, s, str(out), [str(side)]) == "zarr-ok"
    assert seen == dict(paths=["rawdata/S/run1.nii.zarr", "rawdata/S/run1_info.mat"],
                        instance="dandi", token="not-a-real-key",
                        ds_id="001769", version="draft")
    server["rawdata/S/run1_info.mat"] = "etag-changed"
    with pytest.raises(RuntimeError, match="run1_info.mat: checksum mismatch"):
        verify_upload(args, s, str(out), [str(side)])
    server["rawdata/S/run1.nii.zarr"] = "zarr-changed"
    with pytest.raises(RuntimeError, match="zarr checksum mismatch"):
        verify_upload(args, s, str(out), [str(side)])
