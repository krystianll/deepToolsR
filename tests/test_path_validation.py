import os
import shutil
import tempfile
from pathlib import Path

import pytest

from deeptoolsr import bigWigOperations

from deeptoolsr.path_validation import atomic_output_path, validate_input_output_paths


DATA = Path(__file__).parent / "test_data"


def scale(source, output):
    bigWigOperations.main(["scale", "-b", str(source), "-o", str(output), "-s", "2"])


def input_track(tmp_path):
    source = tmp_path / "input.bw"
    shutil.copyfile(DATA / "testA.bw", source)
    return source, source.read_bytes()


def test_rejects_relative_and_symlink_input_aliases(tmp_path, monkeypatch, capsys):
    source, data = input_track(tmp_path)
    link = tmp_path / "link.bw"
    try:
        link.symlink_to(source)
    except OSError:
        pytest.skip("symbolic links need extra rights here")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit):
        scale("input.bw", link)
    assert "aliases input" in capsys.readouterr().err
    assert source.read_bytes() == data


def test_rejects_existing_hardlink_alias(tmp_path, capsys):
    source, data = input_track(tmp_path)
    link = tmp_path / "hardlink.bw"
    os.link(source, link)
    with pytest.raises(SystemExit):
        scale(source, link)
    assert "aliases input" in capsys.readouterr().err
    assert source.read_bytes() == data


def test_rejects_duplicate_outputs_but_allows_unrelated_existing_output(tmp_path):
    source = tmp_path / "input.dat"
    source.write_text("input")
    output = tmp_path / "output.dat"
    output.write_text("old output")
    validate_input_output_paths([source], [output])
    with pytest.raises(ValueError, match="same file"):
        validate_input_output_paths([source], [output, output])


@pytest.mark.parametrize("destination,reason", [
    (("missing", "output.bw"), "does not exist"), ((), "is a directory")])
def test_preflight_rejects_missing_parent_and_directory_destination(
        tmp_path, capsys, destination, reason):
    work = tmp_path / "work"
    work.mkdir()
    source, _ = input_track(tmp_path)
    with pytest.raises(SystemExit):
        scale(source, work.joinpath(*destination))
    assert reason in capsys.readouterr().err
    assert list(work.iterdir()) == []


def test_atomic_output_preserves_old_file_on_failure_and_replaces_on_success(tmp_path):
    destination = tmp_path / "result.dat"
    destination.write_text("old")
    with pytest.raises(RuntimeError):
        with atomic_output_path(destination) as temporary:
            with open(temporary, "w") as handle:
                handle.write("partial")
            raise RuntimeError("injected failure")
    assert destination.read_text() == "old"

    with atomic_output_path(destination) as temporary:
        with open(temporary, "w") as handle:
            handle.write("new")
    assert destination.read_text() == "new"


def _contents(directory):
    return sorted((path.name, path.read_text()) for path in directory.iterdir())


def _interrupted_publish(directory, count, existing, point):
    """Publish ``count`` outputs with an interrupt before or after the
    ``point``-th file-system call (where a real SIGINT handler can run).
    Return whether the interrupt fired."""
    from deeptoolsr import path_validation
    staged = []
    for index in range(count):
        destination = directory / f"out{index}"
        if index in existing:
            destination.write_text(f"OLD{index}")
        temporary = path_validation._reserve(str(directory), ".tmp")
        with open(temporary, "w") as handle:
            handle.write(f"NEW{index}")
        staged.append((temporary, str(destination)))
    state = {"calls": 0, "armed": True, "fired": False}

    def tick():
        if state["armed"]:
            state["calls"] += 1
            if state["calls"] == point:
                state["armed"], state["fired"] = False, True
                raise KeyboardInterrupt

    def hooked(real):
        def wrapped(*args, **kwargs):
            tick()
            result = real(*args, **kwargs)
            tick()
            return result
        return wrapped

    with pytest.MonkeyPatch.context() as patch:
        for owner, name in ((os, "replace"), (os, "chmod"),
                            (os.path, "lexists"), (tempfile, "mkstemp")):
            patch.setattr(owner, name, hooked(getattr(owner, name)))
        try:
            path_validation.publish(staged)
        except KeyboardInterrupt:
            pass
    for temporary, _ in staged:
        path_validation._discard(temporary)
    return state["fired"]


@pytest.mark.parametrize("count, existing", [
    (1, ()), (1, (0,)), (2, ()), (2, (0, 1)), (2, (1,)),
    (3, (0, 1, 2)), (3, (0, 2)), (3, ())])
def test_publish_interrupt_never_mixes_or_loses_outputs(
        tmp_path, count, existing):
    point = 1
    while True:
        directory = tmp_path / str(point)
        directory.mkdir()
        if not _interrupted_publish(directory, count, existing, point):
            break
        old = [(f"out{i}", f"OLD{i}") for i in existing]
        new = [(f"out{i}", f"NEW{i}") for i in range(count)]
        # Stray backups are tolerated; an interrupt after the last replace
        # may leave the complete new set.
        state = [item for item in _contents(directory)
                 if not item[0].endswith(".bak")]
        assert state in (old, new), point
        point += 1
    assert point > 4 * count


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_publish_keeps_existing_permissions(tmp_path, monkeypatch):
    from deeptoolsr import path_validation
    existing = tmp_path / "private.txt"
    existing.write_text("old")
    existing.chmod(0o600)
    with atomic_output_path(existing) as temporary:
        with open(temporary, "w") as handle:
            handle.write("new")
    assert existing.stat().st_mode & 0o777 == 0o600
    fresh = tmp_path / "fresh.txt"

    def reject_chmod(*_args):
        raise PermissionError("chmod not supported")

    monkeypatch.setattr(path_validation.os, "chmod", reject_chmod)
    with atomic_output_path(fresh) as temporary:
        with open(temporary, "w") as handle:
            handle.write("new")
    assert fresh.read_text() == "new"
