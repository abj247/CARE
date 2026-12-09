"""care_paths: default folders, the environment overrides and the guard on MEDIA_ROOT.

MEDIA_ROOT is the folder that vLLM may read local images from, so it must never become the file system
root, a top-level folder or the home folder by accident. Each case runs in a fresh Python process, with a
copy of care_paths.py placed in a temporary folder, so the result does not depend on where this repository
is checked out.
"""
import json
import os
import shutil
import subprocess
import sys

import pytest

import care_paths

pytestmark = pytest.mark.skipif(os.name != "posix", reason="path layout tests assume a POSIX file system")

ENV_VARS = ("CARE_DATA", "CARE_RUNS", "CARE_LOGS", "CARE_LOCAL", "CARE_MEDIA_ROOT")
NAMES = ("ROOT", "DATA", "RUNS", "LOGS", "SHIPPED_RUNS", "LOCAL")


def probe(repo, code, home=None, **env):
    """Run `code` in a new interpreter that imports the copy of care_paths in `repo`. Returns (code, out, err)."""
    e = {k: v for k, v in os.environ.items() if k not in ENV_VARS}
    e.update({k: str(v) for k, v in env.items()})
    if home is not None:
        e["HOME"] = str(home)
    p = subprocess.run([sys.executable, "-c", code], cwd=str(repo), env=e, capture_output=True, text=True, timeout=120)
    return p.returncode, p.stdout, p.stderr


def read_all(repo, home=None, **env):
    """All plain path names of the copy, as a dict."""
    code = ("import json, care_paths as c; "
            f"print(json.dumps({{n: getattr(c, n) for n in {NAMES!r}}}))")
    rc, out, err = probe(repo, code, home=home, **env)
    assert rc == 0, err
    return json.loads(out)


def read_media(repo, home=None, **env):
    """(exit code, MEDIA_ROOT or '', stderr) of `from care_paths import MEDIA_ROOT`."""
    rc, out, err = probe(repo, "from care_paths import MEDIA_ROOT; print(MEDIA_ROOT)", home=home, **env)
    return rc, out.strip(), err


@pytest.fixture
def layout(tmp_path):
    """tmp/project/repo holds a copy of care_paths.py; tmp/home is an empty home folder."""
    base = tmp_path.resolve()
    repo = base / "project" / "repo"
    repo.mkdir(parents=True)
    shutil.copy(care_paths.__file__, repo / "care_paths.py")
    home = base / "home"
    home.mkdir()
    return {"base": base, "project": base / "project", "repo": repo, "home": home}


def test_this_repository(repo_root):
    assert os.path.samefile(care_paths.ROOT, repo_root)
    assert care_paths.SHIPPED_RUNS == os.path.join(care_paths.ROOT, "results", "runs")
    for n in NAMES:
        assert os.path.isabs(getattr(care_paths, n)), n
    with pytest.raises(AttributeError):
        care_paths.NO_SUCH_NAME


def test_defaults(layout):
    repo = str(layout["repo"])
    p = read_all(repo, home=layout["home"])
    assert p["ROOT"] == repo
    assert p["DATA"] == os.path.join(repo, "data")
    assert p["RUNS"] == os.path.join(repo, "runs")
    assert p["LOGS"] == os.path.join(repo, "logs")
    assert p["SHIPPED_RUNS"] == os.path.join(repo, "results", "runs")
    rc, media, err = read_media(repo, home=layout["home"])
    assert rc == 0, err
    assert media == os.path.realpath(repo)


def test_import_creates_nothing_and_needs_only_the_standard_library(layout):
    code = ("import sys, care_paths; care_paths.MEDIA_ROOT; "
            "bad = [m for m in ('numpy', 'torch', 'vllm') if m in sys.modules]; assert not bad, bad")
    rc, _, err = probe(layout["repo"], code, home=layout["home"])
    assert rc == 0, err
    assert sorted(x.name for x in layout["repo"].iterdir() if x.name != "__pycache__") == ["care_paths.py"]


def test_local_adapter_folder_is_per_user(layout):
    p = read_all(layout["repo"], home=layout["home"])
    assert p["LOCAL"].endswith(f"care_adapters_{os.getuid()}")
    assert os.path.isabs(p["LOCAL"])
    p = read_all(layout["repo"], home=layout["home"], CARE_LOCAL=layout["base"] / "fast_disk")
    assert p["LOCAL"] == str(layout["base"] / "fast_disk")


def test_overrides_and_relative_values(layout):
    p = read_all(layout["repo"], home=layout["home"], CARE_DATA=layout["project"] / "d", CARE_RUNS="my_runs",
                 CARE_LOGS=layout["project"] / "l")
    assert p["DATA"] == str(layout["project"] / "d")
    assert p["RUNS"] == str(layout["repo"] / "my_runs")  # relative to the working directory, made absolute
    assert p["LOGS"] == str(layout["project"] / "l")
    assert p["SHIPPED_RUNS"] == str(layout["repo"] / "results" / "runs")  # never moves
    p = read_all(layout["repo"], home=layout["home"], CARE_DATA="")  # an empty value means the default
    assert p["DATA"] == str(layout["repo"] / "data")


def test_data_in_a_sibling_folder_gives_the_common_parent(layout):
    rc, media, err = read_media(layout["repo"], home=layout["home"], CARE_DATA=layout["project"] / "data")
    assert rc == 0, err
    assert media == str(layout["project"])
    rc, media, err = read_media(layout["repo"], home=layout["home"], CARE_DATA=layout["project"] / "data",
                                CARE_RUNS=layout["project"] / "out" / "runs")
    assert rc == 0, err
    assert media == str(layout["project"])


def test_symlinked_data_is_resolved_first(layout):
    """vLLM resolves symlinks before it tests the folder, so MEDIA_ROOT must cover the real location."""
    real = layout["base"] / "big_disk" / "data"
    real.mkdir(parents=True)
    (layout["repo"] / "data").symlink_to(real)
    rc, media, err = read_media(layout["repo"], home=layout["home"])
    assert rc == 0, err
    assert media == str(layout["base"])
    assert media != str(layout["repo"])


def refused(rc, media, err):
    assert rc != 0 and media == ""
    assert "MediaRootError" in err
    assert "Keep data/ and runs/ below one project folder" in err
    assert "CARE_MEDIA_ROOT" in err


def test_refuses_the_file_system_root(layout):
    for data in ("/", "/care_test_folder_that_is_not_there/data"):
        if os.path.commonpath([data, str(layout["repo"])]) != "/":
            continue
        refused(*read_media(layout["repo"], home=layout["home"], CARE_DATA=data))
        p = read_all(layout["repo"], home=layout["home"], CARE_DATA=data)  # the plain names still work
        assert p["DATA"] == data and p["RUNS"] == str(layout["repo"] / "runs")


def test_refuses_a_top_level_folder(layout):
    top = os.sep + str(layout["repo"]).split(os.sep)[1]  # for example /tmp
    if str(layout["repo"]).count(os.sep) < 3:
        pytest.skip("temporary folder is too close to the file system root for this case")
    data = os.path.join(top, "care_test_folder_that_is_not_there")
    refused(*read_media(layout["repo"], home=layout["home"], CARE_DATA=data))
    assert read_all(layout["repo"], home=layout["home"], CARE_DATA=data)["DATA"] == data


def test_refuses_the_home_folder(layout):
    repo = layout["home"] / "code" / "repo"
    repo.mkdir(parents=True)
    shutil.copy(care_paths.__file__, repo / "care_paths.py")
    refused(*read_media(repo, home=layout["home"], CARE_DATA=layout["home"] / "datasets"))
    # one project folder below the home folder is fine
    rc, media, err = read_media(repo, home=layout["home"], CARE_DATA=layout["home"] / "code" / "datasets")
    assert rc == 0, err
    assert media == str(layout["home"] / "code")


def test_repository_root_itself_is_always_allowed(layout):
    """With the default layout the answer is ROOT, even when ROOT is the home folder."""
    rc, media, err = read_media(layout["repo"], home=layout["repo"])
    assert rc == 0, err
    assert media == str(layout["repo"])


def test_explicit_media_root_must_hold_data_and_runs(layout):
    other = layout["base"] / "elsewhere"
    other.mkdir()
    rc, media, err = read_media(layout["repo"], home=layout["home"], CARE_MEDIA_ROOT=other)
    assert rc != 0 and media == ""
    assert "MediaRootError" in err and "is not a parent of DATA and RUNS" in err
    rc, media, err = read_media(layout["repo"], home=layout["home"], CARE_MEDIA_ROOT=layout["repo"],
                                CARE_DATA=layout["project"] / "data")
    assert rc != 0 and "is not a parent of DATA" in err and "DATA and RUNS" not in err


def test_explicit_media_root_is_used_as_given(layout):
    rc, media, err = read_media(layout["repo"], home=layout["home"], CARE_MEDIA_ROOT=layout["base"],
                                CARE_DATA=layout["project"] / "data")
    assert rc == 0, err
    assert media == str(layout["base"])
    # set on purpose, the home folder is accepted
    repo = layout["home"] / "code" / "repo"
    repo.mkdir(parents=True)
    shutil.copy(care_paths.__file__, repo / "care_paths.py")
    rc, media, err = read_media(repo, home=layout["home"], CARE_MEDIA_ROOT=layout["home"],
                                CARE_DATA=layout["home"] / "datasets")
    assert rc == 0, err
    assert media == str(layout["home"])


def test_guard_can_be_caught_by_name(layout):
    code = ("import care_paths\n"
            "try:\n"
            "    care_paths.MEDIA_ROOT\n"
            "except care_paths.MediaRootError as e:\n"
            "    print('refused:', str(e)[:40])\n")
    rc, out, err = probe(layout["repo"], code, home=layout["home"], CARE_DATA="/")
    assert rc == 0, err
    assert out.startswith("refused: Refusing to use / as the folder")
