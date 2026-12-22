"""An LEM engine in another Python process, driven through the bridge (``placement="remote"``).

- The server is ``bridge.py`` run as a file. Served by an isolated interpreter
  (``-I``: no PYTHONPATH, no user site), an engine written to a temporary file
  runs without the server ever importing underworld3.
- Arrays, scalars, strings, dicts and dataclasses travel without pickle; an
  error in the engine reaches the client with the remote traceback, and the
  server serves on.
- A reply that does not come in time stops the server, as do ``close()`` and
  the death of the client process; by default the wait is long, not endless.
- A local connection that never authenticates does not block the client.
- The server listens on a Unix socket in a private directory where the
  platform allows it, and on loopback TCP otherwise; it runs with no stdin and
  without the variables by which an MPI launcher identifies its ranks. Another
  Python runs without this one's PYTHONPATH and PYTHONHOME; this Python keeps them.
- A remote engine keeps its geometry (a sphere stays a sphere).
- ``FastscapeEngine`` served remotely gives the elevations and budgets of the
  same engine in-process, bit for bit.
- ``RootLEM.from_engine(..., placement="remote")`` at np 2 gives the result
  of ``placement="root"`` (this file is also the worker:
  ``python -m mpi4py <this file> remote``).
"""

import json
import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import pytest

SILENCE = 120     # seconds without output before the supervisor ends the np 2 run
RANKS = 2

pytestmark = pytest.mark.timeout(600)

DUMMY_ENGINE = textwrap.dedent('''
    import time

    import numpy as np


    class Dummy:
        """Lowers the free nodes at ``rate``; advects by adding ``v_x dt``."""

        advects = True

        def __init__(self, points, cells, fixed, elevation, rate=1.0, delay=0.0, options=None):
            self.points = np.asarray(points, dtype=float)
            self.cells = np.asarray(cells, dtype=np.int64)
            self.fixed = np.asarray(fixed, dtype=bool)
            self.node_area = np.full(len(self.points), 0.5)
            self._h = np.array(elevation, dtype=float)
            self.rate, self.delay, self.options = rate, delay, options

        @property
        def elevation(self):
            return self._h.copy()

        def set_elevation(self, h):
            self._h[...] = h

        def run(self, dt):
            if dt < 0.0:
                raise ValueError("the dummy engine refuses a negative dt")
            time.sleep(self.delay)
            self._h[~self.fixed] -= self.rate * dt
            return {"eroded": float(self.rate * dt * np.sum(self.node_area[~self.fixed])),
                    "deposited": 0.0, "options": self.options}

        def advect(self, v_h, dt):
            self._h += v_h[:, 0] * dt


    class Sphere(Dummy):
        geometry = "sphere"
        radius = 2.0


    class Probe(Dummy):
        """Reports what the server process inherited, as its budget."""

        def run(self, dt):
            import os
            import stat

            stdin = os.fstat(0)
            return {"environment": sorted(os.environ),
                    "stdin_is_null": stat.S_ISCHR(stdin.st_mode) and stdin.st_rdev == os.stat(os.devnull).st_rdev}
''')

# starts the server, holds an unauthenticated connection to it, then hands the READY line to the client
STALLING_LAUNCHER = textwrap.dedent('''
    import json, socket, subprocess, sys

    server = subprocess.Popen(sys.argv[1:], stdout=subprocess.PIPE)
    line = server.stdout.readline().decode()
    address = json.loads(line[len("READY "):])
    if isinstance(address, str):
        stranger = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        stranger.connect(address)
    else:
        stranger = socket.create_connection(tuple(address))
    print(line, end="", flush=True)
    server.wait()
''')


def _bridge():
    from underworld3.coupling.lem import bridge

    return bridge


@pytest.fixture
def dummy_engine(tmp_path):
    path = tmp_path / "dummy_engine.py"
    path.write_text(DUMMY_ENGINE)
    return f"{path}:Dummy"


def _unix_sockets_allowed():
    """Whether this process may bind a Unix socket in a new temporary directory (some sandboxes refuse)."""
    import shutil
    import socket
    import tempfile

    if not hasattr(socket, "AF_UNIX"):
        return False
    directory = tempfile.mkdtemp()
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
            probe.bind(os.path.join(directory, "socket"))
        return True
    except OSError:
        return False
    finally:
        shutil.rmtree(directory, ignore_errors=True)


def _dummy_arguments(**extra):
    points = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.5, 0.5]])
    cells = np.array([[0, 1, 4], [1, 3, 4], [3, 2, 4], [2, 0, 4]])
    fixed = np.array([True, True, True, True, False])
    return dict(points=points, cells=cells, fixed=fixed, elevation=np.arange(5.0), **extra)


ISOLATED = [sys.executable, "-I"]


@pytest.mark.tier_c
@pytest.mark.level_1
def test_an_isolated_python_serves_a_numpy_engine_without_importing_underworld3(dummy_engine):
    bridge = _bridge()
    arguments = _dummy_arguments(rate=2.0, options={"name": "test", "weights": [1.5, 2.5], "flag": True})
    client = bridge.EngineClient(dummy_engine, arguments, python=ISOLATED, timeout=60.0)
    try:
        modules = client.remote_modules()
        assert "_bridge_engines" in modules        # the engines package, loaded from its files
        assert not [m for m in modules if m.startswith("underworld3")], modules

        np.testing.assert_array_equal(client.points, arguments["points"])
        np.testing.assert_array_equal(client.cells, arguments["cells"])
        assert client.cells.dtype == np.int64 and client.fixed.dtype == bool
        np.testing.assert_array_equal(client.fixed, arguments["fixed"])
        np.testing.assert_array_equal(client.node_area, np.full(5, 0.5))
        assert client.advects is True

        np.testing.assert_array_equal(client.elevation, np.arange(5.0))
        budget = client.run(0.25)
        assert budget == {"eroded": 0.25, "deposited": 0.0,
                          "options": {"name": "test", "weights": [1.5, 2.5], "flag": True}}
        np.testing.assert_array_equal(client.elevation, [0.0, 1.0, 2.0, 3.0, 3.5])
        client.set_elevation(np.full(5, 7.0))
        client.advect(np.column_stack((np.arange(5.0), np.zeros(5))), 0.5)
        np.testing.assert_array_equal(client.elevation, 7.0 + 0.5 * np.arange(5.0))
    finally:
        client.close()
    assert client._process.returncode == 0
    with pytest.raises(bridge.RemoteEngineError, match="has been stopped"):
        client.elevation


@pytest.mark.tier_b
@pytest.mark.level_1
def test_the_server_listens_privately(dummy_engine):
    bridge = _bridge()
    client = bridge.EngineClient(dummy_engine, _dummy_arguments(), python=ISOLATED)
    try:
        assert 0.0 < client.timeout < float("inf")       # a stalled server is noticed, eventually
        if _unix_sockets_allowed():
            assert isinstance(client.address, str)
            assert os.stat(os.path.dirname(client.address)).st_mode & 0o777 == 0o700
        else:
            # where the platform refuses Unix sockets (some sandboxes do), loopback TCP
            assert client.address[0] == "127.0.0.1" and client.address[1] > 0
        np.testing.assert_array_equal(client.elevation, np.arange(5.0))
    finally:
        client.close()
    if isinstance(client.address, str):
        assert not os.path.exists(os.path.dirname(client.address))


@pytest.mark.tier_b
@pytest.mark.level_1
def test_an_idle_local_connection_does_not_block_the_client(dummy_engine, tmp_path):
    import threading

    bridge = _bridge()
    launcher = tmp_path / "stalling_launcher.py"
    launcher.write_text(STALLING_LAUNCHER)
    built = {}

    def build():
        try:
            built["client"] = bridge.EngineClient(dummy_engine, _dummy_arguments(), timeout=60.0,
                                                  python=[sys.executable, "-I", str(launcher), *ISOLATED])
        except Exception as error:
            built["error"] = error

    start = time.monotonic()
    thread = threading.Thread(target=build, daemon=True)
    thread.start()
    thread.join(45.0)
    assert not thread.is_alive(), "the client is still waiting behind the idle connection after 45 s"
    assert "error" not in built, built.get("error")
    client = built["client"]
    try:
        assert time.monotonic() - start < 30.0
        np.testing.assert_array_equal(client.elevation, np.arange(5.0))
    finally:
        client.close()


@pytest.mark.tier_b
@pytest.mark.level_1
def test_the_server_inherits_no_rank_identity_and_no_stdin(dummy_engine, monkeypatch):
    bridge = _bridge()
    launcher_variables = {"SLURM_PROCID": "3", "SLURM_LOCALID": "1", "SLURM_STEP_ID": "0",
                          "SLURM_STEP_NODELIST": "nid001", "PALS_RANKID": "3", "PMI_RANK": "3",
                          "OMPI_COMM_WORLD_RANK": "3"}
    for name, value in launcher_variables.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("SLURM_JOB_ID", "12345")         # names the job, not a rank: kept
    # this process's stdin is a pipe while the server starts, so an inherited stdin would show
    read_end, write_end = os.pipe()
    saved = os.dup(0)
    os.dup2(read_end, 0)
    try:
        client = bridge.EngineClient(dummy_engine.replace(":Dummy", ":Probe"), _dummy_arguments(),
                                     python=ISOLATED, timeout=60.0)
    finally:
        os.dup2(saved, 0)
        for fd in (saved, read_end, write_end):
            os.close(fd)
    try:
        report = client.run(1.0)
    finally:
        client.close()
    assert not set(launcher_variables) & set(report["environment"]), report["environment"]
    assert "SLURM_JOB_ID" in report["environment"]
    assert report["stdin_is_null"] is True


@pytest.mark.tier_b
@pytest.mark.level_1
def test_another_python_does_not_inherit_this_package_path(dummy_engine, monkeypatch, tmp_path):
    bridge = _bridge()
    probe = dummy_engine.replace(":Dummy", ":Probe")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "site-packages-of-this-env"))
    # another environment's interpreter, as a venv's python is: a different path
    other = tmp_path / "other-env" / "python"
    other.parent.mkdir()
    other.symlink_to(sys.executable)
    reports = {}
    for name, python in (("other", str(other)), ("this", sys.executable)):
        client = bridge.EngineClient(probe, _dummy_arguments(), python=python, timeout=60.0)
        try:
            reports[name] = client.run(1.0)["environment"]
        finally:
            client.close()
    assert "PYTHONPATH" not in reports["other"]
    assert "PYTHONPATH" in reports["this"]


@pytest.mark.tier_b
@pytest.mark.level_1
def test_a_remote_sphere_engine_stays_a_sphere(dummy_engine):
    import underworld3 as uw
    from underworld3.coupling.lem.placement import RootLEM

    bridge = _bridge()
    sphere = dummy_engine.replace(":Dummy", ":Sphere")
    box = bridge.EngineClient(dummy_engine, _dummy_arguments(), python=ISOLATED, timeout=60.0)
    try:
        assert not hasattr(box, "geometry") and not hasattr(box, "radius")    # as the engine itself
    finally:
        box.close()
    lem = RootLEM(lambda: bridge.EngineClient(sphere, _dummy_arguments(), python=ISOLATED, timeout=60.0),
                  placement="remote")
    try:
        if uw.mpi.rank == 0:
            assert (lem.engine.geometry, lem.engine.radius) == ("sphere", 2.0)
        assert (lem.geometry, lem.radius) == ("sphere", 2.0)
    finally:
        lem.close()


@pytest.mark.tier_c
@pytest.mark.level_1
def test_an_engine_error_arrives_with_the_remote_traceback_and_the_server_serves_on(dummy_engine):
    bridge = _bridge()
    client = bridge.EngineClient(dummy_engine, _dummy_arguments(), python=ISOLATED, timeout=60.0)
    try:
        with pytest.raises(bridge.RemoteEngineError) as raised:
            client.run(-1.0)
        message = str(raised.value)
        assert message.startswith("ValueError: the dummy engine refuses a negative dt")
        assert "Remote traceback" in message and "dummy_engine.py" in message
        client.run(1.0)
        np.testing.assert_array_equal(client.elevation, [0.0, 1.0, 2.0, 3.0, 3.0])
    finally:
        client.close()


@pytest.mark.tier_c
@pytest.mark.level_1
def test_an_unknown_engine_or_bad_arguments_fail_and_stop_the_server(dummy_engine):
    bridge = _bridge()
    with pytest.raises(bridge.RemoteEngineError, match="unknown LEM engine 'no-such-engine'"):
        bridge.EngineClient("no-such-engine", {}, python=ISOLATED, timeout=60.0)
    with pytest.raises(TypeError, match="not object"):
        bridge.EngineClient(dummy_engine, _dummy_arguments(options=object()), python=ISOLATED)


@pytest.mark.tier_c
@pytest.mark.level_1
def test_a_late_reply_stops_the_server(dummy_engine):
    bridge = _bridge()
    client = bridge.EngineClient(dummy_engine, _dummy_arguments(delay=30.0), python=ISOLATED,
                                 timeout=1.0)
    start = time.monotonic()
    with pytest.raises(TimeoutError, match="no reply to 'run'"):
        client.run(1.0)
    assert time.monotonic() - start < 15.0
    assert client._process.returncode is not None
    with pytest.raises(bridge.RemoteEngineError, match="has been stopped"):
        client.elevation


@pytest.mark.tier_c
@pytest.mark.level_1
def test_the_server_exits_when_its_client_dies(dummy_engine, tmp_path):
    bridge = _bridge()
    # a client that never closes: it prints the server's pid and leaves without running atexit
    client_script = tmp_path / "client.py"
    client_script.write_text(textwrap.dedent(f'''
        import importlib.util, os, sys
        import numpy as np
        spec = importlib.util.spec_from_file_location("bridge", {bridge.__file__!r})
        bridge = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bridge)
        points = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        client = bridge.EngineClient({dummy_engine!r},
                                     dict(points=points, cells=np.array([[0, 1, 2]]),
                                          fixed=np.zeros(3, bool), elevation=np.zeros(3)),
                                     python=[sys.executable, "-I"])
        print(client._process.pid, flush=True)
        os._exit(0)
    '''))
    done = subprocess.run([sys.executable, "-I", str(client_script)], capture_output=True,
                          text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    pid = int(done.stdout.split()[-1])
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.2)
    pytest.fail(f"the engine server (pid {pid}) outlived its client")


def _fastscape_arguments():
    from underworld3.coupling.lem.engines import box_triangulation
    from underworld3.coupling.lem.processes import FluvialProcess, HillslopeDiffusion

    points, cells, fixed = box_triangulation((0.0, 1.0e5, 0.0, 5.0e4), 4.0e3)
    hump = np.sin(np.pi * points[:, 0] / 1.0e5) * np.sin(np.pi * points[:, 1] / 5.0e4)
    elevation = 200.0 * hump + np.random.default_rng(3).uniform(0.0, 1.0, len(points))
    elevation[fixed] = 0.0
    return dict(points=points, cells=cells, fixed=fixed, elevation=elevation,
                rivers=FluvialProcess(K=2.0e-5, m=0.5, n=1.0),
                hillslope=HillslopeDiffusion(kappa=1.0e-2), rain=1.0)


@pytest.mark.tier_c
@pytest.mark.level_2
def test_fastscape_served_remotely_matches_fastscape_in_process():
    pytest.importorskip("fastscapelib")
    from underworld3.coupling.lem.engines import load_engine

    bridge = _bridge()
    arguments = _fastscape_arguments()
    local = load_engine("fastscape")(**arguments)
    # this Python, not isolated: fastscapelib may come from PYTHONPATH, which the server inherits
    remote = bridge.EngineClient("fastscape", arguments, python=sys.executable, timeout=120.0)
    try:
        assert not [m for m in remote.remote_modules() if m.startswith("underworld3")]
        np.testing.assert_array_equal(remote.node_area, local.node_area)
        uplift = np.where(arguments["fixed"], 0.0, 1.0)
        for _ in range(3):
            assert remote.run(1.0e3) == local.run(1.0e3)
            local.set_elevation(local.elevation + uplift)
            remote.set_elevation(remote.elevation + uplift)
        np.testing.assert_array_equal(remote.elevation, local.elevation)
        assert np.ptp(local.elevation - arguments["elevation"]) > 1.0     # the steps did something
    finally:
        remote.close()


def _remote_worker():
    import underworld3 as uw
    from underworld3.coupling.lem.placement import RootLEM

    results = {}
    for placement in ("root", "remote"):
        lem = RootLEM.from_engine("fastscape", _fastscape_arguments, placement=placement,
                                  timeout=120.0)
        n = lem.node_coordinates().shape[0]
        v_h = np.column_stack((np.full(n, 2.0e-2), np.full(n, -1.0e-2)))
        for _ in range(2):
            lem.move(v_h, np.full(n, 1.0e-3), 1.0e3)
            lem.erode(1.0e3)
        # every rank asks for points of its own: rank 1's queries go to rank 0
        rng = np.random.default_rng(uw.mpi.rank)
        query = np.column_stack((rng.uniform(0.0, 1.0e5, 25), rng.uniform(0.0, 5.0e4, 25), np.zeros(25)))
        at_query, _ = lem.elevation_at(query)
        engine = type(lem.engine).__name__ if lem.engine is not None else None
        results[placement] = (lem.elevation(), at_query, lem.last_budget, engine)
        lem.close()
        if placement == "remote" and lem.engine is not None:
            results["server_exit"] = lem.engine._process.returncode

    try:
        RootLEM.from_engine("fastscape", _fastscape_arguments, placement="remote",
                            python="/no/such/python")
        bad_python = None
    except Exception as error:
        bad_python = type(error).__name__

    report = {
        "bad_python": bad_python,
        "eroded": results["remote"][2]["eroded"],
        "query_diff": float(np.max(np.abs(results["root"][1] - results["remote"][1]))),
        "node_diff": float(np.max(np.abs(results["root"][0] - results["remote"][0]), initial=0.0)),
        "budgets_equal": results["root"][2] == results["remote"][2],
        "engines": [results["root"][3], results["remote"][3]],
        "server_exit": results.get("server_exit"),
    }
    reports = uw.mpi.comm.gather(report, root=0)
    if uw.mpi.rank == 0:
        print("BRIDGE DONE " + json.dumps(reports), flush=True)


@pytest.mark.level_2
@pytest.mark.skipif(not Path(sys.executable).with_name("mpirun").exists(),
                    reason="needs mpirun beside the Python interpreter")
@pytest.mark.tier_c
def test_root_surface_remote_matches_root_at_np2(tmp_path):
    import underworld3 as uw

    pytest.importorskip("fastscapelib")
    if uw.mpi.size != 1:
        pytest.skip("Run in serial; it launches its own parallel run.")
    root = Path(__file__).resolve().parents[1]
    mpirun = str(Path(sys.executable).with_name("mpirun"))
    command = [sys.executable, str(root / "scripts/mpi_supervisor.py"), "--silence", str(SILENCE), "--",
               mpirun, "-np", str(RANKS), sys.executable, "-m", "mpi4py",
               str(Path(__file__).resolve()), "remote"]
    log = tmp_path / "remote.log"
    with log.open("w") as output:
        result = subprocess.run(command, cwd=tmp_path, stdout=output, stderr=subprocess.STDOUT,
                                timeout=5 * SILENCE)
    text = log.read_text()
    assert result.returncode == 0, text[-4000:]
    line = next(ln for ln in text.splitlines() if ln.startswith("BRIDGE DONE "))
    reports = json.loads(line[len("BRIDGE DONE "):])
    assert reports[0]["engines"] == ["FastscapeEngine", "EngineClient"], line
    assert reports[1]["engines"] == [None, None], line
    assert reports[0]["server_exit"] == 0, line
    # a server that cannot start raises on every rank, not on rank 0 alone
    assert [r["bad_python"] for r in reports] == ["FileNotFoundError", "RuntimeError"], line
    for report in reports:
        assert report["budgets_equal"] and report["eroded"] > 0.0, line
        assert report["query_diff"] == 0.0 and report["node_diff"] == 0.0, line


if __name__ == "__main__":
    if sys.argv[1] == "remote":
        _remote_worker()
