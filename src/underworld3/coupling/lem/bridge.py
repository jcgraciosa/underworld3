r"""A serial LEM engine running in another Python environment.

``placement="remote"`` runs the engine (:mod:`.engines`) in a separate process,
started with any Python executable, e.g. one where the surface-process code
installs and underworld3 does not. Rank 0 drives it through
:class:`EngineClient`, which has the attributes and methods of a
:class:`~.engines.base.LEMEngine`, so :class:`~.placement.RootLEM`
uses it as it would the engine itself.

The server is this file, run as a script::

    python bridge.py serve --engine NAME|path/to/file.py:Class \
        [--address PATH|HOST:PORT] [--authkey-env VARIABLE]

It imports NumPy and the engine, never underworld3. It listens on a Unix
socket in a private directory (or, where the platform refuses one, a free TCP
port on ``127.0.0.1``), prints ``READY <address>``, serves one client and exits
when that client disconnects. Each side proves it holds the hexadecimal key in
``VARIABLE`` (HMAC-SHA256 challenge); a connection that does not within a few
seconds is dropped, so an idle local connection cannot keep the client out.

A message is a JSON header followed by one raw frame per array. Nothing is
pickled, so the two sides need not share a Python or NumPy version. A reply
holds the result, or the error and its traceback, which the client raises as
:class:`RemoteEngineError`.
"""

import argparse
import dataclasses
import hmac
import importlib.util
import json
import os
import select
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import traceback
import weakref

_HERE = os.path.dirname(os.path.abspath(__file__))
if __name__ == "__main__" and sys.path and os.path.abspath(sys.path[0]) == _HERE:
    # run as a file: this package's modules (protocol, transfer, ...) must not shadow the engine's imports
    del sys.path[0]

import numpy as np

#: environment variable that carries the authentication key to the server
AUTHKEY_VARIABLE = "UW_SURFACE_BRIDGE_KEY"

#: default seconds the client waits for a reply: long enough for an interval of surface processes
REPLY_TIMEOUT = 3600.0

_LOOPBACK = ("127.0.0.1", 0)  # port 0: the system picks a free one, reported in READY
_ACCEPT_TIMEOUT = 120.0     # seconds a server waits for its client before it exits
_HANDSHAKE_TIMEOUT = 5.0    # seconds a connection has to authenticate; a local one takes microseconds
_BACKLOG = 8                # connections the system queues while the server tries another
_STOP_GRACE = 10.0          # seconds a disconnected server has to exit before it is killed
_ARRAY_KINDS = "biufc"      # bool, int, uint, float, complex: dtypes with no Python objects in them
_NONCE = 32                 # bytes of each side's challenge
_FRAME_HEADER = struct.Struct("!Q")
# An MPI launcher identifies its ranks by these variables; a server that inherited
# them and imported mpi4py (goSPL does) would try to join the tectonic model's job.
_MPI_LAUNCHER_PREFIXES = ("PMI_", "PMIX_", "OMPI_", "HYDRA_", "MPI_LOCAL", "PALS_", "SLURM_STEP_")
_MPI_LAUNCHER_VARIABLES = ("SLURM_PROCID", "SLURM_LOCALID")
# where this environment's packages are: another environment would import them over its own
_PACKAGE_PATH_VARIABLES = ("PYTHONPATH", "PYTHONHOME")


class RemoteEngineError(RuntimeError):
    """An error raised in the engine server (with its traceback), or the loss of the server."""


class AuthenticationError(RemoteEngineError):
    """The other side of a connection did not know the key."""


def _encode(value, frames):
    """``value`` as JSON-ready data, with its arrays appended to ``frames``."""
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in _ARRAY_KINDS:
            raise TypeError(f"the bridge does not send arrays of dtype {value.dtype}")
        frames.append(np.ascontiguousarray(value))
        return {"__ndarray__": len(frames) - 1, "dtype": value.dtype.str, "shape": list(value.shape)}
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_encode(item, frames) for item in value]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        value = dataclasses.asdict(value)
    if isinstance(value, dict) and all(isinstance(key, str) for key in value) and "__ndarray__" not in value:
        return {key: _encode(item, frames) for key, item in value.items()}
    raise TypeError("the bridge sends arrays, scalars, strings, dataclasses, and lists or dicts "
                    f"of them, not {type(value).__name__}")


def _decode(value, frames):
    if isinstance(value, list):
        return [_decode(item, frames) for item in value]
    if isinstance(value, dict):
        if "__ndarray__" in value:
            dtype = np.dtype(value["dtype"])
            if dtype.kind not in _ARRAY_KINDS:
                raise TypeError(f"the bridge does not receive arrays of dtype {dtype}")
            frame = frames[value["__ndarray__"]]
            return np.frombuffer(frame, dtype=dtype).reshape(value["shape"]).copy()
        return {key: _decode(item, frames) for key, item in value.items()}
    return value


def _pack(message):
    """The buffers that carry ``message``: a JSON header, then one per array."""
    frames = []
    header = json.dumps({"message": _encode(message, frames), "frames": len(frames)}).encode()
    return [header] + [frame.reshape(-1).view(np.uint8) for frame in frames]


def _send_frame(sock, buffer):
    sock.sendall(_FRAME_HEADER.pack(len(buffer)))
    sock.sendall(buffer)


def _receive_exactly(sock, size):
    buffer = bytearray(size)
    view = memoryview(buffer)
    while view:
        received = sock.recv_into(view)
        if not received:
            raise EOFError("the connection closed")
        view = view[received:]
    return buffer


def _receive_frame(sock, limit=None):
    (size,) = _FRAME_HEADER.unpack(_receive_exactly(sock, _FRAME_HEADER.size))
    if limit is not None and size > limit:
        raise AuthenticationError(f"a frame of {size} bytes where at most {limit} were expected")
    return _receive_exactly(sock, size)


def _send(sock, buffers):
    # packed in full before the first send: a value that cannot be sent must not leave half a message
    for buffer in buffers:
        _send_frame(sock, buffer)


def _receive(sock):
    header = json.loads(bytes(_receive_frame(sock)).decode())
    frames = [_receive_frame(sock) for _ in range(header["frames"])]
    return _decode(header["message"], frames)


def _digest(authkey, role, nonce):
    return hmac.new(authkey, role + bytes(nonce), "sha256").digest()


def _challenge(sock, authkey):
    """Server side of the handshake: the client proves it has the key, then the server does."""
    nonce = os.urandom(_NONCE)
    _send_frame(sock, nonce)
    reply = _receive_frame(sock, limit=2 * _NONCE)
    if not hmac.compare_digest(bytes(reply[:-_NONCE]), _digest(authkey, b"client", nonce)):
        raise AuthenticationError("the client did not answer the challenge")
    _send_frame(sock, _digest(authkey, b"server", reply[-_NONCE:]))


def _answer(sock, authkey):
    """Client side of the handshake."""
    nonce = _receive_frame(sock, limit=_NONCE)
    mine = os.urandom(_NONCE)
    _send_frame(sock, _digest(authkey, b"client", nonce) + mine)
    if not hmac.compare_digest(bytes(_receive_frame(sock, limit=_NONCE)), _digest(authkey, b"server", mine)):
        raise AuthenticationError("the engine server did not answer the challenge")


def _engine_package():
    """:mod:`.engines` loaded from its files as the package ``_bridge_engines``, without underworld3."""
    directory = os.path.join(_HERE, "engines")
    spec = importlib.util.spec_from_file_location(
        "_bridge_engines", os.path.join(directory, "__init__.py"),
        submodule_search_locations=[directory])
    package = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = package
    spec.loader.exec_module(package)
    return package


_ENGINE_METHODS = {
    "elevation": lambda engine: engine.elevation,
    "set_elevation": lambda engine, h: engine.set_elevation(h),
    "run": lambda engine, dt: engine.run(dt),
    "advect": lambda engine, v_h, dt: engine.advect(v_h, dt),
    "output_fields": lambda engine: engine.output_fields() if hasattr(engine, "output_fields") else {},
}


def _handle(engine_name, engine, request):
    """Answer ``request``; return the engine (built by the ``start`` request) and the result."""
    method, arguments = request["method"], request["arguments"]
    if method == "start":
        engine = _engine_package().load_engine(engine_name)(**arguments)
        return engine, {
            "points": np.asarray(engine.points, dtype=float),
            "cells": np.asarray(engine.cells, dtype=np.int64),
            "fixed": np.asarray(engine.fixed, dtype=bool),
            "node_area": np.asarray(engine.node_area, dtype=float),
            "advects": bool(getattr(engine, "advects", False)),
            "geometry": getattr(engine, "geometry", None),
            "radius": getattr(engine, "radius", None),
        }
    if method == "modules":
        return engine, sorted(sys.modules)
    if method not in _ENGINE_METHODS:
        raise ValueError(f"unknown request {method!r}")
    if engine is None:
        raise RuntimeError("the engine has not been started")
    return engine, _ENGINE_METHODS[method](engine, **arguments)


def _serve_client(connection, engine_name):
    engine = None
    while True:
        try:
            request = _receive(connection)
        except (EOFError, OSError):
            break  # the client disconnected: serving ends
        try:
            engine, result = _handle(engine_name, engine, request)
            reply = _pack({"result": result})
        except Exception as error:
            # sent to the client, which raises it as RemoteEngineError; the server serves on
            reply = _pack({"error": f"{type(error).__name__}: {error}",
                           "traceback": traceback.format_exc()})
        try:
            _send(connection, reply)
        except OSError:
            break  # the client is gone: serving ends
    # an engine named by path need not subclass LEMEngine, so close() is optional
    if engine is not None and hasattr(engine, "close"):
        engine.close()


def _bind(family, address):
    listener = socket.socket(family, socket.SOCK_STREAM)
    try:
        listener.bind(address)
    except BaseException:
        listener.close()
        raise
    return listener


def _listen(address):
    """A listening socket on ``address``; by default a Unix socket in a private directory, or loopback TCP.

    Returns the socket and the directory to remove when it closes (``None`` if there is none).
    """
    if address is not None:
        family = socket.AF_UNIX if isinstance(address, str) else socket.AF_INET
        listener, directory = _bind(family, address), None
    else:
        directory = tempfile.mkdtemp(prefix="uw-bridge-")         # mode 0700
        try:
            listener = _bind(socket.AF_UNIX, os.path.join(directory, "socket"))
        except (AttributeError, OSError):
            # no AF_UNIX, a path too long, or a sandbox that refuses Unix sockets (EPERM)
            os.rmdir(directory)
            listener, directory = _bind(socket.AF_INET, _LOOPBACK), None
    listener.listen(_BACKLOG)
    return listener, directory


def _accept(listener, authkey):
    """The first connection that answers the challenge; ``None`` if none does within the accept time."""
    deadline = time.monotonic() + _ACCEPT_TIMEOUT
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            return None
        listener.settimeout(remaining)
        try:
            sock = listener.accept()[0]
        except socket.timeout:
            return None
        sock.settimeout(_HANDSHAKE_TIMEOUT)
        try:
            _challenge(sock, authkey)
        except (AuthenticationError, EOFError, OSError):
            # a stranger, or a connection that says nothing: drop it and wait for the client
            sock.close()
            continue
        sock.settimeout(None)
        return sock


def serve(engine_name, address=None, authkey_variable=AUTHKEY_VARIABLE):
    """Serve one client: listen on ``address``, print ``READY <address>``, answer until it disconnects.

    Parameters
    ----------
    engine_name : str
        A registered engine or ``"path/to/file.py:ClassName"``.
    address : str or (host, port), optional
        Socket path or TCP address (default: a Unix socket in a private
        directory, or a free port on ``127.0.0.1`` where Unix sockets are refused).
    authkey_variable : str
        Environment variable holding the authentication key in hexadecimal.
    """
    authkey = bytes.fromhex(os.environ.pop(authkey_variable))
    listener, directory = _listen(address)
    name = listener.getsockname()
    try:
        print("READY " + json.dumps(name), flush=True)
        # the client stops reading the pipe after READY: send later output (the engine's) to stderr
        os.dup2(2, 1)
        sock = _accept(listener, authkey)
    finally:
        listener.close()
        if isinstance(name, str):
            os.unlink(name)
        if directory is not None:
            os.rmdir(directory)
    if sock is None:
        sys.exit(f"no client answered within {_ACCEPT_TIMEOUT} s")
    with sock:
        _serve_client(sock, engine_name)


def _parse_address(text):
    """A socket path, or ``(host, port)`` for ``HOST:PORT``."""
    if text is None:
        return None
    host, colon, port = text.rpartition(":")
    return (host, int(port)) if colon and port.isdigit() else text


def main(argv=None):
    parser = argparse.ArgumentParser(description="Serve an LEM engine to an underworld3 model.")
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("serve", help="serve one client, exit when it disconnects")
    command.add_argument("--engine", required=True,
                         help="registered engine name, or path/to/file.py:ClassName")
    command.add_argument("--address", default=None,
                         help="socket path or HOST:PORT (default: a free port on 127.0.0.1)")
    command.add_argument("--authkey-env", default=AUTHKEY_VARIABLE,
                         help="environment variable holding the authentication key (hexadecimal)")
    arguments = parser.parse_args(argv)
    serve(arguments.engine, _parse_address(arguments.address), arguments.authkey_env)


def _stop_server(process, sock, grace=_STOP_GRACE):
    """Disconnect, which makes the server exit; kill it if it has not within ``grace`` seconds."""
    if sock is not None:
        sock.close()
    try:
        process.wait(grace)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def _read_address(process, timeout):
    """The address in the server's ``READY`` line; other lines before it go to stderr."""
    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            raise TimeoutError(f"the engine server did not listen within {timeout} s")
        if not select.select([process.stdout], [], [], remaining)[0]:
            continue
        line = process.stdout.readline().decode()
        if not line:
            raise RemoteEngineError(f"the engine server exited with code {process.wait()} before "
                                    "it listened; its error is on stderr")
        if line.startswith("READY "):
            address = json.loads(line[len("READY "):])
            return tuple(address) if isinstance(address, list) else address
        sys.stderr.write(line)


def _connect(address, authkey, timeout):
    """A connection to the server at ``address`` that has passed the handshake within ``timeout`` seconds."""
    sock = socket.socket(socket.AF_UNIX if isinstance(address, str) else socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.settimeout(timeout)
        sock.connect(address)
        _answer(sock, authkey)
    except BaseException:
        sock.close()
        raise
    return sock


def _is_this_python(command):
    """Whether ``command`` runs this interpreter, by its path: a venv's python is another one."""
    if len(command) != 1:
        return False
    found = shutil.which(command[0])
    return found is not None and os.path.abspath(found) == os.path.abspath(sys.executable)


class EngineClient:
    r"""An LEM engine in another Python process, with the attributes and methods of the engine.

    Parameters
    ----------
    engine : str
        A registered engine (:data:`~.engines.ENGINES`) or ``"path/to/file.py:ClassName"``,
        resolved by the server.
    engine_kwargs : dict
        The engine's constructor arguments: arrays, scalars, strings,
        dataclasses (sent as dicts), and lists or dicts of them.
    python : str or list of str
        The Python executable of the other environment, or a command that runs
        one (``["apptainer", "exec", "fastscape.sif", "python"]``). It runs this
        module's file, so it must be able to read it.
    address : str or (host, port), optional
        Where the server listens: a socket path or a TCP address. By default
        a Unix socket in a new directory only this user can enter, or a free
        port on ``127.0.0.1`` where the platform refuses Unix sockets.
    timeout : float or None
        Seconds to wait for each reply (default :data:`REPLY_TIMEOUT`, an
        hour); ``None`` waits as long as the server lives. After a timeout
        the server is stopped.
    start_timeout : float
        Seconds to wait for the server to listen and authenticate.
    env : dict, optional
        The server's environment. By default this process's, without the
        variables an MPI launcher sets for its ranks and, unless ``python`` is
        this interpreter, without ``PYTHONPATH`` and ``PYTHONHOME``: give them
        to another environment in its command, e.g.
        ``["env", "PYTHONPATH=...", "/opt/lem-env/bin/python"]``. The server's
        stdin is the null device.

    Attributes
    ----------
    points, cells, fixed, node_area : ndarray
        The engine's triangulation, read once at the start.
    advects : bool
    geometry, radius
        The engine's, where the engine has them.
    address : str or (host, port)
        Where the server listens.

    Notes
    -----
    The server stops on :meth:`close`, when the client is garbage-collected,
    at exit, and when this process dies (its socket closes).
    """

    def __init__(self, engine, engine_kwargs=None, python=sys.executable, address=None,
                 timeout=REPLY_TIMEOUT, start_timeout=60.0, env=None):
        interpreter = [python] if isinstance(python, str) else list(python)
        command = interpreter + [os.path.abspath(__file__), "serve", "--engine", engine,
                                 "--authkey-env", AUTHKEY_VARIABLE]
        if address is not None:
            command += ["--address", address if isinstance(address, str) else f"{address[0]}:{address[1]}"]
        if env is None:
            env = {key: value for key, value in os.environ.items()
                   if not key.startswith(_MPI_LAUNCHER_PREFIXES) and key not in _MPI_LAUNCHER_VARIABLES}
            if not _is_this_python(interpreter):
                env = {key: value for key, value in env.items() if key not in _PACKAGE_PATH_VARIABLES}
        authkey = os.urandom(32)
        env = dict(env, **{AUTHKEY_VARIABLE: authkey.hex()})

        self.engine_name = engine
        self.timeout = timeout
        deadline = time.monotonic() + start_timeout
        # unbuffered, so that select() sees every line the server has written
        self._process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, env=env,
                                         bufsize=0)
        try:
            self.address = _read_address(self._process, start_timeout)
            self._socket = _connect(self.address, authkey, max(deadline - time.monotonic(), 0.0))
        except BaseException:
            self._process.kill()
            self._process.wait()
            raise
        finally:
            self._process.stdout.close()
        self._stop = weakref.finalize(self, _stop_server, self._process, self._socket)

        try:
            static = self._call("start", **(engine_kwargs or {}))
        except BaseException:
            self.close()
            raise
        self.points = static["points"]
        self.cells = static["cells"]
        self.fixed = static["fixed"]
        self.node_area = static["node_area"]
        self.advects = static["advects"]
        # only what the engine has: RootLEM reads them with getattr and its own defaults
        if static["geometry"] is not None:
            self.geometry = static["geometry"]
        if static["radius"] is not None:
            self.radius = static["radius"]

    def _call(self, method, **arguments):
        if not self._stop.alive:
            raise RemoteEngineError(f"the {self.engine_name!r} engine server has been stopped")
        request = _pack({"method": method, "arguments": arguments})
        try:
            self._socket.settimeout(self.timeout)
            _send(self._socket, request)
            reply = _receive(self._socket)
        except socket.timeout:
            self._process.kill()
            self.close()
            raise TimeoutError(f"no reply to {method!r} from the {self.engine_name!r} engine server "
                               f"within {self.timeout} s; it has been stopped") from None
        except (EOFError, OSError) as error:
            self.close()
            raise RemoteEngineError(f"lost the {self.engine_name!r} engine server during {method!r} "
                                    f"(exit code {self._process.returncode}); see its stderr") from error
        if "error" in reply:
            raise RemoteEngineError(f"{reply['error']}\n\nRemote traceback (engine server):\n"
                                    f"{reply['traceback']}")
        return reply["result"]

    @property
    def elevation(self):
        """The nodal elevations (a copy)."""
        return self._call("elevation")

    def set_elevation(self, h):
        """Replace the nodal elevations."""
        self._call("set_elevation", h=np.asarray(h, dtype=float).reshape(-1))

    def run(self, dt):
        """Run the surface processes over ``dt``; return the engine's budget."""
        return self._call("run", dt=float(dt))

    def advect(self, v_h, dt):
        """Advect the topography with the horizontal velocity ``v_h`` over ``dt`` (engines that advect)."""
        self._call("advect", v_h=np.asarray(v_h, dtype=float), dt=float(dt))

    def output_fields(self):
        """What the engine records at its nodes, for the output."""
        return self._call("output_fields")

    def remote_modules(self):
        """The names of the modules imported in the server process."""
        return self._call("modules")

    def close(self):
        """Stop the server (no effect if it has stopped)."""
        self._stop()


if __name__ == "__main__":
    main()
