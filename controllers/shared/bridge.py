"""
bridge.py
What:  Lets Python use the C++ controllers, figure 8 and gate. See bridge.hpp for the C++ side.
Core:  none
Shell: find_library, Run (it holds one running C++ object)
"""

import ctypes
import os
from pathlib import Path

import numpy as np

NAME = "libbroken_elbow.so"
FLOATS = ctypes.POINTER(ctypes.c_double)


def find_library() -> Path:
    """
    Purpose:    Finds the compiled C++ code.
    Input:      None. BROKEN_ELBOW_LIB, if set, wins.
    Output:     Path to the library.
    Complexity: O(1).
    Hazards:    FileNotFoundError if the project has not been built yet.
    """
    installed = Path("/opt/colcon/install/broken_elbow/lib")
    folder = Path(os.environ.get("BROKEN_ELBOW_LIB", installed))
    # CONTRACT
    if not (folder / NAME).exists():
        raise FileNotFoundError(f"{folder / NAME} is missing: run 'colcon build' first")
    return folder / NAME


def _load():
    library = ctypes.CDLL(str(find_library()))
    library.elbow_open.restype = ctypes.c_void_p
    library.elbow_open.argtypes = [ctypes.c_char_p] * 3
    library.elbow_close.argtypes = [ctypes.c_void_p]
    library.elbow_error.restype = ctypes.c_char_p
    library.elbow_log_header.restype = ctypes.c_char_p
    library.elbow_target.argtypes = [ctypes.c_void_p, ctypes.c_double, FLOATS]
    library.elbow_snap_time.restype = ctypes.c_double
    library.elbow_snap_time.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    library.elbow_command.argtypes = [
        ctypes.c_void_p, FLOATS, FLOATS, ctypes.c_double, ctypes.c_int, ctypes.c_double, FLOATS,
    ]  # fmt: skip
    library.elbow_gate.argtypes = [
        ctypes.c_void_p, FLOATS, ctypes.c_double, ctypes.c_int, ctypes.c_int, FLOATS, FLOATS,
    ]  # fmt: skip
    return library


def log_header() -> str:
    """
    Purpose:    Column names that the C++ referee writes, so a test can compare them with ours.
    Input:      None.
    Output:     str, names joined by commas.
    Complexity: O(1).
    Hazards:    FileNotFoundError if the project has not been built yet.
    """
    return _load().elbow_log_header().decode()


def _floats(array):
    return array.ctypes.data_as(FLOATS)


class Run:
    """One running C++ controller, with its figure 8 and its gate."""

    def __init__(self, controller: str, params_path, urdf: str):
        """
        Purpose:    Starts a C++ controller.
        Input:      controller, e.g. "lqr", or "none" for figure 8 and gate only.
                    params_path to the numbers. urdf str, the arm the controller believes in.
        Output:     None.
        Complexity: O(file size).
        Hazards:    RuntimeError with the C++ message if it can't start.
        """
        self._library = _load()
        self._handle = self._library.elbow_open(
            controller.encode(), str(params_path).encode(), urdf.encode()
        )
        if not self._handle:
            raise RuntimeError(self._library.elbow_error().decode())

    def __del__(self):
        """
        Purpose:    Frees the C++ side when Python is done with it.
        Input:      None.
        Output:     None.
        Complexity: O(1).
        Hazards:    None.
        """
        if getattr(self, "_handle", None):
            self._library.elbow_close(self._handle)
            self._handle = None

    def _check(self, result):
        if result < 0:
            raise RuntimeError(self._library.elbow_error().decode())
        return result

    def target(self, time: float) -> np.ndarray:
        """
        Purpose:    Where the arm should be.
        Input:      time s.
        Output:     (3, 4): angles rad, speeds rad/s, accelerations rad/s^2.
        Complexity: O(1).
        Hazards:    None.
        """
        out = np.empty((3, 4))
        self._check(self._library.elbow_target(self._handle, time, _floats(out)))
        return out

    def snap_time(self, spot: str) -> float:
        """
        Purpose:    When the elbow dies.
        Input:      spot: "edge", "crossing" or "centre".
        Output:     s since the start.
        Complexity: O(1).
        Hazards:    RuntimeError for any other word.
        """
        return self._check(self._library.elbow_snap_time(self._handle, spot.encode()))

    def command(self, q, dq, time: float, failed: bool, dt: float) -> np.ndarray:
        """
        Purpose:    Asks the C++ controller for torque.
        Input:      q (4,) rad. dq (4,) rad/s. time s. failed, True after the snap. dt s.
        Output:     (4,) N m, before the gate.
        Complexity: O(1).
        Hazards:    Call it once per step: some controllers learn or add up over time.
        """
        out = np.empty(4)
        q, dq = np.ascontiguousarray(q, dtype=float), np.ascontiguousarray(dq, dtype=float)
        self._check(
            self._library.elbow_command(
                self._handle, _floats(q), _floats(dq), time, int(failed), dt, _floats(out)
            )
        )
        return out

    def gate(self, asked, time: float, failed: bool, pushed: bool):
        """
        Purpose:    The same gate that Gazebo uses.
        Input:      asked (4,) N m. time s. failed and pushed bool.
        Output:     given (4,) N m from the motors, felt (4,) N m with the outside push added.
        Complexity: O(1).
        Hazards:    RuntimeError if asked is not a number.
        """
        given, felt = np.empty(4), np.empty(4)
        asked = np.ascontiguousarray(asked, dtype=float)
        self._check(
            self._library.elbow_gate(
                self._handle, _floats(asked), time, int(failed), int(pushed),
                _floats(given), _floats(felt),
            )  # fmt: skip
        )
        return given, felt
