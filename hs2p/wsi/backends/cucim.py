import faulthandler
import importlib
import os
import sys
import threading
import weakref
from functools import cached_property
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np

from hs2p.wsi.backends.common import (
    paste_region,
    resolve_level0_spacing,
    resolve_padded_read_bounds,
)
from hs2p.wsi.geometry import compute_level_spacings
from hs2p.wsi.tiff_header import TiffSampleFormat, read_tiff_sample_formats


# Read once, as of hs2p's import: a program may set it later for its child processes,
# which does not turn faulthandler on in this one. A value set before hs2p is imported is
# still taken for a startup option.
_PYTHONFAULTHANDLER_AT_IMPORT = os.environ.get("PYTHONFAULTHANDLER")


def _faulthandler_enabled_at_startup() -> bool:
    """Whether the interpreter's options turn faulthandler on at startup, on fd 2.

    ``PYTHONFAULTHANDLER`` is read as of hs2p's import, not from the live environment.
    """
    return bool(
        sys.flags.dev_mode
        or "faulthandler" in sys._xoptions
        or (not sys.flags.ignore_environment and _PYTHONFAULTHANDLER_AT_IMPORT)
    )


class _FaulthandlerFile:
    """The duplicate of stderr as a file object, so that a weak reference can watch it.

    ``faulthandler.enable`` calls its ``fileno()`` and ``flush()``, and nothing else.
    """

    def __init__(self, fd: int):
        self._fd = fd

    def fileno(self) -> int:
        return self._fd

    def flush(self) -> None:
        pass


class _suppress_native_stderr:
    """Context manager that silences native (C/C++) stderr output.

    cuCIM's cuFile/cuInit layers print warnings like ``cuInit Failed`` and
    ``cuFile initialization failed`` directly to file-descriptor 2.  No
    Python-level logging filter can catch these, so we temporarily point
    fd 2 at ``/dev/null`` and restore it on exit.

    A process that dies of a signal in here, as cuFile's assertion aborts it,
    would leave nothing on stderr, faulthandler output included (#278). Python
    cannot report the file faulthandler writes to, so what happens to it
    depends on how it was turned on:

    - off: while fd 2 is redirected, it writes to a duplicate of the real
      stderr, which names a fatal signal with the Python traceback; it is
      turned off again on exit;
    - on at startup (``-X faulthandler``, ``PYTHONFAULTHANDLER`` as of hs2p's
      import, development mode), which aims it at fd 2: the same, then it is
      put back on fd 2;
    - on in any other way (pytest's plugin, an application's crash log): it
      is left alone. If it writes to fd 2, a dump in here goes to
      ``/dev/null``.

    A tool that re-aimed faulthandler before the outermost context, in a
    process started with one of those options, is taken for the startup case,
    and its file is replaced: in here by the stderr found on entry, and after
    the last exit by fd 2. The native message itself always goes to
    ``/dev/null``.

    A change made to faulthandler while a context is open, such as another
    thread enabling it on its own crash log, is kept: the last exit undoes
    hs2p's handler only while it is still the one installed. faulthandler
    holds the only reference to the file object it was last enabled on and
    drops it at the next ``enable`` or ``disable``, so a weak reference to
    hs2p's ``_FaulthandlerFile`` tells. Code that checks
    ``faulthandler.is_enabled()`` in here still sees hs2p's handler, so an
    ``if not faulthandler.is_enabled(): faulthandler.enable()`` is skipped.

    Contexts nest (the batched streaming reads wrap the reader's own) and may
    overlap across threads, so the redirect is shared: the outermost context
    saves the real stderr and the last one to exit restores it. An inner
    context never takes ``/dev/null`` for the real stderr.
    """

    _lock = threading.Lock()
    _depth = 0
    _stderr_fd = -1
    _devnull_fd = -1
    _faulthandler_was_enabled = False
    _reaims_faulthandler = False
    _faulthandler_file = None  # weak reference to the _FaulthandlerFile hs2p enabled

    def __enter__(self):
        cls = _suppress_native_stderr
        with cls._lock:
            if cls._depth == 0:
                cls._faulthandler_was_enabled = faulthandler.is_enabled()
                cls._reaims_faulthandler = (
                    not cls._faulthandler_was_enabled
                    or _faulthandler_enabled_at_startup()
                )
                cls._devnull_fd = os.open(os.devnull, os.O_WRONLY)
                cls._stderr_fd = os.dup(2)
                if cls._reaims_faulthandler:
                    faulthandler_file = _FaulthandlerFile(cls._stderr_fd)
                    faulthandler.enable(file=faulthandler_file, all_threads=True)
                    cls._faulthandler_file = weakref.ref(faulthandler_file)
                    del faulthandler_file  # faulthandler now holds the only reference
                os.dup2(cls._devnull_fd, 2)
            cls._depth += 1
        return self

    def __exit__(self, *exc):
        cls = _suppress_native_stderr
        with cls._lock:
            cls._depth -= 1
            if cls._depth == 0:
                os.dup2(cls._stderr_fd, 2)
                # Undo hs2p's handler only while it is still installed: a dead reference
                # means something else enabled or disabled faulthandler in the meantime.
                if cls._reaims_faulthandler and cls._faulthandler_file() is not None:
                    if cls._faulthandler_was_enabled:
                        # Back on fd 2, where the interpreter enabled it at startup.
                        faulthandler.enable(file=2, all_threads=True)
                    else:
                        faulthandler.disable()
                # Either way, faulthandler no longer writes to the duplicate.
                os.close(cls._stderr_fd)
                os.close(cls._devnull_fd)
        return False


CUCIM_SUPPORTED_SUFFIXES = {".svs", ".tif", ".tiff"}

# Importing cuCIM loads NVIDIA cuFile, which starts a thread pool for each visible GPU and
# aborts the process (``CUFileThreadPoolWorker::run(): Assertion `0' failed``) when one GPU
# is too full for a worker to get a CUDA context (#278). Slide reads never go through
# cuFile: cuCIM's TIFF reader uses ``pread``. The shipped config holds one key,
# ``{"execution": {"max_io_threads": 0}}``, which turns the pool off; cuFile applies a
# partial config over its defaults. A ``CUFILE_ENV_PATH_JSON`` the user set is kept.
CUFILE_CONFIG_PATH = Path(__file__).with_name("cufile.json")
# Held from the check of ``CUFILE_ENV_PATH_JSON`` to its rollback, around the cuCIM import:
# otherwise a thread whose import fails takes the variable back while another thread, which
# found it set, imports cuCIM without it. Reentrant, so code that runs mid-import on the same
# thread (a signal handler, a finalizer) and opens a reader cannot deadlock on it.
_CUFILE_CONFIG_LOCK = threading.RLock()


def _replace_locks_after_fork() -> None:
    """In a forked child, replace both locks, which a thread absent from it may hold.

    The suppression's depth and saved fds are kept: the forking thread's open contexts
    still exit in the child and need them, and one shared count cannot tell those from
    another thread's, which never exit there. A child forked while another thread is in a
    suppressed call keeps fd 2 on ``/dev/null``.
    """
    global _CUFILE_CONFIG_LOCK
    _CUFILE_CONFIG_LOCK = threading.RLock()
    _suppress_native_stderr._lock = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_replace_locks_after_fork)


def supports_cucim_path(path: str | Path) -> bool:
    return Path(path).suffix.lower() in CUCIM_SUPPORTED_SUFFIXES


def _as_rgb_uint8(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    if arr.shape[-1] >= 4:
        arr = arr[..., :3]
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating):
            max_value = float(np.nanmax(arr)) if arr.size else 0.0
            if max_value <= 1.0:
                arr = np.clip(arr, 0.0, 1.0) * 255.0
            else:
                arr = np.clip(arr, 0.0, 255.0)
        arr = arr.astype(np.uint8)
    return arr


def _extract_spacing_from_metadata(metadata: dict[str, Any]) -> float | None:
    for entry in metadata.values():
        if not isinstance(entry, dict):
            continue
        if "MPP" in entry:
            return float(entry["MPP"])
        if "DICOM_PIXEL_SPACING" in entry:
            spacing = entry["DICOM_PIXEL_SPACING"]
            if isinstance(spacing, (list, tuple)):
                spacing = spacing[0]
            return float(spacing) * 1000.0
        spacing = entry.get("spacing")
        if spacing is None:
            continue
        if isinstance(spacing, (list, tuple)):
            spacing = spacing[0]
        units = entry.get("spacing_units")
        if isinstance(units, (list, tuple)):
            units = units[0]
        factor = {
            "mm": 1000.0,
            "millimeter": 1000.0,
            "millimeters": 1000.0,
            "cm": 10000.0,
            "centimeter": 10000.0,
            "centimeters": 10000.0,
            "um": 1.0,
            "micron": 1.0,
            "microns": 1.0,
            "micrometer": 1.0,
            "micrometers": 1.0,
        }.get(str(units).lower() if units is not None else "")
        if factor is not None:
            return float(spacing) * factor
    return None


class CuCIMClearedWindowError(RuntimeError):
    """cuSlide replaced a failed grayscale read with transparent black."""


class CuCIMReader:
    def __init__(
        self,
        path: str | Path,
        *,
        spacing_override: float | None = None,
        gpu_decode: bool = False,
        require_spacing: bool = True,
    ):
        if gpu_decode:
            os.environ["ENABLE_CUSLIDE2"] = "1"
        cu_image = None
        with _suppress_native_stderr():
            # cuFile reads the variable once, when cuCIM's library loads: set it before the
            # import, the only one in hs2p. It is process-wide (see CUFILE_CONFIG_PATH).
            with _CUFILE_CONFIG_LOCK:
                sets_cufile_config = "CUFILE_ENV_PATH_JSON" not in os.environ
                os.environ.setdefault("CUFILE_ENV_PATH_JSON", str(CUFILE_CONFIG_PATH))
                try:
                    # cuCIM's __init__ swallows a native load failure; it resurfaces here.
                    cu_image = importlib.import_module("cucim").CuImage
                except ImportError as exc:
                    raise ImportError(
                        "cucim is required for the cucim backend. "
                        "Install it with: pip install cucim-cuXX"
                    ) from exc
                finally:
                    if cu_image is None and sets_cufile_config:
                        # No CuImage class, whatever was raised: take the config back.
                        os.environ.pop("CUFILE_ENV_PATH_JSON", None)
            self._slide = cu_image(str(path))
        self._gpu_decode = bool(gpu_decode)
        self._path = path
        self._metadata = getattr(self._slide, "metadata", {}) or {}
        cucim_meta = (
            self._metadata.get("cucim", {}) if isinstance(self._metadata, dict) else {}
        )
        resolutions = (
            cucim_meta.get("resolutions", {}) if isinstance(cucim_meta, dict) else {}
        )
        self._level_dimensions = [
            (int(dim[0]), int(dim[1]))
            for dim in resolutions.get("level_dimensions", [])
        ]
        if not self._level_dimensions:
            shape = cucim_meta.get("shape", ())
            if len(shape) >= 2:
                self._level_dimensions = [(int(shape[1]), int(shape[0]))]
        self._level_downsamples = [
            (float(value), float(value))
            for value in resolutions.get("level_downsamples", [1.0])
        ]
        if len(self._level_downsamples) != len(self._level_dimensions):
            self._level_downsamples = [
                (
                    self._level_dimensions[0][0] / float(width),
                    self._level_dimensions[0][1] / float(height),
                )
                for width, height in self._level_dimensions
            ]
        self.native_spacing = _extract_spacing_from_metadata(self._metadata)
        self._spacing = resolve_level0_spacing(
            path=path,
            backend=self.backend_name,
            native_spacing=self.native_spacing,
            spacing_override=spacing_override,
            require_spacing=require_spacing,
        )
        # A source opened without spacing (``require_spacing=False``) has no level spacings.
        self._spacings = (
            []
            if self._spacing is None
            else compute_level_spacings(
                level0_spacing_um=self._spacing,
                level_downsamples=self._level_downsamples,
            )
        )

    @property
    def backend_name(self) -> str:
        return "cucim"

    @property
    def dimensions(self) -> tuple[int, int]:
        return self._level_dimensions[0]

    @property
    def spacing(self) -> float:
        return self._spacing

    @property
    def spacings(self) -> list[float]:
        return list(self._spacings)

    @property
    def level_count(self) -> int:
        return len(self._level_dimensions)

    @property
    def level_dimensions(self) -> list[tuple[int, int]]:
        return list(self._level_dimensions)

    @property
    def level_downsamples(self) -> list[tuple[float, float]]:
        return list(self._level_downsamples)

    # Both calls into ``CuImage.read_region`` name every argument as an explicit keyword
    # and never expand a dict: with cuCIM 26.06 on Python 3.11.0rc1, a
    # ``read_region(**kwargs)`` call segfaults the process on its eighth single read or
    # its second or third batched read (#281). An argument hs2p does not set gets
    # cuCIM's own default, ``num_workers=0`` and ``device="cpu"``.
    def _read_region(self, location, size, *, level: int, num_workers: int = 1):
        with _suppress_native_stderr():
            return self._slide.read_region(
                location=(int(location[0]), int(location[1])),
                size=(int(size[0]), int(size[1])),
                level=int(level),
                num_workers=int(num_workers) if num_workers > 1 else 0,
                device="cuda" if self._gpu_decode else "cpu",
            )

    @cached_property
    def _tiff_formats(self) -> tuple[TiffSampleFormat, ...]:
        return read_tiff_sample_formats(self._path) or ()

    def _decode_region(
        self, *, region: Any, level: int, location: tuple[int, int]
    ) -> np.ndarray:
        pixels = np.asarray(region)
        # Only cuSlide's RGBA path can clear a whole window on a failed TIFF read.
        # The RGB fast path never needs a second header read.
        if pixels.ndim != 3 or pixels.shape[-1] != 4:
            return _as_rgb_uint8(pixels)

        # Match by dimensions because cuCIM can reorder TIFF directories. Reject
        # sparse levels even if the auto probe happened to hit a stored tile.
        layouts = [
            fmt
            for fmt in self._tiff_formats
            if fmt.dimensions == self._level_dimensions[level]
        ]
        if any(fmt.has_unwritten_segments for fmt in layouts):
            raise RuntimeError(
                f"cuCIM cannot reliably decode sparse TIFF path={self._path}, "
                f"level={level} with unwritten tiles or strips. Use backend='auto'."
            )

        # A dense grayscale read must be opaque even for black pixels. Propagate
        # this failure through probing, while allowing genuine transparency.
        samples = {fmt.samples_per_pixel for fmt in layouts}
        if (
            1 in samples
            and samples <= {1, 3}
            and pixels.size
            and pixels[0, 0, 3] == 0
            and not pixels.any()
        ):
            raise CuCIMClearedWindowError(
                "cuCIM returned a cleared RGBA window for single-channel TIFF "
                f"path={self._path}, level={level}, location={location}, "
                f"size={(pixels.shape[1], pixels.shape[0])}. Check for damaged tiles or strips."
            )
        return _as_rgb_uint8(pixels)

    def read_level(self, level: int) -> np.ndarray:
        dims = self._level_dimensions[level]
        region = self._read_region((0, 0), dims, level=level)
        return self._decode_region(region=region, level=level, location=(0, 0))

    def read_region(
        self,
        location: tuple[int, int],
        level: int,
        size: tuple[int, int],
    ) -> np.ndarray:
        bounds = resolve_padded_read_bounds(
            location=location,
            size=size,
            level_dimensions=self._level_dimensions[level],
            downsample=float(self._level_downsamples[level][0]),
        )
        read_width, read_height = bounds.read_size
        if read_width <= 0 or read_height <= 0:
            return bounds.canvas

        region = self._decode_region(
            region=self._read_region(
                bounds.read_location, bounds.read_size, level=int(level)
            ),
            level=level,
            location=bounds.read_location,
        )
        return paste_region(
            canvas=bounds.canvas, region=region, paste_offset=bounds.paste_offset
        )

    def read_regions(
        self,
        locations: list[tuple[int, int]],
        level: int,
        size: tuple[int, int],
        *,
        num_workers: int | None = None,
    ) -> Iterable[np.ndarray]:
        requested_size = (int(size[0]), int(size[1]))
        bounds_per_location = [
            resolve_padded_read_bounds(
                location=location,
                size=requested_size,
                level_dimensions=self._level_dimensions[level],
                downsample=float(self._level_downsamples[level][0]),
            )
            for location in locations
        ]
        if any(
            bounds.read_size != requested_size or bounds.paste_offset != (0, 0)
            for bounds in bounds_per_location
        ):
            for location in locations:
                yield self.read_region(location, level, requested_size)
            return

        with _suppress_native_stderr():
            regions = self._slide.read_region(
                location=[(int(x), int(y)) for x, y in locations],
                size=requested_size,
                level=int(level),
                num_workers=max(1, int(num_workers or 1)),
                device="cuda" if self._gpu_decode else "cpu",
            )
        for bounds, region in zip(bounds_per_location, regions):
            arr = self._decode_region(
                region=region, level=level, location=bounds.read_location
            )
            yield paste_region(
                canvas=bounds.canvas, region=arr, paste_offset=bounds.paste_offset
            )

    def get_thumbnail(self, size: tuple[int, int]) -> np.ndarray:
        level = self.level_count - 1
        region = self.read_level(level)
        target_width, target_height = int(size[0]), int(size[1])
        if target_width <= 0 or target_height <= 0:
            return region
        scale = min(
            target_width / max(region.shape[1], 1),
            target_height / max(region.shape[0], 1),
        )
        width = max(1, int(round(region.shape[1] * scale)))
        height = max(1, int(round(region.shape[0] * scale)))
        return cv2.resize(region, (width, height), interpolation=cv2.INTER_AREA)

    def close(self) -> None:
        return None

    def __enter__(self) -> "CuCIMReader":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
