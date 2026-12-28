from __future__ import annotations

import csv
import importlib
import io
import tarfile
import tempfile
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

import numpy as np
from PIL import Image

from hs2p.configs.loader import DEFAULT_JPEG_BACKEND
from hs2p.configs.models import FilterConfig
from hs2p.tiling.result import TilingResult
from hs2p.tile_qc import filter_coordinate_tiles, needs_pixel_qc
from hs2p.fileops import (
    is_flattened_annotation,
    promote_temp_file,
    validate_annotation_name,
)
from hs2p.wsi import iter_tile_records_from_result, open_reader_for_result
from hs2p.wsi.reader import BatchRegionReader
from hs2p.wsi.streaming.regions import PlannedTileView


def _load_jpeg_backend(jpeg_backend: str) -> Any | None:
    if jpeg_backend == "pil":
        return None
    if jpeg_backend != "turbojpeg":
        raise ValueError(f"Unsupported jpeg_backend: {jpeg_backend}")
    try:
        return importlib.import_module("turbojpeg")
    except ModuleNotFoundError as exc:
        if exc.name != "turbojpeg":
            raise
        raise ImportError(
            "JPEG backend 'turbojpeg' requires the optional PyTurboJPEG "
            "dependency; install it with pip install 'hs2p[turbojpeg]'."
        ) from exc


def _annotation_tar_stem(sample_id: str, annotation: str | None) -> str:
    if is_flattened_annotation(annotation):
        return f"{sample_id}.tiles"
    return f"{sample_id}.{annotation}.tiles"


def _format_tar_member_name(tile_index: int) -> str:
    return f"{int(tile_index):06d}.jpg"


def _apply_qc_filtering_to_result(
    *,
    result: TilingResult,
    filter_params: FilterConfig,
    num_workers: int,
    gpu_decode: bool = False,
) -> TilingResult:
    with open_reader_for_result(result, gpu_decode=gpu_decode) as slide:
        batch_read_windows = None
        if isinstance(slide, BatchRegionReader):
            batch_read_windows = (
                lambda locations, size, level, workers: slide.read_regions(
                    locations,
                    level,
                    size,
                    num_workers=workers,
                )
            )
        keep_flags = filter_coordinate_tiles(
            coord_candidates=np.column_stack((result.x, result.y)),
            keep_flags=np.ones(len(result.x), dtype=np.uint8),
            level_dimensions=slide.level_dimensions,
            level_downsamples=slide.level_downsamples,
            requested_tile_size_px=result.requested_tile_size_px,
            requested_spacing_um=result.requested_spacing_um,
            base_spacing_um=result.base_spacing_um,
            tolerance=result.tolerance,
            filter_params=filter_params,
            read_window=lambda x, y, width, height, level: slide.read_region(
                (x, y),
                level,
                (width, height),
            ),
            batch_read_windows=batch_read_windows,
            num_workers=num_workers,
            source_label=str(result.image_path),
        )
    keep = np.asarray(keep_flags, dtype=bool)
    tiles = result.tiles
    if int(keep.sum()) != len(result.x):
        tiles = replace(
            result.tiles,
            x=result.x[keep],
            y=result.y[keep],
            tissue_fractions=result.tissue_fractions[keep],
            tile_index=np.arange(int(keep.sum()), dtype=np.int32),
        )

    return replace(
        result,
        tiles=tiles,
        filter_white=filter_params.filter_white,
        filter_black=filter_params.filter_black,
        white_threshold=filter_params.white_threshold,
        black_threshold=filter_params.black_threshold,
        fraction_threshold=filter_params.fraction_threshold,
        filter_grayspace=filter_params.filter_grayspace,
        grayspace_saturation_threshold=filter_params.grayspace_saturation_threshold,
        grayspace_fraction_threshold=filter_params.grayspace_fraction_threshold,
        filter_blur=filter_params.filter_blur,
        blur_threshold=filter_params.blur_threshold,
        qc_spacing_um=filter_params.qc_spacing_um,
    )


def _encode_tile(
    tile_arr: np.ndarray,
    *,
    target_size_px: int | None,
    jpeg_quality: int,
    turbojpeg: Any | None,
    jpeg_encoder: Any | None,
) -> bytes:
    """Resize one tile to ``target_size_px`` (``None`` keeps its size) and encode it."""
    # Tiles cropped from a grouped read are strided views, which Pillow serialises pixel by
    # pixel while holding the GIL. One contiguous copy is far cheaper and lets threads run.
    tile_arr = np.ascontiguousarray(tile_arr[:, :, :3])
    if target_size_px is not None:
        img = Image.fromarray(tile_arr).convert("RGB")
        img = img.resize(
            (target_size_px, target_size_px),
            resample=Image.Resampling.BILINEAR,
        )
        tile_arr = np.asarray(img)

    if turbojpeg is not None:
        assert jpeg_encoder is not None
        return jpeg_encoder.encode(
            tile_arr,
            quality=jpeg_quality,
            pixel_format=turbojpeg.TJPF_RGB,
            jpeg_subsample=turbojpeg.TJSAMP_420,
        )
    buf = io.BytesIO()
    Image.fromarray(tile_arr).convert("RGB").save(
        buf, format="JPEG", quality=jpeg_quality
    )
    return buf.getvalue()


def _iter_encoded_tiles(
    tile_records: Iterator[PlannedTileView],
    *,
    encode: Callable[[np.ndarray], bytes],
    num_workers: int,
    phase_recorder: Any | None,
) -> Iterator[tuple[PlannedTileView, bytes]]:
    """Yield each tile with its JPEG bytes, in read order.

    With several workers, tiles are resized and encoded on threads (Pillow and TurboJPEG
    release the GIL) while the caller's thread reads ahead. At most two tiles per worker
    are in flight, which bounds memory. Phases record the time the caller's thread spends
    on each, so read, encode and write never overlap and sum to at most the wall time.
    """

    def _read_next() -> PlannedTileView | None:
        start = time.perf_counter()
        record = next(tile_records, None)
        if record is not None and phase_recorder is not None:
            phase_recorder.record("read", time.perf_counter() - start, tile_count=1)
        return record

    def _timed(get_bytes: Callable[[], bytes]) -> bytes:
        start = time.perf_counter()
        jpeg_bytes = get_bytes()
        if phase_recorder is not None:
            phase_recorder.record(
                "encode",
                time.perf_counter() - start,
                tile_count=1,
                jpeg_bytes=len(jpeg_bytes),
            )
        return jpeg_bytes

    if num_workers <= 1:
        while (record := _read_next()) is not None:
            tile_arr = record.tile_arr
            yield record, _timed(lambda: encode(tile_arr))
        return

    pending: deque = deque()
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        try:
            while (record := _read_next()) is not None:
                pending.append((record, executor.submit(encode, record.tile_arr)))
                if len(pending) >= 2 * num_workers:
                    done, future = pending.popleft()
                    yield done, _timed(future.result)
            while pending:
                done, future = pending.popleft()
                yield done, _timed(future.result)
        finally:
            for _, future in pending:
                future.cancel()


def extract_tiles_to_tar(
    result: TilingResult,
    output_dir: Path,
    *,
    annotation: str | None = None,
    jpeg_quality: int = 90,
    jpeg_backend: str = DEFAULT_JPEG_BACKEND,
    supertile_sizes: Sequence[int] | None = None,
    tiles_dir: Path | None = None,
    filter_params: FilterConfig | None = None,
    num_workers: int = 4,
    gpu_decode: bool = False,
    phase_recorder: Any | None = None,
) -> tuple[Path, TilingResult]:
    from hs2p.artifacts import _annotation_tiles_dir

    validate_annotation_name(annotation)
    validate_annotation_name(result.annotation)
    jpeg_backend = str(jpeg_backend)
    turbojpeg = _load_jpeg_backend(jpeg_backend)
    _jpeg_encoder = turbojpeg.TurboJPEG() if turbojpeg is not None else None

    tiles_dir = Path(tiles_dir) if tiles_dir is not None else _annotation_tiles_dir(output_dir, annotation)
    tiles_dir.mkdir(parents=True, exist_ok=True)
    stem = _annotation_tar_stem(result.sample_id, annotation)
    tar_path = tiles_dir / f"{stem}.tar"
    manifest_path = tiles_dir / f"{stem}.manifest.csv"

    if filter_params is not None and needs_pixel_qc(filter_params):
        result = _apply_qc_filtering_to_result(
            result=result,
            filter_params=filter_params,
            num_workers=num_workers,
            gpu_decode=gpu_decode,
        )

    kept_indices: list[int] = []

    temp_tar_path: Path | None = None
    temp_manifest_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            suffix=".tar", dir=tiles_dir, delete=False
        ) as tmp:
            temp_tar_path = Path(tmp.name)
        with tempfile.NamedTemporaryFile(
            suffix=".manifest.csv", dir=tiles_dir, delete=False, mode="w", newline=""
        ) as tmp_manifest:
            temp_manifest_path = Path(tmp_manifest.name)

        with (
            tarfile.open(temp_tar_path, "w") as tf,
            temp_manifest_path.open("w", newline="") as manifest_handle,
        ):
            manifest_writer = csv.DictWriter(
                manifest_handle,
                fieldnames=["tile_index", "x", "y"],
            )
            manifest_writer.writeheader()
            tile_records = iter_tile_records_from_result(
                result=result,
                num_workers=num_workers,
                gpu_decode=gpu_decode,
                supertile_sizes=supertile_sizes,
            )
            resizes = result.read_tile_size_px != result.requested_tile_size_px
            encoded_tiles = _iter_encoded_tiles(
                tile_records,
                encode=partial(
                    _encode_tile,
                    target_size_px=result.requested_tile_size_px if resizes else None,
                    jpeg_quality=jpeg_quality,
                    turbojpeg=turbojpeg,
                    jpeg_encoder=_jpeg_encoder,
                ),
                num_workers=int(num_workers),
                phase_recorder=phase_recorder,
            )
            # On an error, stop the encoding threads first, then close the slide they read from.
            with closing(tile_records), closing(encoded_tiles):
                for record, jpeg_bytes in encoded_tiles:
                    tile_index = int(result.tile_index[record.tile_index])
                    write_start = time.perf_counter()
                    info = tarfile.TarInfo(name=_format_tar_member_name(tile_index))
                    info.size = len(jpeg_bytes)
                    tf.addfile(info, io.BytesIO(jpeg_bytes))
                    write_duration = time.perf_counter() - write_start
                    if phase_recorder is not None:
                        phase_recorder.record("write", write_duration, tile_count=1)

                    manifest_writer.writerow(
                        {"tile_index": tile_index, "x": int(record.x), "y": int(record.y)}
                    )
                    kept_indices.append(record.tile_index)

        promote_temp_file(temp_path=temp_tar_path, target_path=tar_path)
        temp_tar_path = None
        promote_temp_file(temp_path=temp_manifest_path, target_path=manifest_path)
        temp_manifest_path = None
    finally:
        if temp_tar_path is not None:
            temp_tar_path.unlink(missing_ok=True)
        if temp_manifest_path is not None:
            temp_manifest_path.unlink(missing_ok=True)

    if len(kept_indices) == len(result.x):
        return tar_path, result

    kept = np.asarray(sorted(kept_indices), dtype=np.int64)
    filtered_result = replace(
        result,
        tiles=replace(
            result.tiles,
            x=result.x[kept],
            y=result.y[kept],
            tissue_fractions=result.tissue_fractions[kept],
            tile_index=np.arange(len(kept), dtype=np.int32),
        ),
    )
    return tar_path, filtered_result


__all__ = [
    "_annotation_tar_stem",
    "_apply_qc_filtering_to_result",
    "extract_tiles_to_tar",
]
