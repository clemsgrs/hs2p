import json
import sys
from dataclasses import replace

import numpy as np
import pytest

from hs2p.api import (
    DEFAULT_MASK_SAMPLING,
    FilterConfig,
    SlideSpec,
    TilingConfig,
    save_tiling_result,
    tile_slide,
)
from hs2p.wsi.reader import open_slide, resolve_mask_backend

tifffile = pytest.importorskip("tifffile")


@pytest.fixture
def sparse_mask(tmp_path):
    path = tmp_path / "sparse-mask.tif"
    tissue = np.ones((32, 32), dtype=np.uint8)
    with tifffile.TiffWriter(path, bigtiff=True) as tif:
        for level, (side, segments) in enumerate(
            (
                (128, [tissue, tissue, None, None] * 4),
                (64, [tissue, None] * 2),
                (32, [np.pad(tissue[:, :16], ((0, 0), (0, 16)))]),
            )
        ):
            tif.write(
                iter(segments),
                shape=(side, side),
                dtype=np.uint8,
                tile=(32, 32),
                photometric="minisblack",
                subfiletype=int(level > 0),
                resolution=(10000 >> level,) * 2,
                resolutionunit="CENTIMETER",
            )
    return path


def test_auto_preserves_stored_labels_beside_unwritten_tiles(sparse_mask):
    selection = resolve_mask_backend("auto", mask_path=sparse_mask)
    with open_slide(sparse_mask, selection.backend, require_spacing=False) as reader:
        assert reader.level_count == 3
        for level, side in enumerate((128, 64, 32)):
            labels = reader.read_level(level)
            if labels.ndim == 3:
                labels = labels[..., 0]
            expected = np.zeros((side, side), dtype=np.uint8)
            expected[:, : side // 2] = 1
            np.testing.assert_array_equal(labels, expected, err_msg=f"level {level}")


def test_tiling_keeps_the_tissue_half_of_a_sparse_mask(sparse_mask, tmp_path):
    from PIL import Image

    slide_path = tmp_path / "slide.png"
    Image.new("RGB", (128, 128), color=(120, 120, 120)).save(slide_path)
    result = tile_slide(
        SlideSpec(
            sample_id="s",
            image_path=slide_path,
            mask_path=sparse_mask,
            spacing_at_level_0=1.0,
        ),
        tiling=TilingConfig(
            requested_spacing_um=1.0,
            requested_tile_size_px=32,
            tolerance=0.01,
            overlap=0,
            backend="pil",
            mask_backend="auto",
        ),
        masks=replace(DEFAULT_MASK_SAMPLING, min_coverage={"tissue": 0.5}),
        filtering=FilterConfig(a_t=0, a_h=0),
        num_workers=1,
    )
    artifact = save_tiling_result(result, output_dir=tmp_path / "out")
    provenance = json.loads(artifact.coordinates_meta_path.read_text())["provenance"]
    assert provenance["requested_mask_backend"] == "auto"
    assert provenance["mask_backend"] == "tifffile"
    assert sorted(zip(result.x.tolist(), result.y.tolist())) == [
        (0, 0),
        (0, 32),
        (0, 64),
        (0, 96),
        (32, 0),
        (32, 32),
        (32, 64),
        (32, 96),
    ]


def test_auto_detects_unwritten_tiles_only_in_a_reduced_subifd(tmp_path):
    path = tmp_path / "subifd.tif"
    tissue = np.ones((32, 32), np.uint8)
    with tifffile.TiffWriter(path, byteorder=">") as tif:
        tif.write(np.ones((64, 128), np.uint8), tile=(32, 32), subifds=1)
        tif.write(
            iter([tissue, None]),
            shape=(32, 64),
            dtype=np.uint8,
            tile=(32, 32),
            subfiletype=1,
            photometric="minisblack",
        )

    selection = resolve_mask_backend("auto", mask_path=path)
    assert selection.backend == "tifffile"
    assert "directory 1" in selection.reason


def test_auto_detects_unwritten_strips(tmp_path):
    imagecodecs = pytest.importorskip("imagecodecs")
    path = tmp_path / "strips.tif"
    tissue = imagecodecs.lzw_encode(bytes([1]) * 2048)
    tifffile.imwrite(
        path,
        iter([tissue, b""]),
        shape=(64, 64),
        dtype=np.uint8,
        rowsperstrip=32,
        compression="lzw",
        photometric="minisblack",
    )

    assert resolve_mask_backend("auto", mask_path=path).backend == "tifffile"


def test_sparse_mask_uses_openslide_when_tifffile_is_missing(sparse_mask, monkeypatch):
    pytest.importorskip("openslide")
    monkeypatch.setitem(sys.modules, "tifffile", None)
    selection = resolve_mask_backend("auto", mask_path=sparse_mask)

    assert selection.backend == "openslide"
    assert selection.tried == ("tifffile", "openslide")
    with open_slide(sparse_mask, selection.backend, require_spacing=False) as reader:
        np.testing.assert_array_equal(reader.read_level(1)[0, [0, 32], 0], [1, 0])


def test_sparse_mask_requires_a_safe_reader(sparse_mask, monkeypatch):
    for module in ("tifffile", "openslide"):
        monkeypatch.setitem(sys.modules, module, None)
    with pytest.raises(RuntimeError, match=r"sparse-mask.tif.*hs2p\[tifffile\]"):
        resolve_mask_backend("auto", mask_path=sparse_mask)


def test_explicit_cucim_does_not_clear_stored_labels_beside_unwritten_tiles(
    sparse_mask,
):
    pytest.importorskip("cucim")
    with open_slide(sparse_mask, "cucim", require_spacing=False) as reader:
        # A future cuCIM may decode the sparse window correctly.
        try:
            labels = reader.read_level(1)
        except RuntimeError as error:
            assert "sparse-mask.tif" in str(error)
            assert "level=1" in str(error)
        else:
            np.testing.assert_array_equal(labels[0, [0, 32], 0], [1, 0])


@pytest.mark.parametrize("backend", ["cucim", "auto"])
def test_cucim_raises_on_a_truncated_stored_tile(tmp_path, backend):
    pytest.importorskip("cucim")
    path = tmp_path / "truncated.tif"
    tifffile.imwrite(path, np.ones((32, 64), np.uint8), tile=(32, 32))
    with tifffile.TiffFile(path) as tif:
        second_tile = tif.pages[0].dataoffsets[1]
    with path.open("r+b") as handle:
        handle.truncate(second_tile + 4)

    with pytest.raises(RuntimeError, match=r"truncated.tif.*level=0.*size=\(64, 32\)"):
        selected = resolve_mask_backend(backend, mask_path=path)
        with open_slide(path, selected.backend, require_spacing=False) as reader:
            reader.read_region((0, 0), 0, (64, 32))


@pytest.mark.parametrize("shape", [(32, 32), (32, 32, 4)])
def test_cucim_accepts_genuine_black_and_transparent_windows(tmp_path, shape):
    pytest.importorskip("cucim")
    path = tmp_path / "empty.tif"
    tifffile.imwrite(path, np.zeros(shape, np.uint8), tile=(32, 32))
    with open_slide(path, "cucim", require_spacing=False) as reader:
        np.testing.assert_array_equal(
            reader.read_level(0), np.zeros((32, 32, 3), np.uint8)
        )


@pytest.mark.parametrize("rgb_shape", [(16, 32, 3), (32, 64, 3)])
def test_cucim_checks_the_failed_level_even_with_an_rgb_page(tmp_path, rgb_shape):
    pytest.importorskip("cucim")
    path = tmp_path / "mixed.tif"
    with tifffile.TiffWriter(path) as tif:
        tif.write(
            iter([np.ones((32, 32), np.uint8), None]),
            shape=(32, 64),
            dtype=np.uint8,
            tile=(32, 32),
        )
        tif.write(
            np.ones(rgb_shape, np.uint8),
            tile=(16, 16),
            photometric="rgb",
            subfiletype=1,
        )
    with open_slide(path, "cucim", require_spacing=False) as reader:
        with pytest.raises(RuntimeError, match=r"mixed.tif.*level=0"):
            reader.read_level(0)
