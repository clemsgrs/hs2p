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
from hs2p.mask import Mask, TissueLabels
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


def _write_sparse_samples(*, path, pixel, photometric, extrasamples=(), planar=False):
    if planar:
        shape = (len(pixel), 128, 128)
        planes = [np.full((64, 64), value, np.uint8) for value in pixel]
    else:
        shape = (128, 128, len(pixel))
        planes = [np.full((64, 64, len(pixel)), pixel, np.uint8)]
    tiles = [tile for plane in planes for tile in (plane, None, plane, None)]
    tifffile.imwrite(
        path,
        iter(tiles),
        shape=shape,
        dtype=np.uint8,
        tile=(64, 64),
        extrasamples=extrasamples,
        photometric=photometric,
        planarconfig="separate" if planar else "contig",
    )
    return path


@pytest.mark.parametrize(
    ("pixel", "photometric", "extrasamples", "planar", "backend"),
    [
        (None, "minisblack", (), False, "tifffile"),
        ((1, 255), "minisblack", ("unassalpha",), False, "tifffile"),
        ((1, 1, 1, 255), "rgb", ("assocalpha",), False, "tifffile"),
        ((1, 1, 1, 1), "rgb", ("unassalpha",), False, "tifffile"),
        ((1, 1, 1), "minisblack", ("unspecified", "unspecified"), False, "tifffile"),
        ((1, 1, 1), "rgb", (), True, "openslide"),
    ],
    ids=[
        "gray",
        "opaque-gray-alpha",
        "opaque-rgba",
        "replicated-rgba",
        "gray-extra",
        "planar-rgb",
    ],
)
def test_tiling_keeps_the_tissue_half_of_a_sparse_mask(
    sparse_mask, tmp_path, pixel, photometric, extrasamples, planar, backend
):
    from PIL import Image

    if planar:
        pytest.importorskip("openslide")
    if pixel is not None:
        sparse_mask = _write_sparse_samples(
            path=tmp_path / "samples.tif",
            pixel=pixel,
            photometric=photometric,
            extrasamples=extrasamples,
            planar=planar,
        )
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
    assert provenance["mask_backend"] == backend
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


@pytest.fixture
def sparse_rgba(tmp_path):
    return _write_sparse_samples(
        path=tmp_path / "alpha.tif",
        pixel=(1, 1, 1, 1),
        photometric="rgb",
        extrasamples=["unassalpha"],
    )


def test_sparse_alpha_does_not_fall_back_to_a_display_reader(sparse_rgba, monkeypatch):
    monkeypatch.setitem(sys.modules, "tifffile", None)
    with pytest.raises(RuntimeError, match=r"hs2p\[tifffile\]"):
        Mask(path=sparse_rgba, labels=TissueLabels(background=0, tissue=1))


@pytest.mark.parametrize("backend", ["openslide", "pil"])
def test_sparse_alpha_display_reader_cannot_rewrite_labels(sparse_rgba, backend):
    with pytest.raises(ValueError, match=rf"{backend} backend .*alpha"):
        Mask(
            path=sparse_rgba,
            labels=TissueLabels(background=0, tissue=1),
            backend=backend,
        )


@pytest.mark.parametrize(
    ("pixel", "photometric", "extrasamples"),
    [
        ((1, 255), "minisblack", ["unspecified"]),
        ((1, 1, 1, 255), "rgb", ["unspecified"]),
        ((1, 0, 1, 255), "rgb", ["unassalpha"]),
        ((1, 0, 1), "minisblack", ["unspecified", "unspecified"]),
    ],
)
def test_sparse_mask_rejects_differing_label_samples(
    tmp_path, pixel, photometric, extrasamples
):
    path = _write_sparse_samples(
        path=tmp_path / "samples.tif",
        pixel=pixel,
        photometric=photometric,
        extrasamples=extrasamples,
    )
    with Mask(path=path, labels=TissueLabels(background=0, tissue=1)) as mask:
        aligned = mask.align_to(reference_spacing_um=1, reference_dimensions=(128, 128))
        with pytest.raises(ValueError, match="channels differ"):
            aligned.read_full(target_spacing_um=1, target_dimensions=(128, 128))


def test_sparse_contiguous_rgb_keeps_cucim(tmp_path):
    pytest.importorskip("cucim")
    path = _write_sparse_samples(
        path=tmp_path / "rgb.tif", pixel=(1, 1, 1), photometric="rgb"
    )
    assert resolve_mask_backend("auto", mask_path=path).backend == "cucim"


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


@pytest.mark.parametrize("planar", [False, True], ids=["gray", "planar-rgb"])
def test_explicit_cucim_does_not_clear_stored_labels_beside_unwritten_tiles(
    sparse_mask, planar
):
    pytest.importorskip("cucim")
    level = 1
    if planar:
        _write_sparse_samples(
            path=sparse_mask, pixel=(1, 1, 1), photometric="rgb", planar=True
        )
        level = 0
    with open_slide(sparse_mask, "cucim", require_spacing=False) as reader:
        # A future cuCIM may decode the sparse window correctly.
        try:
            labels = reader.read_level(level)
        except RuntimeError as error:
            assert "sparse-mask.tif" in str(error)
            assert f"level={level}" in str(error)
        else:
            np.testing.assert_array_equal(labels[0, [0, -1], 0], [1, 0])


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


@pytest.mark.parametrize("missing", [0, 1], ids=["inside-probe", "outside-probe"])
def test_auto_reads_sparse_grayscale_slide_even_when_probe_sees_only_stored_pixels(
    tmp_path, missing
):
    pytest.importorskip("cucim")
    pytest.importorskip("openslide")
    path = tmp_path / "gray.tif"
    tifffile.imwrite(
        path,
        np.full((64, 128), 120, np.uint8),
        tile=(64, 64),
        resolution=(10000, 10000),
        resolutionunit="CENTIMETER",
    )
    # A None in the first position is not portable across tifffile writers.
    with tifffile.TiffFile(path, mode="r+b") as tif:
        for name in ("TileByteCounts", "TileOffsets"):
            tag = tif.pages[0].tags[name]
            values = list(tag.value)
            values[missing] = 0
            tag.overwrite(values)

    expected = np.full((64, 128, 3), 120, np.uint8)
    expected[:, 64 * missing : 64 * (missing + 1)] = 0
    with open_slide(path, "auto") as reader:
        np.testing.assert_array_equal(reader.read_level(0), expected)
        np.testing.assert_array_equal(
            reader.read_region((64 * missing, 0), 0, (64, 64)),
            np.zeros((64, 64, 3), np.uint8),
        )
