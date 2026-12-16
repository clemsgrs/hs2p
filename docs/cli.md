# CLI guide

Run batch tissue tiling or annotation sampling with one command:

```bash
hs2p config.yaml [key=value ...]
```

The configuration selects the workflow. Tissue tiling uses an optional tissue `mask_path`; annotation sampling requires an annotation `mask_path` for every slide.

## First run

Install a reader using the [installation quick start](../README.md#installation) or the [backend options](#backends) below. Create `slides.csv`:

```csv
sample_id,image_path,mask_path
slide-1,/data/slide-1.tif,/data/slide-1-tissue-mask.tif
slide-2,/data/slide-2.tif,
```

Save `config.yaml`:

```yaml
csv: slides.csv
output_dir: output
tiling:
  backend: openslide
  params:
    requested_spacing_um: 0.5
    requested_tile_size_px: 224
```

Omitted settings inherit the [default config](../hs2p/configs/default.yaml). Override individual values on the command line:

```bash
hs2p config.yaml speed.num_workers=4
```

The CLI creates `output/<YYYY-MM-DD_HH_MM>/` with the effective `config.yaml`, artifacts, `process_list.csv`, and `logs/log.txt`. Use `--skip-datetime` to write directly into `output_dir`, or `--output-dir /path/to/output` to override the output root. Relative CSV and image paths are resolved from the working directory, so absolute paths are useful for shared configs.

## Input CSV

`sample_id` and `image_path` are required, and sample IDs must be unique. Omit `mask_path` or leave it blank to segment tissue on the fly. For annotation sampling, fill it with the label-raster path:

```csv
sample_id,image_path,mask_path
slide-1,/data/slide-1.tif,/data/slide-1-annotations.tif
slide-2,/data/slide-2.tif,/data/slide-2-annotations.tif
```

The old `tissue_mask_path` and `annotation_mask_path` columns are rejected; use `mask_path` for either workflow.

An optional `spacing_at_level_0` column overrides the slide's native spacing in microns per pixel:

```csv
sample_id,image_path,mask_path,spacing_at_level_0
slide-1,/data/slide-1.tif,,0.25
slide-2,/data/slide-2.tif,/data/slide-2-tissue-mask.tif,
```

The override must be finite and positive. It supplies missing metadata or replaces existing spacing; other pyramid spacings follow the backend's downsample factors. A disagreement with valid native metadata produces one warning identifying the slide, backend, and both values. Missing metadata and floating-point representation noise do not trigger that warning. Flat PNG/JPEG slides require this override because their density metadata is not interpreted as pathology spacing.

## Annotation sampling

The default label vocabulary is `{background: 0, tissue: 1}`, with only `tissue` selected. Changing the label vocabulary or sampled set activates annotation sampling when at least one class has a non-null coverage threshold. Changing only the tissue threshold keeps binary tissue tiling. The `tiling.masks` block resolves to the [`MaskSamplingConfig`](api.md#mask-vocabulary) that the Python API takes.

For a mask containing background `0`, tumor `1`, and stroma `2`, add this to the first-run config:

```yaml
tiling:
  masks:
    pixel_mapping:
      background: 0
      tissue: null
      tumor: 1
      stroma: 2
    colors:
      background: null
      tumor: [220, 60, 60]
      stroma: [60, 160, 220]
    min_coverage:
      tissue: null
      tumor: 0.5
      stroma: null
    output_mode: per_annotation
```

This selects tumor tiles with at least 50% coverage. Stroma is declared so the raster validates, but it is not sampled.

- `pixel_mapping` must declare every raster label, with distinct integer values in `[0, 255]`, even if the raster uses a wider integer type. Undeclared pixel values fail validation. Names become directory components: do not use path separators, `.` or `..`; `merged` is reserved for merged output.
- A label may list several raster values, e.g. `tumor: [1, 2]`. They are sampled as one class whose coverage is their sum, so `min_coverage.tumor: 0.5` keeps a tile that is 30% value `1` and 30% value `2`; separate labels under `output_mode: merged` would drop it, since each threshold is tested alone. A value may appear under one label only. Previews draw the whole class in the label's color.
- `min_coverage` selects classes through non-null thresholds, each a fraction in `[0, 1]`. Coverage reports (`frac` and `est_tiles`) are relative to the selected classes. Declare unannotated pixels in `pixel_mapping` and leave their threshold null to exclude them.
- Configs are deep-merged with the defaults. `min_coverage.tissue: null` stops sampling tissue; `pixel_mapping.tissue: null` removes that label and its companion settings, allowing another class to use value `1`.
- `colors` must cover the remaining labels when supplied. Use RGB triplets or null to omit an overlay for a class; set `colors: null` to omit the mapping.

`output_mode: per_annotation` writes separate coordinate artifacts for selected classes. `output_mode: merged` writes their union as one per-slide artifact. By default (`strategy: joint`), sampling builds candidates over the union mask and filters them by class coverage. Set `tiling.masks.strategy: independent` to generate candidates separately for each class. The former `tiling.independent_sampling` key is rejected with this replacement.

Annotation sampling supports filled mask previews and a tiling-grid preview for each non-empty coordinate output. `resume`, `tiling.read_coordinates_from`, and `save_tiles` are not supported for this workflow; enabling them raises an error. See the [artifact reference](artifacts.md) for output paths and the common batch manifest.

## Backends

`tiling.backend` selects the slide reader; `tiling.mask_backend` selects the source-mask reader. Both accept `auto`, `pil`, `cucim`, `vips`, `openslide`, `asap`, or `tifffile`. Null and unknown values fail configuration validation.

| Reader | Install | Prerequisite |
| --- | --- | --- |
| `pil` | `pip install hs2p` | Supply `spacing_at_level_0` for flat slides. |
| `openslide` | `pip install "hs2p[openslide]"` | The extra includes OpenSlide's Python binding and binary package. |
| `vips` | `pip install "hs2p[vips]"` | libvips must also be available. |
| `asap` | `pip install "hs2p[asap]"` | Native ASAP with its Python bindings must also be installed. |
| `cucim` | `pip install "hs2p[cucim]"` | The extra supplies the CUDA 12 cuCIM stack. |
| `tifffile` | `pip install "hs2p[tifffile]"` | Reads stored TIFF labels in their original dtype. Only masks can select it automatically. |

`pip install "hs2p[all]"` installs all reader extras and the optional TurboJPEG encoder; it does not install SAM2 or replace native system prerequisites.

With `auto`, each path is resolved independently:

- `.png`, `.jpg`, and `.jpeg` suffixes (case-insensitive) select PIL only. Corrupt, unsupported, or oversized flat rasters fail without trying another reader.
- Other inputs probe `cucim → vips → openslide → asap` and stop at the first reader that opens the file and decodes a small region at the top-left of every pyramid level. A TIFF can use a different codec at each level (for example JPEG 2000 at full resolution with JPEG overviews), so a reader that opens a file but cannot decode one of its levels is skipped, and the selection reason records it (for example, `cuCIM could not decode the source`). PIL is not part of this chain.
- Masks use the same chain without requiring spacing metadata, subject to the TIFF rules below. The `mask_backend.selected` event reports the selected reader and reason.

Source masks need no spacing metadata: a flat PNG/JPEG or untagged TIFF mask is aligned to
its slide by dimensions (see [Source masks](api.md#source-masks)).

`cucim`, `vips`, `openslide` and `asap` decode every TIFF to 8-bit RGB for display, which
silently rewrites labels stored any other way (16-bit label 1 decodes as 0, 257 as 1; a
min-is-white 255 as 0; a palette index becomes its color). A TIFF mask whose samples are
not 8-bit unsigned min-is-black or RGB in every directory, reduced pyramid levels
included, is routed to `tifffile` by `auto`; an explicit display reader refuses it at open
time, with a message naming the offending directory and pointing at
`tiling.mask_backend: tifffile`, which reads pyramidal TIFF masks losslessly. Re-exporting
every level of the mask as 8-bit unsigned min-is-black samples is the alternative.

A sparse TIFF level has at least one unwritten tile or strip (zero byte count).
cuCIM's RGBA decoder can erase stored pixels in a window that overlaps one.

- **Slides.** `auto` skips cuCIM for sparse levels decoded as RGBA, including grayscale and planar RGB, even if the probe lands on a stored tile. The RGB fast path and batching are unchanged. Explicit cuCIM reads of an affected level raise an error even for windows containing only stored tiles.
- **Masks.** Sparse grayscale and RGB levels with extra samples require `hs2p[tifffile]`. On gray+alpha and RGBA pages, hs2p ignores explicitly tagged alpha and requires all label channels to match. For otherwise display-safe sparse single-channel masks, `auto` probes `tifffile` first and OpenSlide second. Sparse planar RGB uses `hs2p[openslide]`.

On a dense grayscale level, a cuCIM window cleared to transparent black signals a
failed read. This stops selection for both slides and masks so another reader cannot
hide a damaged tile. A genuine all-background mask remains valid.

Selection does not inspect mask labels or retry after a later decode failure: a reader that decodes the probed region of every level but fails elsewhere, for example on one corrupt tile, stays selected. If a native reader cannot decode a mask's pixels, explicitly set `tiling.mask_backend` to a reader that can decode it. Explicit reader choices are authoritative. Missing or incompatible mask backends fail with the mask path and backend in the error; a slide without a source mask does not check mask-reader availability.

Requested and resolved readers are saved separately as provenance. Resume compares resolved readers, including the mask reader when a source mask exists. Pin explicit readers to keep decoder choice stable across environments or backend-priority changes. See [artifact validation](artifacts.md#resume-and-validation) for compatibility rules, including older metadata without mask-backend fields.

### cuCIM and `CUFILE_ENV_PATH_JSON`

Importing cuCIM loads NVIDIA cuFile, which starts a thread pool for each visible GPU. When one visible GPU is nearly out of memory (about 200 MiB free or less when measured), a worker cannot get a CUDA context and cuFile aborts the process with `CUFileThreadPoolWorker::run(): Assertion '0' failed`. This hits `cucim`, and `auto`, which tries cuCIM first. hs2p's slide reads never go through cuFile, so before its cuCIM import hs2p sets `CUFILE_ENV_PATH_JSON` to a config it ships (`hs2p.wsi.backends.cucim.CUFILE_CONFIG_PATH`). That config holds only `{"execution": {"max_io_threads": 0}}`, which turns the pool off.

- The variable is process-wide, and child processes inherit it. Any other cuFile user in the process, such as kvikio or DALI, gets the same setting, and NVIDIA does not support cuFile's stream APIs when `max_io_threads` is 0.
- To keep cuFile's thread pool, set `CUFILE_ENV_PATH_JSON` yourself, for example to `/etc/cufile.json`, before hs2p opens a slide with cuCIM. hs2p never changes a value that is already set.
- cuFile reads the variable once, when cuCIM's library loads. If cuCIM was imported before hs2p opened a slide with it, cuFile keeps its stock config.

hs2p redirects native stderr to `/dev/null` while it imports cuCIM and reads with it, to hide cuInit and cuFile warnings. If the process dies of a signal there, the native message is lost, but Python's faulthandler can still write `Fatal Python error: ...` and the Python traceback. Python cannot report the file faulthandler writes to, so hs2p acts on how it was turned on:

- Off: hs2p turns it on, aimed at the real stderr, while stderr is redirected, and off again afterwards.
- On at startup, by `-X faulthandler`, `PYTHONFAULTHANDLER` or development mode, which aim it at fd 2: hs2p aims it at the real stderr while stderr is redirected, and back at fd 2 afterwards.
- On in any other way, as pytest's plugin or an application's crash log does: hs2p leaves it alone, and dumps go where it was aimed. If that is fd 2 (`faulthandler.enable()` called with no file), a dump while stderr is redirected goes to `/dev/null`.

hs2p tells the last two apart by the interpreter's options only, and reads `PYTHONFAULTHANDLER` as of hs2p's import: a program that sets it later, for its child processes, is not taken for the startup case. One that sets it before importing hs2p is. A tool that re-aims faulthandler before a cuCIM call, in a process started with one of them, such as pytest run with `-X faulthandler`, is taken for the startup case, and its own file is replaced: during a cuCIM call by the stderr hs2p found, and after it by fd 2. Under pytest's default capture, such a dump is lost.

A change made to faulthandler during a cuCIM call, such as another thread aiming it at its own crash log, is kept: afterwards, hs2p turns its own handler off or back to fd 2 only while that handler is still the one installed.

### JPEG encoder

`speed.jpeg_backend` controls saved-tile encoding independently of the input readers. `pil` is the default and works with the base install. For TurboJPEG:

```bash
pip install "hs2p[turbojpeg]"
hs2p config.yaml save_tiles=true speed.jpeg_backend=turbojpeg
```

PyTurboJPEG also needs its native libjpeg-turbo library. An unavailable encoder is reported before tile extraction; explicit encoder selections do not fall back.

### SAM2 segmentation

SAM2 requires both the optional dependencies and the model package:

```bash
pip install "hs2p[sam2]"
pip install "git+https://github.com/facebookresearch/sam2.git"
```

Set `tiling.seg_params.method: sam2`. SAM2 uses an internal `8.0 µm/px` thumbnail and ignores `seg_params.downsample`. It selects a pyramid level by physical spacing and resizes only when that level falls outside tolerance.

If `sam2_checkpoint_path` or `sam2_config_path` is empty, hs2p downloads the corresponding default AtlasPatch asset from Hugging Face. Set those paths to use local files. `sam2_device` selects the inference device; `sam2_num_workers` caps concurrent mask-resolution workers. Use one worker to serialize GPU inference when memory is limited.

## Tiling settings and previews

The [default config](../hs2p/configs/default.yaml) lists all settings and defaults. The main controls are:

| Config area | Controls |
| --- | --- |
| `tiling.params` | Requested spacing, tile size, spacing tolerance, overlap as a fraction, and `grid`: `contour` (default) lays one grid per tissue contour from its bounding box, `slide` one grid over the whole slide from its top-left corner so tiles stitch without gaps or double coverage. |
| `tiling.masks.min_coverage.tissue` | Minimum tissue fraction for binary tissue tiling. |
| `tiling.seg_params` | Tissue segmentation method and thumbnail resolution. |
| `tiling.filter_params` | Contour area filtering and optional tile-pixel QC. |
| `tiling.preview` | Separate `save_mask_preview` and `save_tiling_preview` toggles, plus styling. |
| `speed.num_workers` | Slide-level batch parallelism. |
| `save_tiles` | Export JPEG tiles to TAR with a CSV sidecar. |

For `hsv`, `otsu` (Otsu on saturation), and `threshold` (fixed saturation threshold), a larger `seg_params.downsample` selects a coarser segmentation thumbnail and reduces work. Smaller values give finer tissue boundaries at a higher time and memory cost.

Pixel QC is disabled by default. Enable `filter_white`, `filter_black`, `filter_grayspace`, or `filter_blur` under `tiling.filter_params` when needed. QC reads candidate tiles at `qc_spacing_um`, typically coarser than final extraction, and adds work beyond mask-only tiling.

`tiling.preview.downsample` controls preview resolution. Tissue-mask previews draw contours: `tissue_contour_color` sets the outer RGB border (default `#255E3B`), and holes use `#F26B3A`. `mask_overlay_alpha` affects filled annotation overlays only. Non-empty tissue results can also produce a tiling-grid preview.

Tile TAR export uses batched reads for cuCIM and coalesces dense regions on other readers. GPU decoding is opt-in through `gpu_decode=True` in the Python API. See [benchmarks](benchmark.md) for measured throughput and [artifacts](artifacts.md) for TAR paths and fields.

## Progress and failures

Interactive terminals show live tile totals, empty-mask counts, and a final summary with output locations. Redirected output uses plain-text progress and summaries. Detailed logs are written to the run directory's `logs/log.txt`.

The CLI attempts each slide and records its outcome in `process_list.csv`. Slide failures produce a nonzero exit status after the manifest and tracebacks are written; all-success runs exit zero. Python `tile_slides()` instead returns successful artifacts and emits one aggregate `BatchPartialFailureWarning`.

## Resume and coordinate reuse

To continue a dated run, keep `output_dir` as the parent directory and select its existing run name:

```bash
hs2p config.yaml resume=true resume_dirname=2026-09-08_10_30
```

For a run created with `--skip-datetime`, use `resume=true resume_dirname=.` to target `output_dir` itself.

`resume: true` treats compatible successful manifest rows as completed processing. It does not recreate a recorded TAR or preview if that file has since been deleted.

To reuse coordinates while producing outputs for the current run:

```bash
hs2p config.yaml tiling.read_coordinates_from=/data/previous-run/tiles save_tiles=true
```

Coordinate reuse skips coordinate computation and still writes requested TARs and tiling-grid previews; it does not regenerate mask previews. Disabled outputs are not created, and zero-tile artifacts do not produce tiling previews. Compatibility uses structured metadata, not `config_hash`; consult the [artifact reference](artifacts.md#resume-and-validation) before reusing results after changing inputs or settings.
