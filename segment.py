"""Segment an Akoya QPTIFF crop with Cellpose-SAM or Mesmer.

The CLI accepts a slide or a prepared ROI. See README.md for examples.
Tile ownership and label expansion follow CODEX Analysis SOP (see NOTICE).
"""

import argparse
import hashlib
import json
import tempfile
from importlib.metadata import version
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import tifffile
import zarr
from scipy.signal import medfilt2d
from skimage.measure import regionprops
from skimage.segmentation import expand_labels

METHODS = {"dapi": "cellpose", "sam": "cellpose-sam", "mesmer": "mesmer"}


# Model adapters


def predict(dapi, weights, device, threshold, membrane=None):
    """Run Cellpose-SAM on filtered DAPI or two native fluorescence channels."""
    import torch
    from cellpose import models

    if version("cellpose") != "4.1.1":
        raise RuntimeError("Use cellpose==4.1.1 for this inference recipe.")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Select --device cpu.")
    model = models.CellposeModel(
        pretrained_model=str(weights.resolve(strict=True)),
        device=torch.device(device),
        gpu=device == "cuda",
        use_bfloat16=True,
    )

    def infer(window):
        tile = dapi[window]
        if membrane is None:
            if tile.max() <= threshold:
                return None
            inputs = medfilt2d(np.maximum(tile, threshold) - threshold, 3)
        else:
            inputs = np.stack([tile, membrane[window]], axis=-1)
        # Other evaluation options use the defaults in the pinned release.
        labels, _, _ = model.eval(
            inputs,
            channel_axis=-1 if membrane is not None else None,
            niter=2000,
            flow_threshold=0.4,
            cellprob_threshold=0.0,
            batch_size=8,
        )
        return labels

    return tiled(dapi.shape, infer, size=1024, halo=128)


def predict_mesmer(dapi, membrane, weights, mpp, device):
    """Use DeepCell whole-cell predictions at the measured pixel size."""
    import tensorflow as tf
    from deepcell.applications import Mesmer

    if device == "cpu":
        tf.config.set_visible_devices([], "GPU")
    elif not tf.config.list_physical_devices("GPU"):
        raise RuntimeError("TensorFlow cannot see the requested GPU.")
    model = tf.keras.models.load_model(str(weights.resolve(strict=True)), compile=False)
    app = Mesmer(model=model)

    def infer(window):
        planes = np.stack([dapi[window], membrane[window]], axis=-1).astype("float32")
        labels = app.predict(planes[None], batch_size=4, image_mpp=mpp, compartment="whole-cell")
        return labels[0, ..., 0]

    return tiled(dapi.shape, infer, size=2048, halo=256)


# Shared tiling and area filters


def tiled(shape, infer, *, size, halo):
    """Read overlapping tiles and merge them in row-major order."""
    out = np.zeros(shape, dtype="uint32")
    next_id = 1
    for y in range(0, shape[0], size):
        for x in range(0, shape[1], size):
            top, left = max(0, y - halo), max(0, x - halo)
            window = np.s_[top : y + size + halo, left : x + size + halo]
            labels = infer(window)
            if labels is None:
                continue
            if labels.shape != out[window].shape:
                raise ValueError("Model output dimensions differ from the input tile.")
            next_id = stitch(out, labels, (top, left), (y, x), next_id, size)
            print(f"Core x={x} y={y} · {next_id - 1} instances", flush=True)
    return out


def stitch(dest, labels, origin, core, next_id, size=1024):
    """Assign each object to its centroid tile. Reuse IDs at 30% overlap."""
    y0, x0 = core
    for obj in regionprops(labels):
        cy, cx = np.asarray(obj.centroid) + origin
        if not (y0 <= cy < y0 + size and x0 <= cx < x0 + size):
            continue
        y, x = (obj.coords + origin).T
        previous = dest[y, x]
        ids, counts = np.unique(previous[previous > 0], return_counts=True)
        if len(ids) and counts.max() >= 0.30 * len(y):
            label = ids[counts.argmax()]
        else:
            label = next_id
            next_id += 1
        free = previous == 0
        dest[y[free], x[free]] = label
    return next_id


def postprocess(raw, whole_cell=False):
    """Filter objects by area. Expand only the nuclear predictions."""
    if raw.ndim != 2 or raw.dtype.kind not in "ui" or raw.min() < 0 or raw.max() > raw.size:
        raise ValueError("Expected compact nonnegative integer labels with background 0")
    counts = np.bincount(raw.astype(np.int64, copy=False).ravel())
    lo, hi = (100, 2500) if whole_cell else (50, 600)
    kept = np.flatnonzero((counts >= lo) & (counts <= hi))
    kept = kept[kept > 0]
    if not len(kept):
        raise ValueError("No instances passed the area filter")
    lut = np.zeros(len(counts), "uint32")
    lut[kept] = np.arange(1, len(kept) + 1)
    qc = lut[raw]
    return qc, qc if whole_cell else expand_labels(qc, distance=2).astype("uint32")


# Image and mask I/O


def extract(source, bounds, folder):
    """Stream only the selected full-resolution tiles to disk."""
    x0, y0, x1, y1 = bounds
    with tifffile.TiffFile(source) as tif:
        series = tif.series[0].levels[0]
        if series.axes != "CYX" or series.dtype != np.uint16:
            raise ValueError("Expected a full-resolution CYX uint16 fluorescence series")
        c, h, w = series.shape
        if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
            raise ValueError("ROI must be inside level 0 and have positive area")
        pages = (ElementTree.fromstring(tif.pages[p.index].description) for p in series.pages)
        names = [(xml.findtext("Biomarker") or "").strip() for xml in pages]
        if not all(names) or len(set(names)) != c or "DAPI" not in names:
            raise ValueError("Require one DAPI and unique nonempty XML Biomarker names")
        tags = tif.pages[0].tags
        unit = {2: 25400, 3: 10000}.get(int(tags["ResolutionUnit"].value))
        if not unit:
            raise ValueError("Missing physical calibration")

        def spacing(axis):
            num, den = tags[axis + "Resolution"].value
            return unit * den / num

        if not np.isclose(spacing("X"), spacing("Y")) or spacing("X") <= 0:
            raise ValueError("This tutorial requires square pixels")
        shape = (c, y1 - y0, x1 - x0)
        pixels = np.lib.format.open_memmap(folder / "image.npy", "w+", np.uint16, shape)
        store = tif.aszarr(series=0, level=0)
        try:
            slide = zarr.open(store, mode="r")
            for i in range(c):
                pixels[i] = slide[i, y0:y1, x0:x1]
        finally:
            store.close()
        pixels.flush()
        meta = {
            "channels": names,
            "bounds_xyxy": bounds,
            "shape_cyx": list(series.shape),
            "um_per_px": spacing("X"),
            "level": 0,
            "axes": "CYX",
        }
        return pixels, meta


def read_roi(root):
    """Memory-map the unmodified intensity stack in channel, y, x order."""
    meta = json.loads((root / "roi.json").read_text())
    image = np.load(root / "image.npy", mmap_mode="r")
    x0, y0, x1, y1 = meta["bounds_xyxy"]
    if image.shape != (len(meta["channels"]), y1 - y0, x1 - x0) or image.dtype != np.uint16:
        raise ValueError("Check the channel order, ROI bounds and pixel type.")
    return image, meta


def digest(plane):
    return hashlib.sha256(plane.tobytes()).hexdigest()


def model_digest(path):
    sha = hashlib.sha256()
    files = sorted(f for f in path.rglob("*") if f.is_file()) if path.is_dir() else [path]
    for file in files:
        with file.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                sha.update(block)
    return sha.hexdigest()


def read_archive(path, dapi, *, whole_cell=False, allow_unsigned=False):
    """Verify input identity and reproduce the two derived masks before use."""
    with np.load(path, allow_pickle=False) as z:
        keys = ("raw", "qc", "final")
        if "raw" not in z:
            keys = ("_segmentation_raw", "_segmentation_qc", "_segmentation")
        raw, qc, final = (z[k] for k in keys)
        fields = (
            "dapi_sha256",
            "method",
            "membrane",
            "membrane_sha256",
            "mpp",
            "model_sha256",
            "version",
        )
        info = {k: z[k].item() for k in fields if k in z}
    if raw.shape != dapi.shape:
        raise ValueError("Masks and DAPI have different dimensions.")
    if allow_unsigned and "dapi_sha256" not in info:
        print("No DAPI hash in archive. Confirm the slide and bounds before analysis.")
    elif info.get("dapi_sha256") != digest(dapi):
        raise ValueError("Masks and DAPI do not match.")
    for expected, stored in zip(postprocess(raw, whole_cell), (qc, final)):
        np.testing.assert_array_equal(expected, stored)
    return raw, qc, final, info


def segment(image, meta, args, output):
    """Write one prediction archive for either a new or a cached crop."""
    names = meta["channels"]
    dapi = image[names.index("DAPI")]
    checksum = digest(dapi)
    if meta.get("dapi_sha256", checksum) != checksum:
        raise ValueError("The DAPI pixels do not match roi.json.")
    threshold = np.uint16(np.quantile(dapi, 0.20))
    meta.update(dapi_sha256=checksum, dapi_threshold=int(threshold))
    info = {"dapi_sha256": checksum, "method": args.method, "mpp": meta["um_per_px"]}

    if args.masks:
        raw, qc, final, source = read_archive(args.masks, dapi, allow_unsigned=True)
        meta.update(source="archive", dapi_verified="dapi_sha256" in source)
    else:
        signature = model_digest(args.model)
        membrane = None
        if args.method != "cellpose":
            if args.membrane == "DAPI" or args.membrane not in names:
                raise ValueError(f"Choose a non-DAPI channel from {names}")
            membrane = image[names.index(args.membrane)]
            info.update(membrane=args.membrane, membrane_sha256=digest(membrane))
        if args.method == "mesmer":
            raw = predict_mesmer(dapi, membrane, args.model, meta["um_per_px"], args.device)
            package = "deepcell"
        else:
            raw = predict(dapi, args.model, args.device, threshold, membrane)
            package = "cellpose"
        qc, final = postprocess(raw, whole_cell=membrane is not None)
        info.update(model_sha256=signature, version=version(package))
        meta.update(source=package, device=args.device, model_sha256=info["model_sha256"])
        meta[package] = info["version"]

    np.savez_compressed(output, raw=raw, qc=qc, final=final, **info)
    print(f"{int(qc.max()):,} instances after area QC · {args.out}")


# Command-line entry point


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("slide", type=Path, help="QPTIFF file or prepared ROI directory")
    cli.add_argument("--roi", nargs=4, type=int, metavar=("X0", "Y0", "X1", "Y1"))
    cli.add_argument("--method", choices=METHODS.values(), default="cellpose")
    cli.add_argument("--membrane", default="NaK ATP", help="Marker for whole-cell segmentation")
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    cli.add_argument("--out", type=Path, required=True, help="New crop directory or .npz file")
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--model", type=Path, help="Local cpsam file or Mesmer SavedModel directory")
    mode.add_argument("--masks", type=Path, help="Archived nuclear masks for this crop")
    args = cli.parse_args()
    if args.out.exists():
        cli.error("Output exists. Choose a new --out to preserve the previous run.")

    cached = args.slide.is_dir()
    if cached and (args.roi or args.masks or args.out.suffix != ".npz"):
        cli.error("For a prepared ROI, use --model and --out FILE.npz without --roi.")
    if not cached and (not args.roi or args.method != "cellpose"):
        cli.error("Prepare the slide with --roi and the DAPI method first.")

    args.out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as work:
        folder = Path(work) / "roi"
        folder.mkdir()
        image, meta = read_roi(args.slide) if cached else extract(args.slide, args.roi, folder)
        output = folder / "masks.npz"
        segment(image, meta, args, output)
        if cached:
            output.rename(args.out)
        else:
            (folder / "roi.json").write_text(json.dumps(meta, indent=2) + "\n")
            folder.rename(args.out)


if __name__ == "__main__":
    main()
