"""Extract one native Akoya QPTIFF ROI and preserve each segmentation stage.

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


def extract(source, bounds, folder):
    x0, y0, x1, y1 = bounds
    with tifffile.TiffFile(source) as tif:
        series = tif.series[0].levels[0]
        if series.axes != "CYX" or series.dtype != np.uint16:
            raise ValueError(
                "Expected a full-resolution CYX uint16 fluorescence series"
            )
        c, h, w = series.shape
        if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
            raise ValueError("ROI must be inside level 0 and have positive area")
        names = []
        for page in series.pages:
            xml = ElementTree.fromstring(tif.pages[page.index].description)
            names.append((xml.findtext("Biomarker") or "").strip())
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
        pixels = np.lib.format.open_memmap(
            folder / "image.npy",
            mode="w+",
            dtype=np.uint16,
            shape=(c, y1 - y0, x1 - x0),
        )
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
        return pixels[names.index("DAPI")], meta


def stitch(dest, labels, origin, core, next_id):
    """Keep centroid-owned objects in scan order, preserving existing pixels."""
    y0, x0 = core
    for obj in regionprops(labels):
        cy, cx = np.asarray(obj.centroid) + origin
        if not (y0 <= cy < y0 + 1024 and x0 <= cx < x0 + 1024):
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


def predict(dapi, weights, device, threshold):
    import torch
    from cellpose import models

    if version("cellpose") != "4.1.1":
        raise RuntimeError("Use cellpose==4.1.1 for this inference recipe")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Select --device cpu to run on CPU.")
    model = models.CellposeModel(
        pretrained_model=str(weights.resolve(strict=True)),
        device=torch.device(device),
        gpu=device == "cuda",
        use_bfloat16=True,
    )
    out = np.zeros(dapi.shape, "uint32")
    next_id = 1
    for y in range(0, len(out), 1024):
        for x in range(0, out.shape[1], 1024):
            top, left = max(0, y - 128), max(0, x - 128)
            tile = dapi[top : y + 1152, left : x + 1152]
            if tile.max() <= threshold:
                continue
            shifted = np.maximum(tile, threshold) - threshold
            masks, _, _ = model.eval(
                medfilt2d(shifted, 3),
                niter=2000,
                flow_threshold=0.4,
                cellprob_threshold=0.0,
                batch_size=8,
                normalize=True,
                invert=False,
                resample=True,
                diameter=None,
                min_size=15,
                max_size_fraction=0.4,
                augment=False,
                tile_overlap=0.1,
                bsize=256,
                do_3D=False,
            )
            next_id = stitch(out, masks, (top, left), (y, x), next_id)
            print(f"Core x={x} y={y} · {next_id - 1} nuclei", flush=True)
    return out


def postprocess(raw):
    if (
        raw.ndim != 2
        or raw.dtype.kind not in "ui"
        or raw.min() < 0
        or raw.max() > raw.size
    ):
        raise ValueError(
            "Expected compact nonnegative integer nuclear IDs with background 0"
        )
    counts = np.bincount(raw.astype(np.int64, copy=False).ravel())
    kept = np.flatnonzero((counts >= 50) & (counts <= 600))
    kept = kept[kept > 0]
    if not len(kept):
        raise ValueError("No nuclei passed the 50–600 pixel area filter")
    lut = np.zeros(len(counts), "uint32")
    lut[kept] = np.arange(1, len(kept) + 1)
    qc = lut[raw]
    return qc, expand_labels(qc, distance=2).astype("uint32")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("slide", type=Path)
    cli.add_argument(
        "--roi", nargs=4, type=int, required=True, metavar=("X0", "Y0", "X1", "Y1")
    )
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--model", type=Path, help="Local cpsam weights")
    mode.add_argument(
        "--masks", type=Path, help="Same-ROI NPZ with raw, qc, final label images"
    )
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    cli.add_argument("--out", type=Path, required=True, help="New output directory")
    args = cli.parse_args()
    if args.out.exists():
        cli.error("Output exists. Choose a new --out to preserve the previous run.")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temp:
        folder = Path(temp) / "roi"
        folder.mkdir()
        dapi, meta = extract(args.slide, args.roi, folder)
        threshold = np.uint16(np.quantile(dapi, 0.20))
        digest = hashlib.sha256(dapi.tobytes()).hexdigest()
        meta.update(dapi_threshold=int(threshold), dapi_sha256=digest)
        if args.model:
            with args.model.open("rb") as f:
                meta["model_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
            raw = predict(dapi, args.model, args.device, threshold)
            qc, final = postprocess(raw)
            meta.update(
                source="cellpose", cellpose=version("cellpose"), device=args.device
            )
        else:
            with np.load(args.masks, allow_pickle=False) as saved:
                keys = (
                    ("raw", "qc", "final")
                    if "raw" in saved
                    else ("_segmentation_raw", "_segmentation_qc", "_segmentation")
                )
                raw, qc, final = (saved[k] for k in keys)
                if raw.shape != dapi.shape:
                    raise ValueError("Nuclear mask dimensions differ from the ROI")
                if "dapi_sha256" in saved and str(saved["dapi_sha256"]) != digest:
                    raise ValueError("Masks and DAPI do not match")
                if "dapi_sha256" not in saved:
                    print(
                        "No DAPI hash in archive. Confirm the same slide and bounds before analysis."
                    )
                for expected, stored in zip(postprocess(raw), (qc, final)):
                    np.testing.assert_array_equal(expected, stored)
                meta.update(source="archive", dapi_verified="dapi_sha256" in saved)
        np.savez_compressed(
            folder / "masks.npz", raw=raw, qc=qc, final=final, dapi_sha256=digest
        )
        (folder / "roi.json").write_text(json.dumps(meta, indent=2) + "\n")
        folder.rename(args.out)
    print(f"{int(qc.max()):,} area-filtered nuclei · {args.out}")


if __name__ == "__main__":
    main()
