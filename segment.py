"""Segment one Akoya QPTIFF region and preserve the original instance masks.

Tile ownership and label expansion follow CODEX Analysis SOP (see NOTICE).
"""

import argparse
import hashlib
import json
import os
import subprocess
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
            raise ValueError("Expected a full-resolution CYX uint16 fluorescence series")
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


def predict(dapi, weights, device, threshold, membrane=None):
    """DAPI alone uses the original nuclear preprocessing. Dual input uses native planes."""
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
            win = np.s_[top : y + 1152, left : x + 1152]
            tile = dapi[win]
            if membrane is None:
                if tile.max() <= threshold:
                    continue
                shifted = np.maximum(tile, threshold) - threshold
                image = medfilt2d(shifted, 3)
            else:
                image = np.stack([tile, membrane[win]], axis=-1)
            masks, _, _ = model.eval(
                image,
                channel_axis=-1 if membrane is not None else None,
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
            print(f"Core x={x} y={y} · {next_id - 1} instances", flush=True)
    return out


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


def predict_mesmer(dapi, membrane, weights, mpp, device):
    """Run a local DeepCell SavedModel in whole-cell mode at the measured pixel size."""
    import tensorflow as tf
    from deepcell.applications import Mesmer

    if device == "cpu":
        tf.config.set_visible_devices([], "GPU")
    elif not tf.config.list_physical_devices("GPU"):
        raise RuntimeError("TensorFlow cannot see the requested GPU")
    model = tf.keras.models.load_model(str(weights.resolve(strict=True)), compile=False)
    app = Mesmer(model=model)
    out = np.zeros(dapi.shape, "uint32")
    next_id = 1
    core, halo = 2048, 256
    for y in range(0, len(out), core):
        for x in range(0, out.shape[1], core):
            top, left = max(0, y - halo), max(0, x - halo)
            win = np.s_[top : y + core + halo, left : x + core + halo]
            planes = np.stack([dapi[win], membrane[win]], axis=-1).astype("float32")
            labels = app.predict(
                planes[None], batch_size=4, image_mpp=mpp, compartment="whole-cell"
            )[0, ..., 0]
            if labels.shape != planes.shape[:2]:
                raise ValueError("Unexpected Mesmer output grid")
            next_id = stitch(out, labels, (top, left), (y, x), next_id, core)
            print(f"Core x={x} y={y} · {next_id - 1} instances", flush=True)
    return out


def model_digest(path):
    sha = hashlib.sha256()
    files = sorted(f for f in path.rglob("*") if f.is_file()) if path.is_dir() else [path]
    for file in files:
        with file.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                sha.update(block)
    return sha.hexdigest()


def segment_cached(args):
    """Share one level-0 crop across separate model environments."""
    source = args.slide
    meta = json.loads((source / "roi.json").read_text())
    image = np.load(source / "image.npy", mmap_mode="r")
    names = meta["channels"]
    x, y, r, b = meta["bounds_xyxy"]
    if image.shape != (len(names), b - y, r - x) or image.dtype != np.uint16:
        raise ValueError("ROI dimensions or dtype disagree with metadata")
    dapi = image[names.index("DAPI")]
    digest = hashlib.sha256(dapi).hexdigest()
    if digest != meta["dapi_sha256"]:
        raise ValueError("The DAPI pixels do not match roi.json")
    whole = args.method != "cellpose"
    membrane = None
    if whole:
        if args.membrane == "DAPI" or args.membrane not in names:
            raise ValueError(f"Choose a non-DAPI channel from {names}")
        membrane = image[names.index(args.membrane)]
    sign = model_digest(args.model)
    if args.method == "mesmer":
        raw = predict_mesmer(dapi, membrane, args.model, meta["um_per_px"], args.device)
        package = "deepcell"
    else:
        raw = predict(
            dapi, args.model, args.device, np.uint16(np.quantile(dapi, 0.2)), membrane
        )
        package = "cellpose"
    qc, final = postprocess(raw, whole_cell=whole)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as work:
        file = Path(work) / "labels.npz"
        np.savez_compressed(
            file,
            raw=raw,
            qc=qc,
            final=final,
            method=args.method,
            membrane=args.membrane if whole else "",
            dapi_sha256=digest,
            membrane_sha256=hashlib.sha256(membrane).hexdigest() if whole else "",
            model_sha256=sign,
            version=version(package),
            mpp=meta["um_per_px"],
        )
        file.rename(args.out)
    print(f"{int(qc.max()):,} instances after area QC · {args.out}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("slide", type=Path, help="QPTIFF or prepared ROI directory")
    cli.add_argument(
        "--method",
        choices=["cellpose", "cellpose-sam", "mesmer"],
        default="cellpose",
        help="DAPI + 2 px, or two-channel Cellpose-SAM / Mesmer on a prepared ROI",
    )
    cli.add_argument(
        "--membrane",
        default="NaK ATP",
        help="Exact marker name for two-channel methods",
    )
    cli.add_argument("--roi", nargs=4, type=int, metavar=("X0", "Y0", "X1", "Y1"))
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--model", type=Path, help="Local cpsam weights or Mesmer SavedModel directory"
    )
    mode.add_argument(
        "--masks", type=Path, help="Same-ROI NPZ with raw, qc, final label images"
    )
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    cli.add_argument(
        "--out",
        type=Path,
        required=True,
        help="New directory for QPTIFF or new .npz for a prepared ROI",
    )
    args = cli.parse_args()
    if args.out.exists():
        cli.error("Output exists. Choose a new --out to preserve the previous run.")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    if args.slide.is_dir():
        if args.roi or not args.model or args.out.suffix != ".npz":
            cli.error("A prepared ROI requires --model and --out FILE.npz without --roi")
        return segment_cached(args)
    if not args.roi or args.method != "cellpose":
        cli.error(
            "Prepare the QPTIFF with --roi and the DAPI method first, then pass its folder for dual input"
        )
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temp:
        folder = Path(temp) / "roi"
        folder.mkdir()
        dapi, meta = extract(args.slide, args.roi, folder)
        threshold = np.uint16(np.quantile(dapi, 0.20))
        digest = hashlib.sha256(dapi.tobytes()).hexdigest()
        meta.update(dapi_threshold=int(threshold), dapi_sha256=digest)
        if args.model:
            meta["model_sha256"] = model_digest(args.model)
            raw = predict(dapi, args.model, args.device, threshold)
            qc, final = postprocess(raw)
            meta.update(source="cellpose", cellpose=version("cellpose"), device=args.device)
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


# The notebook shares this module with the CLI. Keep analysis-only imports local
# so inference can run in separate Cellpose and DeepCell environments.

METHODS = {"dapi": "cellpose", "sam": "cellpose-sam", "mesmer": "mesmer"}
LINKS = {
    "dapi": ("table", "cells"),
    "sam": ("sam_table", "sam_cells"),
    "mesmer": ("mesmer_table", "mesmer_cells"),
}
TITLES = ["Nuclear expansion", "Cellpose-SAM", "Mesmer"]


def read_roi(root):
    """Memory-map the unmodified intensity stack in channel, y, x order."""
    meta = json.loads((root / "roi.json").read_text())
    image = np.load(root / "image.npy", mmap_mode="r")
    x0, y0, x1, y1 = meta["bounds_xyxy"]
    if image.shape != (len(meta["channels"]), y1 - y0, x1 - x0) or image.dtype != np.uint16:
        raise ValueError("Check the channel order, ROI bounds and pixel type.")
    return image, meta


def run_models(root, rerun, membrane):
    """Return mask paths, running only the requested models in fresh directories."""
    folder = root.parent / "three"
    paths = {k: folder / f"{v}.npz" for k, v in METHODS.items()}
    paths["dapi"] = root / "masks.npz"
    if not rerun:
        return paths
    if not set(rerun) <= METHODS.keys():
        raise ValueError("Choose from dapi, sam and mesmer.")
    folder.mkdir(exist_ok=True)
    fresh = Path(tempfile.mkdtemp(dir=folder, prefix="rerun-"))
    for key, method in METHODS.items():
        if key not in rerun:
            continue
        py = os.environ["MESMER_PYTHON" if key == "mesmer" else "CP_PYTHON"]
        model = (
            root.parent / "models" / ("MultiplexSegmentation" if key == "mesmer" else "cpsam")
        )
        paths[key] = fresh / f"{method}.npz"
        cmd = [
            py,
            __file__,
            str(root),
            "--method",
            method,
            "--model",
            str(model),
            "--out",
            str(paths[key]),
        ]
        if key != "dapi":
            cmd.extend(["--membrane", membrane])
        subprocess.run(cmd, check=True)
    return paths


def read_masks(root, image, meta, *, membrane="NaK ATP", rerun=()):
    """Verify the source channels and reproduce both postprocessing stages."""
    if membrane == "DAPI":
        raise ValueError("Select a membrane marker distinct from DAPI.")
    dapi_hash, mem_hash = (
        hashlib.sha256(image[meta["channels"].index(k)].tobytes()).hexdigest()
        for k in ("DAPI", membrane)
    )
    if dapi_hash != meta["dapi_sha256"]:
        raise ValueError("The DAPI pixels differ from the ROI metadata.")
    results = {}
    for key, path in run_models(root, rerun, membrane).items():
        with np.load(path, allow_pickle=False) as z:
            if z["dapi_sha256"].item() != dapi_hash:
                raise ValueError(f"Unmatched DAPI image for {key}")
            if key != "dapi" and (
                z["method"].item() != METHODS[key]
                or z["membrane"].item() != membrane
                or z["membrane_sha256"].item() != mem_hash
                or not np.isclose(z["mpp"].item(), meta["um_per_px"], rtol=1e-9)
            ):
                raise ValueError(f"Check the model, membrane channel and pixel size for {key}")
            raw, qc, final = (z[k] for k in ("raw", "qc", "final"))
            if raw.shape != image.shape[1:]:
                raise ValueError(f"Unexpected mask shape for {key}")
            for rebuilt, saved in zip(postprocess(raw, whole_cell=key != "dapi"), (qc, final)):
                np.testing.assert_array_equal(rebuilt, saved)
            info = {f: z[f].item() for f in ("version", "model_sha256") if f in z}
            results[key] = {"raw": raw, "qc": qc, "original": final, "info": info}
    return results


def image_qc(image, names, channels):
    """Use an 8-fold tissue preview and full-resolution saturation and brightness masks."""
    from scipy import ndimage as ndi
    from skimage import filters, morphology

    h, w = image.shape[1:]

    def preview(plane):
        small = (
            plane[: h // 8 * 8, : w // 8 * 8]
            .reshape(h // 8, 8, w // 8, 8)
            .mean((1, 3), dtype="float32")
        )
        lo, hi = np.percentile(small, [1, 99])
        return np.clip((small - lo) / (hi - lo), 0, 1) if hi > lo else np.zeros_like(small)

    pooled = np.maximum.reduce([preview(image[names.index(k)]) for k in channels])
    smooth = ndi.gaussian_filter(pooled, 2)
    small = morphology.closing(smooth > filters.threshold_otsu(smooth), morphology.disk(8))
    small = morphology.remove_small_objects(small, max_size=255)
    small = morphology.remove_small_holes(small, max_size=1023)
    tissue = np.zeros((h, w), bool)
    tissue[: h // 8 * 8, : w // 8 * 8] = small.repeat(8, 0).repeat(8, 1)

    bright = np.zeros((h, w), "uint16")
    saturated = np.zeros((h, w), bool)
    for plane in image:
        bright += plane > np.quantile(plane, 0.9999)
        saturated |= plane == 65535
    artifact = morphology.closing((bright >= 8) | saturated, morphology.disk(3))
    artifact = morphology.dilation(artifact, morphology.disk(5))
    return tissue, artifact


def annotations(meta, *, ignore=None, polygons=None, roi=None):
    """Rasterize QuPath exclusions and select a named ROI in slide coordinates.

    The original analysis used 512-row strips. Test overlap on the crop grid
    and remove the union of bad pixels from both the slide and crop grids.
    """
    import shapely
    from PIL import Image, ImageDraw
    from shapely.geometry import shape

    x0, y0, x1, y1 = meta["bounds_xyxy"]
    h, w = y1 - y0, x1 - x0

    def ignore_regions(path):
        seen = set()
        for feature in json.loads(path.read_text())["features"]:
            g = feature["geometry"]
            key = json.dumps(g, sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            cls = feature["properties"].get("classification") or {}
            name = cls.get("name", "") if isinstance(cls, dict) else str(cls)
            if name.startswith("Ignore") and g["type"] in ("Polygon", "MultiPolygon"):
                geom = shape(g)
                if geom.intersects(shapely.box(x0, y0, x1, y1)):
                    yield geom

    def raster(regions, left, top, width, bottom):
        out = np.zeros((h, w), bool)
        for start in range(top + (y0 - top) // 512 * 512, y1, 512):
            end = min(start + 512, bottom)
            a, b = max(start, y0), min(end, y1)
            for geom in regions:
                layer = Image.new("1", (width, end - start))
                pen = ImageDraw.Draw(layer)
                for part in shapely.get_parts(geom):
                    for i, ring in enumerate([part.exterior, *part.interiors]):
                        pen.polygon(
                            [(u - left, v - start) for u, v in ring.coords],
                            fill=int(i == 0),
                        )
                out[a - y0 : b - y0] |= np.asarray(layer)[
                    a - start : b - start, x0 - left : x1 - left
                ]
        return out

    regions = list(ignore_regions(ignore)) if ignore else []
    _, full_h, full_w = meta["shape_cyx"]
    bad = raster(regions, x0, y0, w, y1)
    exclude = bad | raster(regions, 0, 0, full_w, full_h)

    target = None
    if polygons is not None:
        features = json.loads(polygons.read_text())["features"]
        hits = [shape(f["geometry"]) for f in features if f["properties"].get("name") == roi]
        if len(hits) != 1:
            raise ValueError(f"Expected one polygon named {roi!r}, found {len(hits)}")
        target = hits[0]
    return bad, exclude, target


def geometry(mask, labels):
    yy, xx = np.nonzero(mask)
    group = mask[yy, xx]
    size = np.bincount(group, minlength=int(labels.max()) + 1)[labels]
    if not (size > 0).all():
        raise ValueError("A retained cell has no pixels left.")
    centers = np.column_stack([np.bincount(group, weights=v)[labels] / size for v in (xx, yy)])
    return size, centers


def filter_cells(mask, meta, tissue, artifact, annotations, *, min_tissue=0.5, max_overlap=0.1):
    """Record the first reason for exclusion. Keep the original label IDs."""
    import pandas as pd
    import shapely

    x0, y0 = meta["bounds_xyxy"][:2]
    bad, exclude, target = annotations
    original = mask["original"]
    ids = np.unique(original[original > 0])
    area, centers = geometry(original, ids)

    def fraction(mask):
        return np.bincount(original[mask], minlength=int(ids.max()) + 1)[ids] / area

    inside = (
        np.ones(len(ids), bool)
        if target is None
        else shapely.covers(target, shapely.points(centers + [x0, y0]))
    )
    labels, pos = np.unique(mask["qc"], return_index=True)
    np.testing.assert_array_equal(labels[labels > 0], ids)
    audit = pd.DataFrame(
        {
            "label": ids,
            "raw_id": mask["raw"].ravel()[pos[labels > 0]],
            "area_original": area,
            "tissue": fraction(tissue),
            "artifact": fraction(artifact),
            "bad": fraction(bad),
        }
    )
    audit["decision"] = np.select(
        [
            audit.tissue < min_tissue,
            audit.artifact >= max_overlap,
            audit.bad >= max_overlap,
            ~inside,
        ],
        ["low_tissue", "artifact", "bad_region", "outside_roi"],
        default="keep",
    )
    obs = audit[audit.decision == "keep"].copy()
    keep = obs.label.to_numpy()
    if not len(keep):
        raise ValueError("No cells passed QC. Check the channels and coordinates.")
    clean = np.where(np.isin(original, keep) & ~exclude, original, 0)
    obs["area_clean"], xy = geometry(clean, keep)
    obs["removed_px"] = obs.area_original - obs.area_clean
    return {"audit": audit, "obs": obs, "clean": clean, "xy": xy}


def match_nuclei(nuclei, masks):
    """Require a strict majority of each nucleus and reject ambiguous merges."""
    import pandas as pd

    ny, nx = np.nonzero(nuclei)
    nuc = nuclei[ny, nx].astype("int64")
    nuc_size = np.bincount(nuc)

    def match_one(mask):
        stride = int(mask.max()) + 1
        pair, n = np.unique(nuc * stride + mask[ny, nx], return_counts=True)
        seed, cell = np.divmod(pair, stride)
        good = (cell > 0) & (2 * n > nuc_size[seed])
        label = pd.Series(cell[good], index=seed[good])
        return label[~label.duplicated(keep=False)]

    matched = (
        pd.concat({k: match_one(mask) for k, mask in masks.items()}, axis=1)
        .dropna()
        .astype(int)
    )
    matched.index.name = "reference_nucleus"
    if not all(matched[k].is_unique for k in masks):
        raise ValueError("A cell was matched more than once.")
    return matched


def window(center, shape, size=96):
    """Return a square window clipped to the crop."""
    h, w = shape
    r = min(size // 2, h // 2, w // 2)
    x, y = np.clip(np.rint(center).astype(int), r, [w - r, h - r])
    return np.s_[y - r : y + r, x - r : x + r]


def background(image, names, win, membrane="NaK ATP"):
    """Scale the two display channels independently within a window."""

    def contrast(name):
        plane = image[names.index(name)][win]
        lo, hi = np.percentile(plane, [5, 99.8])
        return np.clip((plane - lo) / max(hi - lo, 1), 0, 1) ** 0.78

    d, m = contrast("DAPI"), contrast(membrane)
    return np.clip(np.stack([0.25 * d + 0.10 * m, 0.52 * d + 0.97 * m, d + 0.57 * m], -1), 0, 1)


def outline(im, labels):
    from skimage.segmentation import find_boundaries

    result = im.copy() * 0.84
    edge = find_boundaries(labels, mode="inner")
    result[edge] = result[edge] * 0.24 + 0.76
    return result


def panels(images, titles, mpp, scale=50):
    """Draw aligned intensity panels. The scale bar applies to all panels."""
    import matplotlib.pyplot as plt

    _fig, axes = plt.subplots(
        1, len(images), figsize=(3.9 * len(images), 4.3), layout="constrained"
    )
    for ax, title, im in zip(axes, titles, images):
        ax.imshow(im, interpolation="nearest")
        ax.set_title(title, loc="left", color="#243849", weight="normal", fontsize=13, pad=10)
        ax.axis("off")
    width = images[0].shape[1]
    while scale / mpp > width * 0.35:
        scale /= 2
    axes[0].plot(
        [0.06 * width, 0.06 * width + scale / mpp],
        [0.93 * width] * 2,
        color="white",
        lw=3,
        solid_capstyle="butt",
    )
    axes[0].text(0.06 * width, 0.89 * width, f"{scale:g} µm", color="white", fontsize=11)
    plt.show()


def spatial_layers(image, meta, masks, cells, exclude):
    """Align every label raster to the same pixel centers and slide coordinates."""
    import dask.array as da
    from spatialdata.models import Image2DModel, Labels2DModel
    from spatialdata.transformations import Identity, Scale, Sequence, Translation

    mpp = meta["um_per_px"]
    x0, y0 = meta["bounds_xyxy"][:2]
    names = meta["channels"]
    layers = {
        "bad_pixels": exclude.astype("uint8"),
        "cells_original": masks["dapi"]["original"],
    }
    for key, mask in masks.items():
        prefix = "nuclei" if key == "dapi" else key
        layers[prefix + "_raw"], layers[prefix + "_qc"] = mask["raw"], mask["qc"]
        layers[LINKS[key][1]] = cells[key]["clean"]
    coords = {
        "global": Identity(),
        "slide_um": Sequence(
            [
                Scale([mpp, mpp], axes=("x", "y")),
                Translation([(x0 - 0.5) * mpp, (y0 - 0.5) * mpp], axes=("x", "y")),
            ]
        ),
    }
    pixels = Image2DModel.parse(
        da.from_array(image, chunks=(1, 512, 512), name=False),
        dims=("c", "y", "x"),
        c_coords=names,
        transformations=coords,
    )
    labels = {
        k: Labels2DModel.parse(
            da.from_array(v, chunks=(512, 512)), dims=("y", "x"), transformations=coords
        )
        for k, v in layers.items()
    }
    return {"markers": pixels}, labels


def check_store(back, image, labels, tables):
    """Check channel order, raw pixels, masks, instance keys and intensities after I/O."""
    for j, plane in enumerate(image):
        np.testing.assert_array_equal(back.images["markers"].data[j].compute(), plane)
    for layer, arr in labels.items():
        np.testing.assert_array_equal(back.labels[layer].values, arr.values)
    for t, region in LINKS.values():
        a = back.tables[t]
        assert a.obs.region.eq(region).all() and a.obs.label.is_unique
        assert a.uns["spatialdata_attrs"]["instance_key"] == "label"
        assert list(back.images["markers"].c.values) == list(a.var_names)
        assert a.obs_names.equals(tables[t].obs_names)
        ids = np.unique(back.labels[region].values)
        np.testing.assert_array_equal(ids[ids > 0], a.obs.label)
        np.testing.assert_array_equal(a.layers["raw_mean"], tables[t].layers["raw_mean"])
        np.testing.assert_allclose(a.X, np.arcsinh(a.layers["raw_mean"] / 5))


def plot_means(sdata, win, markers):
    """Use a shared 99.5th percentile per channel across all three cell tables."""
    if len(markers) != 3:
        raise ValueError("Choose three markers for the composite.")

    def colorize(values, limit):
        colors = np.array([[0.30, 0.52, 1], [1, 0.27, 0.10], [0.06, 1, 0.64]])
        scaled = np.clip(values / np.maximum(limit, 1), 0, 1) ** 0.65
        return np.clip(scaled @ colors, 0, 1)

    signals = {k: sdata.tables[t][:, markers].layers["raw_mean"] for k, (t, _) in LINKS.items()}
    high = np.quantile(np.vstack(list(signals.values())), 0.995, axis=0)
    planes = sdata.images["markers"].sel(c=markers).data[:, win[0], win[1]].compute()
    maps = [colorize(planes.transpose(1, 2, 0), np.quantile(planes, 0.999, axis=(1, 2)))]
    for key, (t, region) in LINKS.items():
        ids = sdata.tables[t].obs.label.to_numpy()
        lut = np.zeros((int(ids.max()) + 1, 3))
        lut[ids] = colorize(signals[key], high)
        maps.append(lut[sdata.labels[region].data[win].compute()])
    panels(maps, ["Fluorescence", *TITLES], sdata.tables["table"].uns["um_per_pixel"])


if __name__ == "__main__":
    main()
