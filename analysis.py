"""Analysis functions for workflow.ipynb. Model inference lives in segment.py."""

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import NamedTuple

import dask.array as da
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from shapely.geometry import shape
from skimage import filters, morphology
from skimage.segmentation import find_boundaries
from spatialdata.models import Image2DModel, Labels2DModel
from spatialdata.transformations import Identity, Scale, Sequence, Translation

import segment

LINKS = {
    "dapi": ("table", "cells"),
    "sam": ("sam_table", "sam_cells"),
    "mesmer": ("mesmer_table", "mesmer_cells"),
}
TITLES = ["Nuclear expansion", "Cellpose-SAM", "Mesmer"]

# Load the three predictions, optionally rerunning individual models.


def run_models(root, rerun, membrane):
    """Preserve earlier masks when the notebook requests a new prediction."""
    folder = root.parent / "three"
    paths = {
        "dapi": root / "masks.npz",
        "sam": folder / "cellpose-sam.npz",
        "mesmer": folder / "mesmer.npz",
    }
    if not rerun:
        return paths
    if not set(rerun) <= paths.keys():
        raise ValueError("Choose from dapi, sam and mesmer.")
    folder.mkdir(exist_ok=True)
    fresh = Path(tempfile.mkdtemp(dir=folder, prefix="rerun-"))
    for key in sorted(rerun):
        method = segment.METHODS[key]
        python = os.environ["MESMER_PYTHON" if key == "mesmer" else "CP_PYTHON"]
        model = root.parent / "models" / ("MultiplexSegmentation" if key == "mesmer" else "cpsam")
        paths[key] = fresh / f"{method}.npz"
        cmd = [python, segment.__file__, str(root), "--method", method, "--model", str(model)]
        if key != "dapi":
            cmd.extend(["--membrane", membrane])
        subprocess.run([*cmd, "--out", str(paths[key])], check=True)
    return paths


def read_masks(root, image, meta, *, membrane="NaK ATP", rerun=()):
    """Verify that all predictions refer to the same DAPI image and membrane stain."""
    names = meta["channels"]
    if membrane == "DAPI" or membrane not in names:
        raise ValueError("Select a membrane marker distinct from DAPI.")
    dapi = image[names.index("DAPI")]
    if segment.digest(dapi) != meta["dapi_sha256"]:
        raise ValueError("The DAPI image differs from the ROI metadata.")
    mem_hash = segment.digest(image[names.index(membrane)])
    masks = {}
    for key, path in run_models(root, rerun, membrane).items():
        raw, qc, original, info = segment.read_archive(path, dapi, whole_cell=key != "dapi")
        if key != "dapi" and (
            info["method"] != segment.METHODS[key]
            or info["membrane"] != membrane
            or info["membrane_sha256"] != mem_hash
            or not np.isclose(info["mpp"], meta["um_per_px"], rtol=1e-9)
        ):
            raise ValueError(f"Check the model, membrane channel and pixel size for {key}.")
        provenance = {k: info[k] for k in ("version", "model_sha256") if k in info}
        masks[key] = {"raw": raw, "qc": qc, "original": original, "info": provenance}
    return masks


# Quality control and instance matching


def image_qc(image, names, channels):
    """Use an 8-fold tissue preview and full-resolution saturation and brightness masks."""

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


def ignore_regions(path, bounds):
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
            if geom.intersects(shapely.box(*bounds)):
                yield geom


def raster(regions, left, top, width, bottom, bounds):
    x0, y0, x1, y1 = bounds
    h, w = y1 - y0, x1 - x0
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
            out[a - y0 : b - y0] |= np.asarray(layer)[a - start : b - start, x0 - left : x1 - left]
    return out


class Annotations(NamedTuple):
    bad: np.ndarray
    exclude: np.ndarray
    target: shapely.Geometry | None


def annotations(meta, *, ignore=None, polygons=None, roi=None):
    """Rasterize QuPath exclusions and select a named ROI in slide coordinates.

    The original analysis used 512-row strips. Test overlap on the crop grid
    and remove the union of bad pixels from both the slide and crop grids.
    """

    x0, y0, x1, y1 = meta["bounds_xyxy"]
    w = x1 - x0

    bounds = meta["bounds_xyxy"]
    regions = list(ignore_regions(ignore, bounds)) if ignore else []
    _, full_h, full_w = meta["shape_cyx"]
    bad = raster(regions, x0, y0, w, y1, bounds)
    exclude = bad | raster(regions, 0, 0, full_w, full_h, bounds)

    target = None
    if polygons is not None:
        features = json.loads(polygons.read_text())["features"]
        hits = [shape(f["geometry"]) for f in features if f["properties"].get("name") == roi]
        if len(hits) != 1:
            raise ValueError(f"Expected one polygon named {roi!r}, found {len(hits)}")
        target = hits[0]
    return Annotations(bad, exclude, target)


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
        pd.concat({k: match_one(mask) for k, mask in masks.items()}, axis=1).dropna().astype(int)
    )
    matched.index.name = "reference_nucleus"
    if not all(matched[k].is_unique for k in masks):
        raise ValueError("A cell was matched more than once.")
    return matched


# SpatialData assembly and validation


def spatial_layers(image, meta, masks, cells, exclude):
    """Align every label raster to the same pixel centers and slide coordinates."""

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


# Figure panels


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

    result = im.copy() * 0.84
    edge = find_boundaries(labels, mode="inner")
    result[edge] = result[edge] * 0.24 + 0.76
    return result


def panels(images, titles, mpp, scale=50):
    """Draw aligned intensity panels. The scale bar applies to all panels."""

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
