# From QPTIFF to SpatialData

Compare three ways to segment a CODEX image and trace each protein measurement back to the pixels that produced it.

**[Read the tutorial](workflow.ipynb)** · [Run locally](#run-locally) · [Segmentation](segment.py) · [Analysis](analysis.py)

![DAPI and NaK ATP fluorescence beside three sets of cell outlines from the same tissue region](preview.png)

*Slide 0123, region r42. White outlines show the predicted boundaries over DAPI (blue) and NaK ATP (green).*

## Run locally

The notebook includes the results for r42. To rerun it, use Python 3.13 and provide your own image and masks or model weights. Raw study data are excluded.

```bash
python -m pip install -r requirements.txt
cp workflow.ipynb local.ipynb
python -m jupyter lab local.ipynb
```

<details>
<summary>Prepare a QPTIFF image and run all three methods</summary>

Set `CP_PYTHON` and `MESMER_PYTHON` to the Python executables in the two inference environments. These are the versions used for r42.

| Environment | Model | Local weights |
| --- | --- | --- |
| Python 3.11 · PyTorch 2.6 | Cellpose 4.1.1 | `data/models/cpsam` |
| Python 3.10 · TensorFlow 2.10 for macOS | DeepCell 0.12.10 | `data/models/MultiplexSegmentation` |

Both environments need NumPy, SciPy, scikit-image, tifffile and Zarr. Install imagecodecs in the environment that reads the slide.

**Extract the region and segment nuclei.** Supply an Akoya QPTIFF with a full-resolution uint16 CYX series, square pixels and unique XML Biomarker names. Replace the example bounds with your own pixel coordinates in the order `x0 y0 x1 y1`. The upper bounds are exclusive.

```bash
"$CP_PYTHON" segment.py data/slide.qptiff --roi 26000 61000 29500 64300 \
    --model data/models/cpsam --out data/roi
```

To reuse a nuclear segmentation, run the command in the notebook environment with `python` and replace `--model data/models/cpsam` with `--masks data/masks.npz`. The archive must contain the original nuclei, filtered nuclei and expanded cells under `raw`, `qc` and `final`. Confirm the slide and crop coordinates if the archive lacks a DAPI checksum.

**Segment whole cells.** Both models reuse the extracted pixels. Use the exact membrane marker name from the slide.

```bash
"$CP_PYTHON" segment.py data/roi --method cellpose-sam --membrane "NaK ATP" \
    --model data/models/cpsam --out data/three/cellpose-sam.npz

"$MESMER_PYTHON" segment.py data/roi --method mesmer --membrane "NaK ATP" \
    --model data/models/MultiplexSegmentation --out data/three/mesmer.npz
```

**Run the notebook.** Update the channel names and image window in the first section. The example uses QuPath exclusions in `data/bad.geojson` and ROI polygons in `data/rois.geojson`, both in slide pixels. Set either path to `None` to omit that filter. Each run writes a new directory under `results/`.

</details>

[Attribution and license notice](NOTICE)
