# From QPTIFF to SpatialData

Compare three ways to segment a CODEX image and trace each protein measurement back to the pixels that produced it.

**[Read the tutorial](workflow.ipynb)** · [Run locally](#run-locally) · [Segmentation](segment.py) · [Analysis](analysis.py)

![DAPI and NaK ATP fluorescence beside three sets of cell outlines from the same tissue region](preview.png)

*Slide 0123, region r42. White outlines show the predicted boundaries over DAPI (blue) and NaK ATP (green).*

## Run locally

The [executed notebook](workflow.ipynb) includes the r42 results. Raw images, masks and weights stay local.

| Starting point | What you need |
| --- | --- |
| Read the tutorial | Open the notebook on GitHub |
| Prepared crop and three mask archives | Install the notebook environment, then [open your local copy](#open-the-notebook) |
| Your own QPTIFF | Follow all steps below. Check [Mesmer weight availability](#mesmer) first |

### Notebook environment

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run the commands in one Bash or Zsh session from the repository root. The examples use CPU inference on Linux x86-64 or Apple silicon.

```bash
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r requirements.txt
mkdir -p data/models
```

### Cellpose-SAM

Both Cellpose runs use the same [cpsam checkpoint](https://huggingface.co/mouseland/cellpose-sam/blob/main/cpsam) (1.23 GB). Download it once and verify its SHA-256 before inference.

```bash
uv venv --python 3.11 .venv-cp
export CP_PYTHON="$PWD/.venv-cp/bin/python"
uv pip install --python "$CP_PYTHON" --torch-backend cpu \
    cellpose==4.1.1 torch==2.6.0 torchvision==0.21.0 \
    'scikit-image>=0.25,<0.26' 'tifffile>=2025.6.11' 'zarr>=3,<4'

sha=e1440429eb384f95afe32bcba6510f90d518eaedc917ede549bed6804004abe2
curl -fL --retry 3 -C - -o data/models/cpsam.part \
    https://huggingface.co/mouseland/cellpose-sam/resolve/main/cpsam &&
    echo "$sha  data/models/cpsam.part" | shasum -a 256 -c - &&
    mv data/models/cpsam.part data/models/cpsam
```

### Mesmer

This workflow uses the TensorFlow SavedModel from [DeepCell 0.12.10](https://github.com/vanvalenlab/deepcell-tf/blob/0.12.10/deepcell/applications/mesmer.py). The [old download portal](https://users.deepcell.org/) has closed. The current [PyTorch checkpoints](https://huggingface.co/vanvalenlab/torch-mesmer) are incompatible with this script.

Use a [licensed](https://github.com/vanvalenlab/deepcell-auth/blob/main/ASSET_LICENSE) copy of `MultiplexSegmentation-9.tar.gz` or a cached SavedModel. If you need the legacy archive, [request it from the maintainers](https://github.com/vanvalenlab/deepcell-tf/issues/new). Both Cellpose runs work independently.

<details>
<summary>Install Mesmer and prepare the weights</summary>

DeepCell Toolbox builds a native extension. Install a C/C++ compiler first (Xcode Command Line Tools on macOS or `build-essential` on Ubuntu). This inference-only setup matches the TensorFlow 2.10 runtime used for r42. The final command skips DeepCell’s training dependencies and its TensorFlow 2.8 and Spektral 1.0 pins.

```bash
uv venv --python '>=3.10.12,<3.11' .venv-mesmer
export MESMER_PYTHON="$PWD/.venv-mesmer/bin/python"
TF=tensorflow
if [ "$(uname -s)" = Darwin ]; then TF=tensorflow-macos; fi
uv pip install --python "$MESMER_PYTHON" \
    "$TF==2.10.0" numpy==1.26.4 'setuptools<81' 'opencv-python-headless<4.12' \
    deepcell-tracking==0.6.5 deepcell-toolbox==0.12.1 scikit-image==0.25.2 \
    'zarr<3' 'numcodecs<0.16' matplotlib 'pydot<2' spektral==1.3.1
uv pip install --python "$MESMER_PYTHON" --no-deps deepcell==0.12.10
```

**From an archive.** Place the file in `data/models/`. Check the [upstream MD5](https://github.com/vanvalenlab/deepcell-tf/blob/0.12.10/deepcell/applications/mesmer.py#L42-L44) before extracting it.

```bash
"$MESMER_PYTHON" - <<'PY'
from hashlib import md5
from pathlib import Path
from tarfile import open as open_tar

archive = Path("data/models/MultiplexSegmentation-9.tar.gz")
if md5(archive.read_bytes()).hexdigest() != "a1dfbce2594f927b9112f23a0a1739e0":
    raise SystemExit("Unexpected Mesmer archive. Check the file and version.")
with open_tar(archive) as model:
    model.extractall(archive.parent, filter="data")
PY
```

**From the DeepCell cache.** If you already have the extracted model, skip the archive step and link the directory containing `saved_model.pb` and `variables/`.

```bash
ln -s "$HOME/.deepcell/models/MultiplexSegmentation" data/models/
```

Verify that DeepCell can load the model.

```bash
"$MESMER_PYTHON" - <<'PY'
from deepcell.applications import Mesmer
from tensorflow.keras.models import load_model

model = load_model("data/models/MultiplexSegmentation", compile=False)
Mesmer(model=model)
print("Mesmer ready")
PY
```

</details>

### Segment a region

Place your Akoya QPTIFF at `data/slide.qptiff`. The full-resolution series must be uint16 CYX with square pixels, a DAPI channel and unique XML Biomarker names. Replace the r42 bounds with your own level-0 pixel coordinates `x0 y0 x1 y1` (upper bounds excluded). Use the exact membrane marker name from your slide. Choose fresh paths for each output.

```bash
# Extract the crop, segment nuclei and expand each nucleus by 2 px.
"$CP_PYTHON" segment.py data/slide.qptiff --roi 26000 61000 29500 64300 \
    --model data/models/cpsam --out data/roi

# Reuse the same pixels for both whole-cell models.
"$CP_PYTHON" segment.py data/roi --method cellpose-sam --membrane "NaK ATP" \
    --model data/models/cpsam --out data/three/cellpose-sam.npz

"$MESMER_PYTHON" segment.py data/roi --method mesmer --membrane "NaK ATP" \
    --model data/models/MultiplexSegmentation --out data/three/mesmer.npz
```

<details>
<summary>Reuse an existing nuclear segmentation</summary>

Run the first command with `.venv/bin/python` and replace `--model data/models/cpsam` with `--masks data/masks.npz`. The archive must contain original nuclei, filtered nuclei and expanded cells under `raw`, `qc` and `final`. Confirm the slide and crop coordinates if the archive lacks a DAPI checksum.

</details>

### Open the notebook

The comparison reads `data/roi/{image.npy,roi.json,masks.npz}` and `data/three/{cellpose-sam.npz,mesmer.npz}`. Keep `rerun=()` to use these files without loading any models. To repeat inference, export `CP_PYTHON` and `MESMER_PYTHON` in the shell that starts Jupyter.

```bash
cp -n workflow.ipynb local.ipynb
.venv/bin/python -m jupyterlab local.ipynb
```

Before running all cells, edit the local copy for your slide.

- Set `membrane` and choose a viewing window inside the crop.
- Set `ignore = None` and `polygons = None` unless you have QuPath annotations in slide pixels. If using polygons, set `roi_name` to your region.
- Adapt the QC and plotting channels to your panel. The example uses Pan-Cytokeratin, CD45 and CD68.

Each run saves a new SpatialData store and cell-by-marker tables under `results/`.

[Attribution and license notice](NOTICE)
