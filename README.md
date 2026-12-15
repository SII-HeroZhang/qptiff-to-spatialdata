# QPTIFF → SpatialData

**0123 · r42　｜　同一块组织，三种分割，三张细胞 × 蛋白矩阵**

[打开已执行的 Notebook](workflow.ipynb)　·　[分割脚本](segment.py)　·　[本地复算](#本地复算)

![r42 同一视野的 DAPI 与 NaK ATP、核外扩、双通道 Cellpose-SAM 和 Mesmer 边界](preview.png)

白线是各方法通过面积筛选、尚未清理坏区的细胞边界。三组共用同一张 DAPI（蓝）和 NaK ATP（绿）底图。A 只用 DAPI 分割，B 和 C 同时使用两个通道。放大框约 260 × 260 μm，定量覆盖完整的 3,500 × 3,300 px 裁剪区。

## 三种方法

| 分支 | 输入 | 面积筛选 | 最终细胞数 | SpatialData 表 → 标签 |
| --- | --- | --- | ---: | --- |
| A · Cellpose 核外扩 | DAPI | 50–600 px² 的核外扩 2 px | 5,724 | `table` → `cells` |
| B · Cellpose-SAM | DAPI + NaK ATP | 100–2,500 px² 的全细胞 | 5,143 | `sam_table` → `sam_cells` |
| C · Mesmer | DAPI + NaK ATP | 100–2,500 px² 的全细胞 | 6,057 | `mesmer_table` → `mesmer_cells` |

A 使用项目归档的 Cellpose-SAM 核分割。B 与 C 在同一完整裁剪区重新推理，直接使用双通道预测的边界。三套结果分别经过组织、伪影、人工坏区和 ROI 过滤，独立计算 56 个蛋白和 DAPI 的均值。

完整 r42 中有 **4,383 个参考核** 在三种方法中都能唯一配对。Notebook 按空间重叠定位，展示同一个核周围的边界和表达差异。各方法的标签独立编号，不能按行号或相同 label 直接对齐。三次测量来自同一组织，计数不能相加。缺少人工描绘的全细胞真值时，数量和覆盖率只能用于比较，无法判定准确性排名。

## 本地复算

**只看结果**　直接打开 [workflow.ipynb](workflow.ipynb)。仓库提供渲染后的局部图像、表格节选和汇总统计。原始 QPTIFF、无损裁剪、完整 mask、单细胞矩阵、QuPath 标注、Zarr 和模型权重均留在本地。

**运行 Notebook**　使用 Python 3.13，在仓库根目录执行以下命令。实际数据分析使用被 Git 忽略的副本。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp workflow.ipynb local.ipynb
```

**推理环境**　仅在需要重跑时准备。将两个环境的 Python 解释器路径分别导出为 `CP_PYTHON` 和 `MESMER_PYTHON`。项目中实际使用的版本如下。

| 环境 | 依赖 | 本地模型 |
| --- | --- | --- |
| Cellpose · Python 3.11 | Cellpose 4.1.1、PyTorch 2.6.0、scikit-image 0.26、tifffile 2026.3.3、Zarr 3.1.6、imagecodecs | `data/models/cpsam` 文件 |
| Mesmer · Python 3.10 | DeepCell 0.12.10、deepcell-toolbox 0.12.1、tensorflow-macos 2.10、NumPy 1.26.4、scikit-image 0.25.2、tifffile 2025.5.10、Zarr 2.18.3 | `data/models/MultiplexSegmentation` SavedModel 目录 |

以上是本次测试环境。DeepCell 依赖与新版 SpatialData 不同，请单独准备。使用者自行提供适用于本地平台的模型和环境。脚本默认使用 CPU。

### 1　读取一次 QPTIFF，准备 A

输入为 Akoya QPTIFF 的 series 0、level 0，轴顺序 CYX，uint16、方形像素，XML 中 Biomarker 唯一。坐标顺序为 `x0 y0 x1 y1`，不含右边界和下边界。以下两种方式选一种，输出目录须尚未创建。

持有同一裁剪区的归档核分割时，在 Notebook 环境使用下方命令。NPZ 需有 `raw / qc / final` 或 `_segmentation_raw / _segmentation_qc / _segmentation`，包含原核、面积筛选后核、外扩细胞。若原文件没有 DAPI 散列，须另行确认来源与坐标。

```bash
python segment.py data/slide.qptiff --roi 26000 61000 29500 64300 \
  --masks data/masks.npz --out data/roi
```

从原片重新推理 A 时使用下方命令。新推理的标签可能与归档版本不同。

```bash
"$CP_PYTHON" segment.py data/slide.qptiff --roi 26000 61000 29500 64300 \
  --method cellpose --model data/models/cpsam --out data/roi
```

### 2　共享原始强度缓存，运行 B 和 C

```bash
"$CP_PYTHON" segment.py data/roi --method cellpose-sam \
  --membrane "NaK ATP" --model data/models/cpsam --out data/three/cellpose-sam.npz

"$MESMER_PYTHON" segment.py data/roi --method mesmer \
  --membrane "NaK ATP" --model data/models/MultiplexSegmentation --out data/three/mesmer.npz
```

也可省略这两条命令，在 Notebook 第一格设置 `RERUN = {"sam", "mesmer"}`。如需在已有裁剪区重跑三种分割，设为 `{"dapi", "sam", "mesmer"}`。新推理写入独立子目录。默认 `RERUN = set()` 直接使用已有预测。更换膜染时，须将 MEMBRANE 和两种双通道推理的通道名一起更改。

### 3　逐格执行并检查结果

```bash
python -m jupyter lab local.ipynb
```

r42 使用 `data/bad.geojson` 的 Ignore 面对象和 `data/rois.geojson` 中名为 r42 的多边形。两份几何文件都采用全片像素坐标。换用自己的原片时，调整 ROI_NAME、VIEW、TISSUE、RGB。如缺少标注，可分别设 `IGNORE = None`、`POLYGONS = None` 跳过，并预期过滤结果发生变化。

每次执行在 `results/three-*` 下写入一份 `roi.zarr`、三份 `*_cell_by_marker.csv`、三份 `*_label_audit.csv`，以及 `summary.csv` 和 `matched_labels.csv`。每张 AnnData 表的 `layers["raw_mean"]` 含 DAPI，`X` 为 arcsinh(raw_mean / 5)。导出的蛋白表已去除 DAPI。多裁剪区之间的重复实例清理不在本教程范围内。

分块拼接、面积过滤和部分图像处理规则沿用 CODEX Analysis SOP，相关授权见 [NOTICE](NOTICE)。
