# QPTIFF → SpatialData

**0123 · r42　｜　5,724 个细胞　×　56 个蛋白　＋　DAPI**

[打开已执行的 Notebook](workflow.ipynb)　·　[查看分割脚本](segment.py)　·　[使用自己的原片](#使用自己的原片)

![0123 r42 同一视野的荧光信号、原始细胞边界和清理后的细胞均值](preview.png)

三幅图来自 0123 切片 r42 的同一处 512 × 512 px 视野，约 260 × 260 μm。蓝色为 DAPI，橙色为 PanCK，青绿色为 CD68。中图叠加清理前的扩展边界，右图将每个细胞的蛋白均值映射回保留像素。通道分别拉伸用于显示。

## 阅读真实运行结果

直接在 GitHub 打开 [workflow.ipynb](workflow.ipynb) 即可查看图和表。定量覆盖 3,500 × 3,300 px 的完整裁剪区。Notebook 展示了初始 7,227 个核如何经过面积筛选、外扩和坏区清理，最后得到 5,724 个细胞。以标签 3404 为例，去除 31 个坏像素后，用剩余 347 个像素复算每个通道的均值。

仓库提供渲染后的局部图像、矩阵节选和汇总结果。**重新执行需要本地数据**。原始 QPTIFF、无损裁剪、整数 mask、完整表达表、Zarr、几何标注和模型权重均未上传。

## 本地环境

使用 Python 3.13，在仓库根目录执行以下命令。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp workflow.ipynb local.ipynb
```

## 使用自己的原片

适用输入为 Akoya QPTIFF 的 series 0、level 0，像素类型 uint16，轴顺序 CYX，像素为正方形。每页 XML 应有唯一的 Biomarker 名称，包含 DAPI。示例坐标采用全片像素边界，顺序为 `x0 y0 x1 y1`，不含右边界和下边界。

**1　选择一种分割方式**

如已有同一视野的分割结果，可直接在 Notebook 环境中使用归档模式。NPZ 须包含 `raw / qc / final` 或 `_segmentation_raw / _segmentation_qc / _segmentation` 三个二维整数数组。脚本重建面积过滤与扩展结果，逐像素核对。缺少 DAPI 散列时，须自行确认切片和坐标相同。

```bash
python segment.py data/slide.qptiff --roi 26000 61000 29500 64300 \
  --masks data/masks.npz --out data/roi
```

如需运行 Cellpose-SAM，可在单独的 Python 3.11 环境中安装推理依赖，提供本地 cpsam 权重。默认使用 CPU，CUDA 环境可加 `--device cuda`。两种方式都要求输出目录尚未创建。

```bash
python -m pip install "cellpose==4.1.1" "scikit-image==0.26.0" \
  "tifffile==2026.3.3" "zarr==3.1.6" imagecodecs
python segment.py data/slide.qptiff --roi 26000 61000 29500 64300 \
  --model data/cpsam --out data/roi
```

**2　在本地副本中定量**

回到 Notebook 环境执行 `python -m jupyter lab local.ipynb`。第一格默认使用 `data/roi` 中的 CLI 输出，`data/bad.geojson` 为 QuPath 坏区，`data/rois.geojson` 为组织 ROI 边界。两份几何文件都使用全片像素坐标。

使用其他样本时，调整 ROI_NAME、VIEW、TISSUE 和 RGB。若没有坏区文件，设 `IGNORE = None`。若不限定组织多边形，设 `POLYGONS = None`。将 `VIEW` 设为 `None` 可从裁剪区左上角开始显示。省略人工过滤或改用其他分割后，细胞数量可能变化。

每次运行在 results 下新建目录。Git 仅跟踪明确列出的项目文件。请在被忽略的 local.ipynb 里分析真实数据，防止已跟踪的 Notebook 保存私有输出。

| 本地结果 | 内容 |
| --- | --- |
| `roi.zarr` | 完整 ROI 的原始通道、分阶段 mask、坏区和 AnnData |
| `cell_by_marker.csv` | 每个细胞的原始蛋白均值，移除 DAPI 列 |
| `label_audit.csv` | 原始核 ID、扩展标签、组织与伪影占比、过滤决定 |

在 SpatialData 中，`table.obs["label"]` 连接 `labels["cells"]`，`layers["raw_mean"]` 含 DAPI，`X` 使用 arcsinh(raw_mean / 5)。清理前的细胞 mask 另存为 `cells_original`。边界由核外扩 2 px 近似得到，不能保证与真实细胞膜重合。

## r42 核验

同一裁剪区使用历史分割与 CPU 重跑分割，经过相同的组织、伪影、坏区和 ROI 筛选，分别保留 **5,724** 和 **5,726** 个细胞。两次测量均含 56 个蛋白和 DAPI。完整核验数字见 [Notebook 末节](workflow.ipynb)。

单 ROI 教程不处理多裁剪区重叠去重。

分块拼接、面积过滤和部分图像处理规则沿用 CODEX Analysis SOP，相关授权见 [NOTICE](NOTICE)。
