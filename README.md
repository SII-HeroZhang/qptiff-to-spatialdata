# QPTIFF → SpatialData

从一块多重荧光 ROI 出发，把原图、原始分割和细胞 × 蛋白矩阵放在同一个坐标系中。

**[打开已运行的 Notebook](workflow.ipynb)**　·　[查看分割脚本](segment.py)　·　[使用自己的原片](#使用自己的原片)

![合成示例，依次为扩展细胞边界、移除的像素和按细胞均值着色的标签](preview.png)

左图白线是原始扩展边界，中图黄色是清理时移除的像素，右图按每个细胞保留像素的均值着色。蓝色为 DAPI，橙色为 PanCK，青绿色为 CD68。图像和示例矩阵由 Notebook 合成。

## 先运行示例

使用 Python 3.13，在仓库根目录执行以下命令。默认示例提供模拟核标签，无需原片、模型权重或 GPU。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter lab workflow.ipynb
```

从上到下运行 [workflow.ipynb](workflow.ipynb)。先看核外扩如何改变边界，再选出一个部分受污染的细胞，直接从原像素复算均值。最后回读 Zarr，核对图像、标签、通道顺序和表达矩阵。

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

回到 Notebook 环境执行 `cp workflow.ipynb local.ipynb`，再打开 `local.ipynb`。第一格设 `INPUT = Path("data/roi")`，按面板调整 TISSUE 和 RGB。需要人工过滤时，将 IGNORE 指向 QuPath 坏区 GeoJSON。要限定一个组织 ROI，同时填写 POLYGONS 和 ROI_NAME。两份几何文件均使用全片像素坐标。

每次运行在 results 下新建目录。Git 仅跟踪明确列出的项目文件。请在被忽略的 local.ipynb 里分析真实数据，防止已跟踪的 Notebook 保存私有输出。

| 本地结果 | 内容 |
| --- | --- |
| `roi.zarr` | 完整 ROI 的原始通道、分阶段 mask、坏区和 AnnData |
| `cell_by_marker.csv` | 每个细胞的原始蛋白均值，移除 DAPI 列 |
| `label_audit.csv` | 原始核 ID、扩展标签、组织与伪影占比、过滤决定 |

在 SpatialData 中，`table.obs["label"]` 连接 `labels["cells"]`，`layers["raw_mean"]` 含 DAPI，`X` 使用 arcsinh(raw_mean / 5)。清理前的细胞 mask 另存为 `cells_original`。边界由核外扩 2 px 近似得到，不能保证与真实细胞膜重合。

## r42 核验

同一裁剪区使用历史分割与 CPU 重跑分割，经过相同的组织、伪影、坏区和 ROI 筛选，分别保留 **5,724** 和 **5,726** 个细胞。两次测量均含 56 个蛋白和 DAPI。完整核验数字见 [Notebook 末节](workflow.ipynb)。

仓库只包含合成展示和上述研究汇总。真实原图、分割、单细胞表、几何标注及模型权重均由使用者在本地提供。单 ROI 教程不处理多裁剪区重叠去重。

分块拼接、面积过滤和部分图像处理规则沿用 CODEX Analysis SOP，相关授权见 [NOTICE](NOTICE)。
