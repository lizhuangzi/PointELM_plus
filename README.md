# PointELM++

Code for **PointELM++: Backpropagation-Free Point Cloud Segmentation with Exemplar-Node
Extreme Learning Machines** (submitted to IEEE Transactions on Multimedia).

PointELM++ fits a point cloud model without gradients. A frozen random EdgeConv encoder
gives a feature for every point; a hidden layer of radial basis nodes centred on
label-balanced training exemplars maps it to activations; and the output weights are
the ridge solution computed from two sufficient statistics,

```
G = Φᵀ Φ   (H × H),     B = Φᵀ Y   (H × C),     (G + λI) W = B,
```

accumulated in double precision in one pass over the data. The activation matrix of the
2.9 × 10⁷ training points of ShapeNetPart is never stored, every smaller nested model is
a leading block of the same statistics, and new labelled data are absorbed exactly by
adding their contributions to `G` and `B`.

## Installation

```bash
pip install -r requirements.txt   # PyTorch with CUDA, NumPy, SciPy, scikit-learn, h5py
```

The code was tested with Python 3.10, PyTorch 2.5 (CUDA 12.4), NumPy 1.26 and
scikit-learn 1.7 on one NVIDIA GeForce RTX 2080 Ti.

## Data

Download ShapeNetPart (`shapenetcore_partanno_segmentation_benchmark_v0_normal`) and pass
its root with `--data`. On first use, every shape is reduced to 2,048 points with a fixed
per-shape random generator and cached in `--cache` (about 0.6 GB); the sampling is
deterministic, so every run sees the same points.

**Overlap-filtered split.** The published training and validation lists share 26 shape
files with the test list. For test results these shapes are removed from training, which
leaves 13,972 training shapes and all 2,874 test shapes. With `--split validation` the
model is fitted on the 12,128 training shapes and evaluated on the 1,870 validation
shapes. Both splits are listed in [`splits/shapenetpart_splits.json`](splits/shapenetpart_splits.json)
as `<synset folder>/<shape id>`:

| Key | Shapes |
|---|---|
| `test_split.train` | 13,972 |
| `test_split.test` | 2,874 |
| `test_split.excluded_from_train` | 26 (also in the test list) |
| `validation_split.train` | 12,128 |
| `validation_split.validation` | 1,870 |

The loader derives the splits from the dataset's own lists and checks them against this
file.

## Part segmentation

```bash
# main configuration: two-layer encoder (k = 80) with object context, 1,024 nodes
python scripts/part_seg.py --data /path/to/shapenetcore_partanno_segmentation_benchmark_v0_normal \
    --split test --seed 0 --nodes 1024

# one pass, four nested budgets
python scripts/part_seg.py --data ... --seed 0 --nodes 1024 2048 4096 8192
```

`--seed` selects the random encoder (the paper reports the mean over seeds 0, 1, 2).
The encoder can be varied with `--layers`, `--k`, `--channels` and `--no-context`, and the
readout with `--gamma` and `--lam`. Results are written to `results/<split>/seed<s>/results.json`.

Test results (%, mean over three seeds, known object category with the legal-part mask):

| Hidden layer | H | Class mIoU | Instance mIoU |
|---|---|---|---|
| Random nodes (rule of PointELM) | 1,024 | 63.86 | 75.62 |
| **Balanced exemplars (default)** | 1,024 | **73.15** | **76.28** |
| Balanced exemplars | 2,048 | 74.66 | 77.91 |
| Balanced exemplars | 4,096 | 75.74 | 79.16 |
| Balanced exemplars | 8,192 | 76.24 | 80.23 |

With this code, seeds 0, 1 and 2 give 73.32 / 76.23, 72.96 / 76.35 and 73.15 / 76.26
(class / instance mIoU), i.e. 73.15 ± 0.18 and 76.28 ± 0.06 (present-only 75.87 ± 0.11).
The default model fits from raw inputs, including encoding, node selection, accumulation
and the solve, in about 12 minutes on one RTX 2080 Ti, with less than 0.6 GiB of GPU memory.

## Object classification

Classification keeps the readout of PointELM (random training clouds as exemplars,
radius d_max / sqrt(2H), gamma = 1e-3); its output weights are computed from the same
sufficient statistics with lambda = 1e-10, which gives the predictions of the
pseudoinverse (`--check-pinv` reports the agreement) while allowing exact updates.

```bash
# ModelNet40: official modelnet40_ply_hdf5_2048 folder, first 1,024 points per object
python scripts/classification.py --dataset modelnet40 --data /path/to/modelnet40_ply_hdf5_2048

# ScanObjectNN: official h5_files folder (main_split, main_split_nobg)
python scripts/classification.py --dataset scanobjectnn --data /path/to/h5_files --variant OBJ_BG
python scripts/classification.py --dataset scanobjectnn --data /path/to/h5_files --variant OBJ_ONLY
python scripts/classification.py --dataset scanobjectnn --data /path/to/h5_files --variant PB_T50_RS
```

ModelNet40 uses two EdgeConv layers with k = 80 (default DGCNN initialisation), max and
mean pooling and 2,048 exemplars, with encoder seeds 0, 1, 2. ScanObjectNN uses the
four-layer encoder of PointELM (k = 40, 40, 45 for the three variants), mean pooling,
standardized coordinates, three sampled views per training object and 1,024 exemplars,
with encoder seeds 1234, 1235, 1236. Test accuracy (%, mean over the three seeds):

| Dataset | OA | AA |
|---|---|---|
| ModelNet40 | 88.87 | 83.60 |
| ScanObjectNN OBJ_BG | 70.97 | 64.87 |
| ScanObjectNN OBJ_ONLY | 72.75 | 66.47 |
| ScanObjectNN PB_T50_RS | 56.73 | 48.69 |

With this code, every seed reproduces the test predictions of the paper exactly, and the
ridge solution agrees with the pseudoinverse on every test object. One run takes about
40 s (ModelNet40, OBJ_BG, OBJ_ONLY) to 3.5 min (PB_T50_RS) on one RTX 2080 Ti.

## Scene segmentation

```bash
# S3DIS in the Pointcept layout (Area_x/room/{coord,color,segment}.npy); test on Area 5
python scripts/scene_seg.py --dataset s3dis --data /path/to/s3dis --features desc --budget 1500000
python scripts/scene_seg.py --dataset s3dis --data /path/to/s3dis --features graph --seed 0 --budget 300000

# Toronto-3D (L001.ply, L002.ply, L003.ply, L004.ply in one folder); test on L002
python scripts/scene_seg.py --dataset toronto3d --data /path/to/Toronto_3D --features graph --seed 0
```

Every variant uses 46 coordinates per voxel (raw inputs and geometric descriptors):
`--features desc` uses them alone, `graph` appends the random graph features and `radius`
appends random features of three radii. The random features are never used alone. S3DIS uses
30,000, 300,000 or 1,500,000 labelled voxels of Areas 1-4 and 6; Toronto-3D uses 1,500,000 of
L001, L003 and L004. The settings (`scenes.READOUTS`) were selected on Area 6 and on L004.
Test mIoU (%), mean over seeds 0, 1 and 2 for `graph` and `radius`:

| Features | S3DIS 30k | S3DIS 300k | S3DIS 1.5M | Toronto-3D 1.5M |
|---|---|---|---|---|
| `desc` | 39.25 | 40.07 | 40.42 | 52.83 |
| `graph` | 36.98 | 38.25 | 38.50 | 54.58 |
| `radius` | 39.25 | 40.27 | 40.07 | 52.60 |

`--nodes random` and `--no-class-weights` switch off the two parts of the readout. With
descriptors and 1.5M labels on S3DIS, class weights add 3.7 points and label-balanced nodes
0.4 points. The experiments on Sonata features are not included.

This code was run end to end with seed 0 on Toronto-3D (all three features) and on S3DIS with
30k labels (`graph` and `radius`). It gives the mIoU of the paper's runs (52.83, 54.75, 52.80,
36.86 and 38.91), and at most 14 predictions per run differ. The descriptors are computed on
the CPU and take most of the time: the S3DIS runs take about 70 minutes with `graph` and
several hours with `radius`.

## Exact updates

```bash
# labelled shapes arrive in six stages; nodes fixed after the first stage
python scripts/incremental.py --data ... --mode stages --seed 0

# eight new categories arrive after the first eight
python scripts/incremental.py --data ... --mode categories --seed 0
```

The staged update ends with exactly the same output weights and point predictions as a
single fit on all shapes, while keeping only the 8.4 MiB of statistics between stages.
In the category experiment, 1,024 balanced nodes selected from the new categories are
appended without revisiting the old shapes, which matches the joint fit of all 2,048
nodes.

## Using the components

```python
from pointelmpp import FrozenEncoder, RBFLayer, SufficientStatistics, balanced_exemplars, reference_radius

enc = FrozenEncoder(seed=0).cuda()          # (N, 3) points + category -> (N, 2112) features
feats = enc.encode(points, category)

layer = RBFLayer(centers, radius, gamma=1e-3)      # exemplar RBF nodes
stats = SufficientStatistics(len(centers), classes=50)
stats.add(layer(feats), labels)                    # repeat for every batch of training data
W = stats.solve(lam=1e-4)                          # or stats.solve(lam, nodes=512) for a nested model
scores = layer(test_feats) @ W
```

`SufficientStatistics(..., per_class=True)` keeps `G` and `B` per class, so that class
weights (`pointelmpp.class_weights`) can be changed after the fact without refitting.

## Repository layout

```
pointelmpp/encoder.py       frozen random EdgeConv encoder with object context
pointelmpp/nodes.py         label-balanced exemplar order, radius rule, class weights
pointelmpp/readout.py       RBF layer, float64 sufficient statistics, ridge solve
pointelmpp/shapenetpart.py  ShapeNetPart sampling, splits and metrics
pointelmpp/pipeline.py      node selection, accumulation pass and evaluation
pointelmpp/classification.py ModelNet40 and ScanObjectNN loading and readout
pointelmpp/scenes.py        S3DIS and Toronto-3D voxels, descriptors, random features, readout
scripts/part_seg.py         part segmentation
scripts/classification.py   object classification
scripts/scene_seg.py        scene segmentation
scripts/incremental.py      staged and category-incremental updates
splits/                     overlap-filtered ShapeNetPart split
```

## Citation

```bibtex
@article{pointelmpp,
  title   = {PointELM++: Backpropagation-Free Point Cloud Segmentation with Exemplar-Node
             Extreme Learning Machines},
  author  = {},
  journal = {IEEE Transactions on Multimedia},
  note    = {under review}
}
```

## License

Released under the MIT License (see `LICENSE`).
