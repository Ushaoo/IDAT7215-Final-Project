# IDAT7215 Group 06 — 3D printing defect classification

This source package accompanies the written report. It contains the 40-image laboratory evaluation and the four-fold grouped evaluation, with the code, model-head checkpoints, predictions and figures for both.

| Folder | Contents |
|---|---|
| `01_Original_Experiment/` | Fixed 271-image manifest, four-model training, perturbation experiments, CPU benchmark, original Grad-CAM panels and three-person blind review |
| `02_Grouped_Experiment/` | Manifest of 4,845 image files, training and evaluation code, four-fold predictions, pooling comparisons, robustness tests, timings and report figures |
| `03_Reference_Materials/` | Author-supplied research notebooks and source/version records |

Install Python 3.12. From this folder, run `python -m pip install -r requirements.txt`. Run the commands in a shell or the terminal in VS Code. Use a new output path for a rerun.

## Regenerate figures and check results

These commands use the included tables and predictions. They require the data-processing and plotting dependencies from requirements.txt.

```sh
python reproduce.py verify-grouped
python reproduce.py grouped-figures ./rerun/grouped-figures
python reproduce.py original-review ./rerun/original-review
```

The first command checks the reference and stress-test records against test-set membership and recalculates metrics from the predictions. The figure command creates the grouped report figures. The final command recalculates the original lab models' human-review votes and agreement. For Table 4, read the count of yes votes divided by 60 judgments per model.

## Original laboratory experiment

Run the following commands from `01_Original_Experiment/`. `data/split.csv` records 190 training, 41 validation and 40 test images.

```sh
python -m m4.fetch_data --data-root ./rerun/lab_images
python -m m3.train --arch vgg16 --data-root ./rerun/lab_images --device mps --output ./rerun/vgg16
python -m m3.train --arch mobilenet_v2 --data-root ./rerun/lab_images --device mps --output ./rerun/mobilenet_v2
python -m m4.train --arch resnet50 --data-root ./rerun/lab_images --device mps --output ./rerun/resnet50
python -m m4.train --arch mobilenet_v3_small --data-root ./rerun/lab_images --device mps --output ./rerun/mobilenet_v3_small
python m2/run_m3_robustness.py --m3-repo . --data-root ./rerun/lab_images --split-csv data/split.csv --output-dir ./rerun/m3_robustness
python m2/run_m4_robustness.py --m4-repo . --data-root ./rerun/lab_images --split-csv data/split.csv --output-dir ./rerun/m4_robustness
python m2/plot_robustness.py --results m2/results/robustness_results_all_models.csv --output ./rerun/original_robustness.png
python m2/benchmark_all_models.py --m3-repo . --m4-repo . --data-root ./rerun/lab_images --split-csv data/split.csv --output ./rerun/efficiency_cpu.csv
```

Choose `--device cpu` on systems without MPS. The architecture modules recreate the frozen official ImageNet backbones on first use. The saved `best_head.pt` files contain the learned classification heads. After the downloads above, the Grad-CAM panels can be regenerated from those checkpoints:

```sh
python -m m5.generate_gradcam \
  --model VGG16=m3/results/vgg16/best_head.pt \
  --model MobileNetV2=m3/results/mobilenet_v2/best_head.pt \
  --model ResNet50=m4/results/resnet50/best_head.pt \
  --model MobileNetV3-Small=m4/results/mobilenet_v3_small/best_head.pt \
  --data-root ./rerun/lab_images --split-csv data/split.csv \
  --output ./rerun/original_gradcam --samples 20 --seed 42
```

The original review archives use the original panel identifiers. A fresh Grad-CAM run assigns new identifiers. The archived panels and their original votes remain available in `m5/results/blind/images/` and `m8/results/`, respectively.

## Grouped experiment from the input images

From the source package root, place the following source archives and official backbones in a writable folder:

- `smis_source.zip` from [AMdataset, version 52fe75d](https://codeload.github.com/mahsan2/AMdataset/zip/52fe75dec70c1e8046493b4e3256f8f752a4d39d)
- `kaggle_source.zip` from [Justin Ruan's dataset v1](https://www.kaggle.com/datasets/justin900429/3d-printer-defected-dataset)
- Torchvision ImageNet V1 weights [VGG16](https://download.pytorch.org/models/vgg16-397923af.pth), [MobileNetV2](https://download.pytorch.org/models/mobilenet_v2-b0353104.pth), [ResNet50](https://download.pytorch.org/models/resnet50-0676ba61.pth) and [MobileNetV3-Small](https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth)

The data and weights are separate downloads. SHA-256 values and attribution are recorded in [source records](03_Reference_Materials/SOURCES.md).

```sh
python reproduce.py grouped-train ../inputs ../feature-cache ./rerun/grouped --device mps
python reproduce.py grouped-figures ./rerun/grouped-figures --results ./rerun/grouped
```

Use `--device cpu` on non-MPS systems. The feature extractor uses the selected device, and the grouped classification heads train on the CPU. The source includes the 64 seed-42 heads. Each head belongs to a specific architecture, fold and training condition. Predicted probabilities and metrics are included for all recorded seeds.

## Protocol and evidence

The original models use the fixed laboratory split. The grouped experiment assigns all laboratory images to training, and puts each Kaggle filename family wholly in one partition within a fold. It compares raw mixed training, expanded data with local pooling, expanded data with global pooling, and global pooling with balanced loss.

- `01_Original_Experiment/m2/results/robustness_results_all_models.csv` contains the original baseline and perturbation results. `m3/results/comparison.csv` and `m4/results/comparison.csv` hold the original clean metrics for their model pairs.
- `01_Original_Experiment/m8/results/` contains the original panel-level human votes and agreement. The associated panels are under `01_Original_Experiment/m5/results/blind/images/`.
- `02_Grouped_Experiment/grouped/results/summary.csv` and `fold_summary.csv` hold the grouped macro metrics. The stress tables use seed 42, and each confusion matrix pools 1,557 predictions.
- `02_Grouped_Experiment/grouped/report/figures/` holds the grouped figures and qualitative Grad-CAM examples used in the report. The dataset and heatmap figures can be located through the captions in the report.
