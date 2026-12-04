# Group 6 补充实验图表

所有图表由已保存的数据和逐图预测生成。图中使用英文术语便于插入英文报告。

| 图号 | 数据与读法 |
|---|---|
| 01 | 全部 4,845 张图的来源及每折用途。1,557 张 Kaggle 图在四折中分别接受一次留出测试 |
| 02 | Kaggle 原分类头在随机切分和按文件名前缀分组切分下的平均 Macro-F1。两种协议的训练量和测试组成也不同 |
| 03–05 | 四种方案的平均消融、每折分数及三种训练种子的波动 |
| 06 | 四个模型各一张图。每张图包含四个方案的混淆矩阵。使用种子 42，合并四折的 1,557 个预测。行是真实类别，列是预测类别，百分比按真实类别的行总数计算 |
| 07 | 每个方案的缺陷召回率、正常件误报率和准确率。四折三种种子等权平均 |
| 08 | ROC 和 PR 曲线。各曲线合并种子 42 的四折预测。图例分别列 ROC-AUC 和 AP，精确值与混淆矩阵计数见 `figures/figure_values_seed42.csv` |
| 09 | 干净图、噪声、模糊与亮度压力测试。种子 42，Macro-F1 按四折等权平均 |
| 10 | 同一 Mac CPU 的模型前向中位延迟、P95 延迟与参数量 |
| 11 | 局部和全图池化的热图覆盖对照。20 张原图中 13 张可判读，右图为 40%、50%、60% 三个重叠门槛的敏感性比较 |
| 12–14 | 早期诊断，涵盖原实验室照片时间线、旧权重跨来源测试及 Kaggle 训练量试验 |
| 15 | 四个新模型的 Grad-CAM 示意图，来自种子 42 的全图池化加平衡权重方案。每列对应一折，上排为正常图，下排为缺陷图 |

图 11 的可见缺陷范围由 Codex 单一 AI 评审画出近似框。结果表示与近似框的一致程度。三位真人的新版评审结果尚待收集。旧模型人工盲评有独立统计口径。 [定位细节](../README.md#codex-localization-review)

## 重画全部图表

在仓库根目录用现有 Python 环境执行。需要 NumPy、Pandas、Matplotlib 和 scikit-learn，已列于 grouped/requirements.txt。

```sh
python -m grouped.report_figures
```

`evidence/` 中的三份先导数据来自 11 月 26 日的原始切分审计。`camera_headers.json` 记录原作者公开图像的 EXIF 摘要。`external_predictions.csv` 是两个旧模型对 Kaggle 全集的逐图缺陷概率。`mobile_pilot_results.csv` 保存按前缀分组的四折数据量试验。其余图表读取现有 `grouped/results/`。Grad-CAM 示例沿用原有图像与热图，包含 Justin Ruan 的公开数据。 [数据集及授权](https://www.kaggle.com/datasets/justin900429/3d-printer-defected-dataset)
