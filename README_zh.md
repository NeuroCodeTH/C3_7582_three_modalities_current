# C3 当前 7582 队列三模态与 mRS 比较

## 远端运行

将 `C3_7582_three_modalities_current.zip` 上传到服务器，解压后使用原来的 `r2sn` 环境。需要 NumPy、pandas、SciPy、statsmodels 和 nibabel。

```bash
conda activate r2sn
unzip -n C3_7582_three_modalities_current.zip
cd C3_7582_three_modalities_current

python -u run_three_modalities_current.py
```

默认结果目录为 `/data02/linzhenzong/GB2/Pan-neuro/C3_CV/results_C3_7582_three_modalities_current/run_时间戳/`。终端会打印实际目录、影像处理进度、随访样本覆盖及模型状态。运行会重新提取全部名册患者的病灶特征，耗时取决于服务器读取 NIfTI 文件的速度。

## 当前入组和输入

| 输入 | 默认位置或定义 |
| --- | --- |
| 临床、CST 与 mRS | `/data02/linzhenzong/GB2/Pan-neuro/C3/C3_clinical_cst_7582_20261213_123250_575247/C3_merged_clinical_lesion_add_CST_clinical_cst_recomputed_7582.csv` |
| FDC 影像及各随访名册 | `/data02/linzhenzong/GB2/Pan-neuro/C3_CV/results_c3_7582/run_20261213_154153/inputs/FDNT_absFDC_FisherZ_4S156_s156_m{3,6,12}.csv` |
| SDC ROI | `/data02/linzhenzong/GB2/Pan-neuro/C3/C3_SDC_NT/4S156/SDC_mean_matrix_4S156.csv` |
| SDC 对应递质矩阵 | `/data02/linzhenzong/GB2/Pan-neuro/C3/C3_SDC_NT/4S156/NT_receptor_matrix_4S156.csv` |
| 病灶掩膜 | `/data02/linzhenzong/c3/C3_aftercheck/LesionMNI1mm/` |
| 补充病灶查找位置 | `/data02/tanghui/C3_lesion_newversion/C3_img_aftercheck/LesionMNI1mm/`（当前目录找不到对应患者时使用） |
| 4S156 分区 | `/data01/home/tanghui/4satlas/tpl-MNI152NLin6Asym/tpl-MNI152NLin6Asym_atlas-4S156Parcels_res-01_dseg.nii.gz` |
| Hansen 递质 ROI 数据 | `/data01/home/tanghui/hansen_receptors/data/PET_parcellated/atlas_4S156/` |

默认对最新人群统计表中的 7,582 名临床患者按 ID 匹配当前正式访视名册，3、6、12 月目标人数为 7,490、7,358、7,128，三次随访去重的影像队列为 7,523 人。临床协变量、最新 CST、H_STROKE 和 mRS 均直接取自新总表。FDC 访视表用于影像特征和原有访视准入（包括历史复发排除规则），不会从历史临床表或 SAS 读取任何建模变量。若研究确实改用新总表全部有效随访结局，可运行 `--visit-policy latest`，它可能改变 6、12 月的人员准入和人数。

SDC 以 156 个 ROI 的负值置零为当前清洗规则，等权均值保留真实零值。SDC–NT 的九项 Fisher Z 也从清洗后的 ROI 重新计算，使用与 lesion–NT 同源的 Hansen ROI 图谱，并检查 SDC 对应递质矩阵及历史 Fisher Z 的一致性。临床模型保留 H_STROKE 等原有分类编码，病灶体积采用 `log1p(lesion_volume_mm3 / 1000)`，CST 从新总表直接读取。

若未发生负值修正的患者，其九项旧 SDC Fisher Z 与重算结果相差超过 `1e-6`，或原有有效值变为缺失，程序会输出 `input_qc/SDC_NT_archived_vs_recomputed.csv` 并提示核对 ROI 编号及 PET 图谱。核实输入确实发生更新后，可加 `--allow-sdc-reference-mismatch` 使用此次统一重算的分数。

## 病灶缺失的处理

旧三模态分析在 7,490 名三月患者中有 576 名 lesion–NT 缺失，而这些患者的 CST 和病灶影像均有记录。旧病灶特征提取以 `>0.5` 为掩膜阈值，近期病灶组比较使用有限非零体素二值化。本次默认对全部 7,523 名影像患者按有限非零体素统一二值化，在 4S156 网格上进行最近邻重采样，计算各区病灶覆盖比例，随后计算九个递质图谱的 Pearson 相关及 Fisher Z。

若病灶在 4S156 脑区没有覆盖或 ROI 负荷向量无变异，相关系数无定义，缺失保留并报告原因。7,490 是三月目标名册人数，LESION 的实际有效人数由重算结果确定。

可指定新的临床表、特征或影像路径，例如 `--clinical-csv /path/new_clinical.csv --lesion-dir /path/current_masks`；`--help` 列出所有选项。若需要和历史 `>0.5` 阈值下的结果作一致性比较，另启一轮并传 `--lesion-threshold 0.5`。

### 中断后续跑

全量病灶重算的过程中会保存 `input_qc/lesion_nt_fisher_z_checkpoint.csv`。如果中断，指定已生成的检查点（且其计算使用相同的病灶掩膜定义和图谱），在新结果目录继续计算。已经完成且九项完整的患者可复用。

```bash
python -u run_three_modalities_current.py \
  --reuse-lesion-z \
  --lesion-fisher-z /path/previous_run/input_qc/lesion_nt_fisher_z_checkpoint.csv
```

使用 `--check-only` 可获取重算后的覆盖核验而暂缓回归，随后也可通过 `--reuse-lesion-z --lesion-fisher-z /path/check_run/input_qc/lesion_nt_fisher_z_current.csv` 复用确认来源的得分。

## 分析与结果

固定九个靶点为 5HT1A、5HT1B、5HT2A、5HT4、5HT6、5HTT、A4B2、GABAA_BZ、mGluR5。分别计算三种模态的标准化 PCA，使用合并三个随访名册并去重后的患者拟合 PC1，按等权正向参考定向。OR 的单位为相应 PCA 队列的 1 个 PC1 标准差。

每个时间点拟合比例优势有序 Logistic 基础模型及加入单一模态 PC1 的扩展模型。共同调整 gender、age、a_nihss、h_mrs、h_stroke、log_volume、d_hypt、d_diab、d_lipid、CST、mean FDC、mean SDC 共12项变量。每套分析的九项 Wald 和九项 LRT 分别使用 Holm 校正。

| 输出 | 内容 |
| --- | --- |
| `sample_counts.csv` | 目标随访人数、有效 mRS、CST 与完整协变量人数，以及每种模态和共同样本的真实回归人数 |
| `input_qc/lesion_nt_rebuild_qc.csv` | 每名患者的病灶掩膜、阈值、ROI 覆盖及相关定义状态 |
| `input_qc/lesion_nt_missing.csv` | 仍缺少九项 lesion Fisher Z 的患者和具体原因 |
| `input_qc/SDC_NT_archived_vs_recomputed.csv` | 修正 SDC 后的 Fisher Z 与历史值核对 |
| `full_available/pc1_mrs_ordinal.csv` | 三种模态分别使用最大可用样本的 OR、95% CI、P、Holm P、ΔAIC |
| `common_sample/pc1_mrs_ordinal.csv` | 各时点同一批患者、同一基础模型的三模态比较 |
| 两个分析目录下的 `pca_summary.csv`、`pca_formula.csv`、`pca_scores.csv` | 样本数、方差解释率、得分公式和患者级 PC1 |
| `run_manifest.json` | 输入、分析设定、实际样本及完成状态 |

两套分析的 PCA 人群可能不同，因此各自解释为该分析人群中每 1 个 pooled PCA SD 的关联。三种模态的直接比较请使用 `common_sample`；`full_available` 显示各模态在当前队列中的最大覆盖结果。若坚持每个模态必须达到目标访视全体样本，可加 `--require-full` 使程序在预检后明确报告未达到的情况。

