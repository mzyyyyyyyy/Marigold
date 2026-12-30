# 欧洲制图试点：6 个 tile 训练 teacher + TSD（交接文档）

本文记录 2026-12-30 与用户在本地工作站讨论后定下的方案，交给 LUMI 上的 Claude 接着做。与用户用中文交流。

## 0. 给实现者的说明

- 标为"已定"的内容不要再改；标为"待定"的内容先问用户。
- 精度指标只报 R²、RMSE、MAE（另报偏差 bias）。不报 Pearson r、r² 或回归斜率。
- 用户要求：未经同意不要 commit / push。
- 本地工作站的路径（`/mnt/data/...`）在 LUMI 上不存在。LUMI 上的对应数据要自己找，找不到就问用户。
- 用户会使用一个新的 LUMI 账户。旧项目目录是 `/flash/project_465002934`（见现有 config），新项目目录可能不同，先确认。

## 1. 目标

- **最终目标**：欧洲制图（约 2000 个陆地 1° 格网）。训练区来自 `CHM_all_eur/training_tiles_100.gpkg`，共 100 个 1° tile，`v1_id` 为 "i,j"（与 7,55 等格网编号相同）。
- **本阶段（试点）**：用 6 个 tile 训练 teacher 和 TSD，然后在丹麦测试。
- **本次在 LUMI 上的任务**：先测训练速度和推理速度，为全量（100 个 tile）估算算力。

## 2. 已定的选择

### 2.1 训练 tile（已定）

**20,57、15,59、16,64、8,58、9,57、12,55**

| tile | 大致位置 | 林冠覆盖 | 选它的理由 |
|---|---|---|---|
| 15,59 | 德国东北 / 波兰西北，波罗的海低地 | 21% | 物候与丹麦几乎一致 |
| 16,64 | 瑞典南部 | 63% | 云杉和松树，对应丹麦的针叶人工林 |
| 8,58 | 德国西北低地（埃姆斯兰） | 18% | 沙地人工林，与日德兰相似 |
| 9,57 | 威斯特法伦东部 | 30% | 山毛榉和云杉 |
| 12,55 | 弗兰肯（Steigerwald） | 40% | 高大的山毛榉，补充高冠层样本 |
| 20,57 | 波兰中部低地 | 22% | 低地松林，物候接近丹麦 |

- 排除了 nd2 的 tile（5,52 和 9,53），因为 ub12 见过它们的 train blocks。
- 排除了 10,61（南日德兰），保证丹麦测试是区域外迁移。
- 排除了 14,61：77% 是海，而且紧挨测试区。
- 林冠覆盖来自 `all_grids_1deg_lc.geojson` 的 `DeciduousFTnew` 列。核对过它约等于树冠覆盖率：9,53 标签 >5 m 的比例为 50%，该列为 51.3。

### 2.2 划分（已定）

- **沿用 nd2 的规则**：每个 tile 切成约 11.25 km 的 block（5 m 网格上 2250 px，margin 90）。block 按 60/20/20 分 train/val/test，seed 42。可以参考 `config/ts_chm-7-55.yaml` 第 64–80 行。
- **每个 tile 用独立的随机种子（已实现，未 commit）**：
  - `src/util/spatial_split.py` 的 `assign_blocks` / `build_split` 加了 `per_tile_seed` 参数。
  - `make_dataset_time.py` 和 `make_spatial_split.py` 通过 config 的 `dataset.split_per_tile_seed: true` 开启。
  - 默认值为 False，与旧行为一致；已验证能完全复现已存的 7,55 划分。
  - 开启后，一个 tile 的划分只取决于它自己。已验证：6 个 tile 扩到 100 个 tile 时，0 个 block 改变。
  - 旧行为下会有约一半的 block 改变，每个 tile 约 20 个 train block 变成 val/test。
  - **新建划分时必须设 `split_per_tile_seed: true`。**

### 2.3 teacher（已定：不用 ub12 初始化）

- 用户不想用 ub12（`baseline_chmv2-lumi-nd2-up8-h120-ub12`）做任何初始化。
  - ub12 是在 nd2 的 6 个 tile 上、用 2019 年 Landsat 和旧标签（`CHM_EUR_3m_area_test_ls_v2_LSgrid`）训练的。
  - ub12 只作为对照指标保留。
- 新 teacher 从**原始 CHMv2 预训练权重**开始（`facebook/dinov3-vitl16-chmv2-dpt-head`）。
- 训练方法照搬 ub12，见 `config/baseline_chmv2-lumi-nd2-up8-h120-ub12.yaml`：
  - 冻结 backbone，但解冻最后 12 层；backbone 学习率 ×0.1；
  - 输入放大 8 倍（`input_scale 2`）；huber_delta 120；lr 4e-4。
- 训练数据：这 6 个 tile **train blocks** 上的 2023 年新标签（`ps_2023_<cell>_sharp.tif`，uint16 分米，nodata 65535），配 2023 年的 Landsat。
- teacher 只能用 train blocks。它要给 val/test blocks 生成伪标签，用到 val/test 的标签就会泄漏。
- 做 13 年推理之前，先在 val blocks 上比较新 teacher 和 ub12 在 2023 年的 R²/RMSE/MAE 以及高冠层偏差。新 teacher 明显更差，说明训练没收敛好。

### 2.4 TSD

- 架构见 `config/ts_chm-7-55.yaml` 和 `doc/time_series_chm_design.md`：delta 模式，lidar_weight 1，anchor_year 2023，年份 2013–2025。
- **`model.init_ckpt` 要改成新 teacher，不能是 ub12**（现在第 94 行指向 ub12）。
- 伪标签由新 teacher 对 6 个 tile 逐年整景推理得到（参考 `infer_tiles_timeseries.py --whole_scene`）。

### 2.5 丹麦测试

- 测试格网 13,61 和 13,62（有 ALS）。参考 `script/depth/infer_ts_chm.py` 和现有的 Denmark 评估流程。
- 统计丹麦时用 WorldCover 陆地掩膜：TS 模型在海面上会预测出约 11 m。

## 3. 需要补的代码

- `make_dataset_time.py`、`ts_dataset.py` 和 `train_ts_chm.py` 目前只支持**单个 cell**（`dataset.cell`）。试点需要多个 tile：
  - 可以每个 cell 单独建数据集，训练时拼接；
  - 也可以改成 `cells: [...]`。
  - 先和用户确认做法。
- 新 teacher 是单年模型，可以用两套代码训练：
  - ub12 原来的训练代码（LazyPatchDataset，LS 网格上的目标）；
  - 单年 TS 流程（`config/sy_chm-7-55-newlabel-local.yaml`，SingleYearCHM，`years: [2023]`，`load_pseudo: False`，但现在是从 ub12 初始化的）。
  - 新标签的网格（EPSG:4326，约 3.4 m）和 ub12 原来的目标网格不同。用哪套代码，**待定**，问用户。

## 4. 本次 LUMI 任务：测速度

需要测量并记录：

1. teacher 训练每 step 的耗时（GPU 数、batch、显存），以及一次完整训练的预估耗时。
2. teacher 对一个 tile、一个年份的整景推理耗时。用它推算 6 个 tile × 13 年，以及 100 个 tile × 13 年（1300 个 tile-年）。
3. TSD 训练每 step 的耗时。旧 LUMI 实测（1 GCD，fwd + bwd）见 `config/ts_chm-7-55.yaml` 第 147–152 行附近的注释。
4. TSD 对一个 tile、13 年的推理耗时。用它推算全欧洲约 2000 个格网的制图耗时。

数据准备完成之前，可以先用已有的 7,55 数据测速度，耗时与 tile 内容无关。

## 5. 之后的计划（待定，供参考）

- 全量训练用 100 个 tile。另外按区域和林型分层整块留出约 10 个 tile，作为 tile 级测试，检验对没见过的区域的泛化。
  - tile 内的 block 划分只能衡量见过的区域。
  - 留出名单在试点之前定好，并保证试点的 6 个 tile 不在其中。
- 全量训练要从头重新做：重新划分、重训 teacher、重新生成伪标签，不沿用试点的权重或伪标签。
- 学习曲线：6 → 约 25 → 100 个 tile，都在同一组留出 tile 和丹麦上评估。
- 逐个 tile 检查标签质量（7,55 出过旧标签年份对不上的问题）。
