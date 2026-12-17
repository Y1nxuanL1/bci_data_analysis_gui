# bci_data_analysis_gui

猕猴 512 通道 spike 计数 + CursorTasks 行为 XDF 的单日 / 跨天分析工具（Tk GUI + 命令行）。
最常用的是**一键报告**：选好日期范围，自动生成通道、通讯、解码、行为 BPS / TTT 等全套图表和 Excel。

完整的分析说明、存储与命名规则见 [docs/详细说明.md](docs/详细说明.md)。

## 快速上手

安装 [uv](https://docs.astral.sh/uv/) 后，用以下命令同步 Python 3.11 和锁定依赖。GUI 通过 Python 的 XlsxWriter 导出 Excel，不需要安装 Codex、Node、Microsoft Excel 或单独的解码 SDK。

```powershell
git clone https://github.com/Y1nxuanL1/bci_data_analysis_gui.git
cd bci_data_analysis_gui
uv sync --locked
uv run --locked python app.py
```

**路径只在 `app.py` 顶部的 `PATHS` 里改**，GUI、命令行和测试都读这一处：

| 键 | 默认 | 说明 |
|---|---|---|
| `data_root_candidates` | `D:/AitBCI/data/keaiduo`、`E:/AitBCI/data/keaiduo` | 数据目录，取第一个存在的；新电脑把本机路径加进来并提交 |
| `output_parent` | `None` | 结果目录。`None` 时与数据目录并列：`E:/AitBCI/data/keaiduo` → `E:/AitBCI/data_analysis_gui_output/keaiduo` |
| `channel_layout_dir`、`layout_xlsx` | `<项目目录>/channel_layout/TS3.0_ChannelMap_Final.xlsx` | 电极布局表 |
| `decoder_sdk_repo` | 见 `app.py` 注释 | 仅维护仓库内的 SDK 快照时使用 |

项目的 `channel_layout/` 已包含以下三份参考文件。克隆后只需准备录制数据，可用 `Get-FileHash channel_layout/*` 核对 SHA-256。

| 用途 | 文件 | SHA-256 |
|---|---|---|
| 共用布局 | `TS3.0_ChannelMap_Final.xlsx` | `459e3e845b2b6a7adecb15f3d0783fe7c69a78540d4941ffbece22642516ceec` |
| keaiduo | `20260917_kad_channel_depth_TS-3.0_corrected.csv` | `5fd0b75810680b24883db5f6dcef4911a5d327ee0cd3dc139c07cc672ebbbf11` |
| hanhuo | `20260918_hh_channel_depth_TS-3.0_corrected.csv` | `c00b22e3d0bf02cf0549343f53f916f682464daef9c016ef402e502c429b5093` |

一键报告 06、07 和单独运行 S14（深度 CSV 留空）按 `session.json` 的 `subject_id` 或被试目录名选择深度表。仅 keaiduo 的 Shank 8 以整根电极最小值为零点（加 106850 µm，范围 0–6350 µm），CSV 原文件不变。其他位点直接使用 CSV 深度。未识别的被试使用工作簿轴向距离。请按被试分别生成报告。

数据目录结构：`<数据目录>/<YYYYMMDD>/run-NNN-<CO8|Grid>-<online|offline>-…/`，其下有 `xdf/`、`trials.csv`、`task_config.json` 等。

## 一键报告

### 在 GUI 中

GUI 顶栏可直接选择数据目录、输出目录和布局表。报告优先采用手动选择的布局表。默认表不存在时，还会尝试当前被试数据目录和项目 `.local/` 下的 `channel_layout/TS3.0_ChannelMap_Final.xlsx`。无需复制旧报告、缓存、偏好或采集电脑上的模型文件。

要复现包含单日图和补图的完整导出，请同时勾选「导出单日图」和「导出补充计算图」。主报告的 01 目录默认包含最后一天的设置 PNG 和 CSV，各天设置在 `report/individual_runs/绘图/01_数据及实验范式示意图/`。单日设置的 PNG 或 CSV 缺失或为空时会重新导出。跨电脑重新运行前请关闭正在占用目标 CSV 的程序。

如果只生成了部分报告，GUI 会显示首条失败原因。打开对应的 `report.json`，查看 `failures` 中的阶段、文件和错误，以及 `skipped` 中因记录不足而跳过的内容。

1. 启动后切到顶部的 **跨记录分析 Cross-session**。
2. 二选一：
   - 在 **报告日期（可选）** 填起止日期（`YYYY-MM-DD`），选这个范围内的全部 run；
   - 或留空日期，在记录表里勾选要纳入的记录。
3. 点 **一键报告**，进度在顶部进度条显示，可随时停止；完成后点 **报告文件夹** 打开结果。

默认只纳入 **Trial 数 ≥ 50** 的 run（优先按行为 CSV 计数）；勾选「取消一键报告的 Trial 数筛选」可关闭此阈值。
只有行为 CSV、没有 XDF 的 run 只参加行为统计。`03_BPS_TTT行为分析` 的脑控与摇杆对照默认不含 20261116。
对照默认按 4 种筛选各输出全 run 图和按日聚合图：不筛选、仅 0.01 s dwell、排除辅助脑控（含纯辅助）、两项同时。
勾选「导出补充计算图」后，筛选视图的逐日图、Shank / BGA 映射、每日方向调谐箱线图和任务示意图
放在各目录的 `补充计算图/` 子文件夹。

### 用命令行

```powershell
uv run --locked python -m bci_data_analysis_gui.cli --report 2026-11-30 2026-12-08
# 其他数据目录 / 输出目录：--data D:/AitBCI/data/hanhuo --output <结果目录>
# 同时导出补充计算图：--supplementary
# 同时画单日图（individual_runs/绘图）：--daily-figures
```

### 报告内容

输出在 `<结果目录>/report/<结束日期>_from_<起始日期>_<N>runs_v<版本>/`，同一范围再次生成时版本号递增：

| 文件夹 | 内容 |
|---|---|
| `01_数据及实验范式示意图` | 记录总览；最后一天的试验设置一览 `X00_00_Day_Settings_<日期>.png/.csv` |
| `02_通道稳定性分析` | 通道活跃度、电极图；最后一天首个过 50 trial 且有 XDF 的 run 的 BGA 芯片图 `BGA_<日期>_first_run` 与同一配色的 8 根电极真实位点图 `Shank_<日期>_first_run` |
| `03_BPS_TTT行为分析` | 脑控与摇杆对照：全 run 图、按日聚合图、每日逐 run 图、配置与统计 Excel `behavior_config_stat.xlsx` |
| `04_通讯稳定性分析` | 丢帧、接收间隔 |
| `05_离线解码分析` | 离线 CO8 / Grid 的速度解码与 R² 趋势 |
| `06_方向调谐_S05`、`07_解码权重_S14` | `mean/`、`median/` 下分 `electrode`、`electrode_7shank`、`depth`、`depth_7shank`；每个文件夹第一张是全部 run 的 `00_all_runs_…`，其后是逐日图。统计 CSV 在分类根目录，逐日 CSV 在 `每日数据/` |
| `08_dSNR` | 按 run 排列的总览、按日期的散点与 LOWESS、按方向调谐通道数和有信号通道数的两张散点图，以及全部、离线、脑控三张日均趋势图。每张均有 PNG 和 PDF。勾选「导出单日图」后，`runs/` 保存各记录的留出方向图和 trial 表。 |

当天没有某类数据（例如没有 CO8）时，这一类会跳过并在 `report.json` 的 `skipped` 中注明。
`report.json` 记录入选 / 排除的 run（`run_filter`）、数据来源、布局表和深度表的 SHA-256 及失败项。`spatial_manifest.json` 记录实际应用的深度偏移量（`depth_offsets_um`）。
每个 run 的计算缓存在 `report/individual_runs/计算/<日期>/<run>/`，再次生成报告时直接复用；单 run 分析只计算表格，不导出原 section 的逐 run 图。

### 单日图（`individual_runs/绘图`）

勾选「导出单日图」（命令行 `--daily-figures`）时，报告图之外再按天 / 按 run 画单日图，放在
`<结果目录>/report/individual_runs/绘图/<分类>/`。数据全部来自本次报告已算出的结果，不重新读取 XDF。
文件名以日期开头（`YYYY-MM-DD_`），按 run 的图接着写 run 文件夹名；只有 06 / 07 分 `by_runs/` 与 `by_days/`：

| 分类 | 单日图 |
|---|---|
| `01_数据及实验范式示意图` | `<日期>_Day_Settings.png/.csv`：每天的试验设置一览 |
| `02_通道稳定性分析` | `BGA/<日期>_<run>_BGA_Shank.png`：该 run 的 BGA 芯片图 + 8 根电极位点图；`direction-tune-number/<日期>_<run>_Electrode_Activity_and_Maps.png`：电极活跃度与方向调谐 + physical / default 电极图 |
| `03_BPS_TTT行为分析` | `<日期>_BCI_Joystick_BPS_TTT.png`：与报告中的逐日图相同 |
| `04_通讯稳定性分析` | `<日期>_Transmission_quality.png`：当天各 run 的传输质量 |
| `05_离线解码分析` | `<日期>_Vel_KF_R2.png`：当天各离线 run 的 Vel-KF X / Y R²（同报告，S10 trial 数 > 50） |
| `06_方向调谐_S05` | `by_runs/<日期>_<run>_S05_tuning.png`：8 根电极上的调谐 0 / 1（未测试位点显示为灰色，不计入均值）；`by_days/<日期>_S05_tuning_mean.png`：当天均值 |
| `07_解码权重_S14` | `by_runs/<日期>_<run>_S14_weighting.png`：vx / vy / norm 权重并排；`by_days/<日期>_S14_weighting_mean.png`：当天均值（剔除规则同报告逐日图） |

06 保持单图，07 保持三图并排。每类的按 run 图和按天图使用相同的画布尺寸、坐标轴位置、轴标签和刻度字号，方便同类图横向对比。

`绘图/_meta/index.json` 记录每张图的输入；输入和绘图代码不变的图直接跳过，只补缺失或有变化的图。

### 试验设置一览（按天）

仅在一键报告中，含可爱多（keaiduo）2026-12-08 起在线实验的横轴表格和 Day Settings（PNG、CSV）按本表数据展开辅助信息。辅助模式为关闭、固定、限次或递减。有辅助时显示初始辅助速度和最终辅助速度（px/s），有递减时显示递减间隔和单次递减比例（以初始速度为基准），有限制时显示辅助截止。T 代表 trial（200T 为前 200 个 trial），B 代表 block，R 代表 refit。纯辅助仍标在控制方式中。跨日期混排时，早期 run 只在初始辅助速度行保留原辅助速度信息。

配置取自 run 的 `task_config.json` 中的 `CONTROL.BCI_TARGET_ASSIST_*`。最终速度读取 `bci_target_assist_history.jsonl` 最后一条有效状态，缺失时读取 `bci_target_assist_state.json`。已停用显示 0，缺少状态显示“未记录”。未触发上述条件的表格和单独导出的设置表沿用原格式。

试验设置一览优先读取 `session.json` 的 `decoder.weights_path`。路径缺失、为空或只有空白时，按当前模型从 `task_config.json` 的 `REALTIME_DECODER.ONLINE_UPDATE.INITIAL_WEIGHT_PATHS` 读取。两处都没有路径时，脑控 run 显示“未记录”。路径可以来自采集电脑，无需在分析电脑上存在。

列出某天全部 run（含中断和不足 50 trial 的 run）的配置、成功率、BPS 与初始解码器来源，导出 PNG + CSV，BPS 与一键报告一致：

```powershell
uv run --locked python scripts/export_day_settings.py 20261208            # 可写多个日期
# 默认输出到 <结果目录>/day_settings/；--data / --out 可改
```

## 单项分析

- **单记录分析**：左侧选记录，右侧选分析项（S01–S16：原始数据、通道稳定性、丢包、PCA/UMAP/TDR、ANOVA、解码、在线行为、任务回放等），点「加载 / 计算」。
- **跨记录分析**：勾选多份记录，每个跨天分析（X00–X11）一个标签页。
- 每张图都有「说明」按钮，解释计算方式、结果解读和质量标准。结果先读缓存，参数或代码变化时才重算。

命令行：`uv run --locked python -m bci_data_analysis_gui.cli --list` 列出分析和记录，`--section s01 --match 20261201` 运行单项。

## 测试

```powershell
uv run --locked pytest -q      # 全部合成数据端到端测试，约 9 分钟
```

## dSNR 解码信噪比

GUI 的 S16 单独计算一份记录，X11 比较勾选的记录。一键报告自动生成 `08_dSNR/` 下的七张汇总图，无需开启单日图或补图。直接运行和报告使用同一套 S16 与 S05 参数，无需外部脚本、模型或归档索引。

参考 [Hahn 等（2026）](https://doi.org/10.1038/s41591-026-04530-3) 图 3、补充方法 2.4.1。使用每份 XDF 实际传输的 spike counts，固定反应延迟默认 200 ms，分析其后 300 ms，未进行论文的嵌套延迟搜索。默认至少 50 个有效 trial 和 4 个 block。每个 run 独立拟合，跨天对比时需留意通道集合、任务和辅助比例的变化。

- `dsnr_recordings.csv` 提供各 XDF 的增益、噪声、通道数、参数与未计算原因。`dsnr_runs.csv` 按 run 汇总，同一 run 多份有效记录等权平均。缺少可用 XDF 的行为记录不参与。
- 原图 `02_time_LOWESS` 每点表示一个 run，纵轴为线性 dSNR。黑线对所有有效 run 按自然日期做稳健 LOWESS，平滑比例 0.3，至少覆盖 3 个不同日期。有效日期不足 3 天时只画散点，否则同时输出 `dsnr_lowess.csv`。曲线在无记录日期的值是拟合估计。
- 新增 `05_daily_LOWESS_all`、`06_daily_LOWESS_offline`、`07_daily_LOWESS_BCI`。按[论文图 3d 黑线](https://github.com/nptl-stanford/array-paper/blob/93beb76b4329f0e3d5b3fd5ffba9be1c7cfa2834/array_paper/plotting/decoding_plots.py#L191-L248)的顺序，先分组，再对同一天有效 run 求算术平均，用 statsmodels LOWESS（frac=0.30）拟合日均值。横轴为植入后天数（植入当天为第 0 天），沿用 S16 的 spike counts。植入日期在 config.py 的 IMPLANT_DATES 中维护，憨货（hanhuo）为 2026-09-09，可爱多（keaiduo）为 2026-09-16，平头（pingtou）为 2026-11-13。未配置植入日期时横轴保留记录日期。彩点为 run，空心圆为日均值。每张图配套 CSV 导出日期、植入后天数（days_since_implant）、有效 run 数、日均值和拟合值。少于 3 天时返回原始日均值，缺测日期不插值。
- 脑控组保留辅助脑控，排除配置明确的纯辅助（只纳入全部组）。无配置时按记录的 online 标记分类。更新项目后执行 `uv sync --locked` 安装依赖。
- 方向调谐数沿用 S05 的 BH-FDR 显著通道数，未检验不计为零。有信号数统计整份 XDF 中至少一次 code > 0 的传输通道。

## 多台电脑同步

仓库：https://github.com/Y1nxuanL1/bci_data_analysis_gui ，共享分支 `main`。

```powershell
git switch main
git fetch origin
git merge --ff-only origin/main
uv sync --locked
```

- 小改动在本机攒成一批，说明范围和测试结果，**经用户确认后**才 `git commit` / `git push`；只暂存本次任务的文件。
- 原始数据、结果、缓存和 `.local/`（GUI 偏好）不进 git。
- 只为某次报告、某天数据或一次迁移写的**一次性脚本放 `temp_scripts/`**（已被 git 忽略）；`scripts/` 只放可复用、不写死路径的工具。
- 交接时给出：分支、提交 SHA、需要的外部文件（文件名 + SHA-256）、验证命令。
- 历史：独立前在 bci_tools 中的提交标题以 `[bci_tools]` 开头，`bci_tools_legacy` 分支指向独立前最后一个提交。

更详细的开发、提交流程和发给另一台电脑 Codex 的交接模板见 [docs/详细说明.md](docs/详细说明.md#多台电脑同步)。
