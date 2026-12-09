# 脑控与离线摇杆 BPS / TTT 配置对照

**一句话总结：**按 run 并排比较脑控与离线摇杆的 BPS 和成功 trial 到靶时间（TTT），Grid 和 CO8 分开作图，并导出完整配置与统计 Excel。

选择记录的最早至最晚日期，读取这个范围的全部正式编号 run（包含只有 CSV 的日期），排除 20261116。
蓝色圆点为脑控，橙色方点为离线摇杆。按日期、任务、run 对应导出的 Excel；相同配置也完整保留。
Grid 和 CO8 独立绘图。BPS 为 60 秒有效尝试时间窗口、1 秒步长；长 run 从 60 秒开始，只有整 run 不足 60 秒才折算。
TTT 只统计成功 trial，每 trial 一次，包含 dwell；中位数与 IQR。不同 Grid、dwell、辅助、模型设置应分组比较。
未找到独立 CSV 的 run 不复制其他 run 数据。模型字段仅为保存设置，不证明实际更新成功。

## 图 1：Grid BCI vs Joystick BPS and TTT

### 计算公式

**符号**

- W为累计60秒有效尝试时间窗口，T为窗口实际覆盖的有效尝试秒数，C为窗口内完成的正确选择数，N为该run已核实的网格目标数。排除ITI、block休息和反馈等待，保留dwell、失败及超时耗时。

**步骤**

1. 每个run独立读取自己的trials.csv（或该run的XDF），按累计有效时间每1秒更新窗口；长run从第60秒开始，整个run不足60秒时用一次全程窗口。
2. 每个窗口BPS=C×log₂(N)/T；选择结局按完成时刻落在窗口内计数，不跨录制片段或trial编号断档。
3. 每run汇总窗口BPS的median/IQR与peak；TTT取该run成功trial的到靶时间median/IQR，每个trial只计一次。

### 结果解读

- **BPS与TTT**：每个横轴位置是一个run，颜色和形状区分脑控与离线摇杆，#编号对应Excel的图编号；虚线分隔日期。BPS越高、TTT越短表示选择效率越高，星号为该run的窗口峰值。只在网格大小、dwell、辅助设置相同的run之间比较两种控制方式。

### 质量评价标准

- **BPS与TTT**：每个run应有独立的trial数据；缺失的显示n.a.，不能借用其他run。整run不足60秒时只有一个按实际时长折算的窗口，不宜与长run的peak直接比较。滚动窗口相互重叠，IQR描述窗口分布，不是置信区间。

## 图 2：CO8 BCI vs Joystick BPS and TTT

### 计算公式

**符号**

- W为累计60秒有效尝试时间窗口，T为窗口实际覆盖的有效尝试秒数，C为窗口内成功选择数，E为明确错误选择数，8为CO8目标数。排除ITI、block休息和反馈等待，保留dwell、失败及超时耗时。

**步骤**

1. 每个run独立读取自己的trials.csv（或该run的XDF），按累计有效时间每1秒更新窗口；长run从第60秒开始，整个run不足60秒时用一次全程窗口。
2. Neuralink式BPS=(C−E)×log₂(7)/T；Wolpaw按成功率估算每次选择的信息量；Fitts使用窗口内完整成功trial的难度总和/外向运动总时长。
3. 每run汇总各BPS口径的median/IQR与peak；TTT取该run成功trial的到靶时间median/IQR，每个trial只计一次。

### 结果解读

- **BPS与TTT**：每个横轴位置是一个run，颜色和形状区分脑控与离线摇杆；Neuralink、Wolpaw、Fitts三种BPS分行显示，最后一行为TTT。同一口径内比较两种控制方式，不同口径之间的数值不可直接互换。

### 质量评价标准

- **BPS与TTT**：超时计入有效时间，不能删除；每个run应有独立的trial数据，缺失显示n.a.。整run不足60秒时只有一个折算窗口。模型字段只是保存的设置，不证明在线更新确实成功；配置不同的run应分组解读。
