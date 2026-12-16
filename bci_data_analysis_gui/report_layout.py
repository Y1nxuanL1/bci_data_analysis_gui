"""Folder layout of one-click reports, shared by every report module without import cycles."""

CATEGORIES = (
    '01_数据及实验范式示意图', '02_通道稳定性分析', '03_BPS_TTT行为分析',
    '04_通讯稳定性分析', '05_离线解码分析',
)
SPATIAL_CATEGORIES = ('06_方向调谐_S05', '07_解码权重_S14')
DSNR_CATEGORY = '08_dSNR'
BEHAVIOR = CATEGORIES[2]
# Optional figures (include_supplementary) go to this subfolder of their category.
SUPPLEMENTARY = '补充计算图'
# 06/07: <category>/<statistic>/<site layout>/; the all-runs figure sorts first.
SPATIAL_STATISTICS = ('mean', 'median')
SPATIAL_LAYOUTS = (  # (folder, depth axis, exclude Shank 1)
    ('electrode', False, False), ('electrode_7shank', False, True),
    ('depth', True, False), ('depth_7shank', True, True),
)
ALL_RUNS_PREFIX = '00_all_runs'
DAILY_DATA = '每日数据'
