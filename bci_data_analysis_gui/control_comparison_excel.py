"""Portable X10 and one-click comparison workbook. No desktop runtime required."""
from datetime import date
import json
import re

LABELS = {'plot_id': '图编号',
 'date': '日期',
 'task': '任务',
 'run': 'Run',
 'run_name': '完整 Run 名',
 'nearby_radius': 'Nearby 模式（半径格数）',
 'nearby_probability': 'Nearby 概率',
 'control': '控制方式',
 'status': '数据状态',
 'trials': 'Trial 数',
 'successes': '成功数',
 'success_rate': '成功率',
 'windows': 'BPS 窗口数',
 'bps_median': 'Grid BPS 中位数 (bits/s)',
 'bps_q1': 'Grid BPS Q1',
 'bps_q3': 'Grid BPS Q3',
 'bps_peak': 'Grid BPS 峰值',
 'rt_median_s': 'TTT 中位数 (s)',
 'rt_q1_s': 'TTT Q1 (s)',
 'rt_q3_s': 'TTT Q3 (s)',
 'grid': 'Grid 行×列',
 'dwell_s': 'Dwell (s)',
 'timeout_s': '超时 (s)',
 'preview_next_target': '是否显示 next target',
 'nearby_assist': '邻近目标辅助',
 'joystick_gain': '摇杆位移增益',
 'bci_velocity_scale': '脑控速度倍率',
 'bci_assist_only': '纯辅助（BCI_ASSIST_ONLY）',
 'bci_target_assist_enabled': '目标辅助开启',
 'bci_target_assist_speed': '目标辅助速度 (px/s)',
 'bci_smooth_alpha': '脑控平滑 alpha',
 'bci_cursor_mode': '脑控光标模式',
 'configured_model': '配置模型',
 'online_update': '总在线更新开关',
 'active_model_update': '当前模型更新开关',
 'blocks_per_update': '更新间隔 blocks',
 'min_blocks_for_refit': '最少 refit blocks',
 'blend_alpha': '更新混合 alpha',
 'auto_swap': '自动替换模型',
 'blocks': '计划 block 数',
 'config_source': 'Config 来源',
 'run_folder': 'Run 原始目录',
 'config_key': '配置对应键',
 'excel_row': 'Excel 行号',
 'rt_n': 'TTT 有效成功数'}
PREFERRED = ('plot_id', 'date', 'run_name', 'task', 'run', 'control', 'grid', 'joystick_gain',
 'bci_velocity_scale', 'bci_assist_only', 'dwell_s', 'preview_next_target', 'nearby_assist',
 'nearby_radius', 'bci_target_assist_enabled', 'bci_target_assist_speed', 'nearby_probability',
 'status', 'trials', 'successes', 'success_rate', 'windows', 'bps_median', 'bps_q1', 'bps_q3',
 'bps_peak', 'rt_median_s', 'rt_q1_s', 'rt_q3_s', 'timeout_s', 'bci_smooth_alpha',
 'bci_cursor_mode', 'configured_model', 'online_update', 'active_model_update', 'blocks_per_update',
 'min_blocks_for_refit', 'blend_alpha', 'auto_swap', 'blocks')


def _value(value):
    if value is None:
        return 'n.a.'
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    return value


def export_workbook(payload, path):
    import xlsxwriter

    rows, configs = payload['rows'], payload['full_config']
    options = {'strings_to_formulas': False, 'strings_to_urls': False, 'in_memory': True}
    with xlsxwriter.Workbook(str(path), options) as book:
        header = book.add_format(dict(bold=True, font_color='white', bg_color='#24496B',
                                      text_wrap=True, align='center', valign='vcenter'))
        wrapped = book.add_format(dict(text_wrap=True, valign='vcenter'))

        def table(name, columns, data, widths, *, height=25, wrap=False):
            sheet = book.add_worksheet(name)
            sheet.hide_gridlines(2)
            sheet.freeze_panes(1, min(3, len(columns) - 1))
            sheet.set_row(0, 75 if name == '完整配置对比' else 52)
            for j, width in enumerate(widths):
                sheet.set_column(j, j, width)
            sheet.write_row(0, 0, columns, header)
            for i, row in enumerate(data, 1):
                sheet.set_row(i, height)
                if sheet.write_row(i, 0, [_value(v) for v in row], wrapped if wrap else None):
                    raise ValueError(f'{name} 第 {i + 1} 行超出 Excel 限制')
            if data:
                sheet.add_table(0, 0, len(data), len(columns) - 1, {
                    'columns': [{'header': c, 'header_format': header} for c in columns],
                    'style': 'Table Style Light 9'})
            return sheet

        keys = list(dict.fromkeys([*PREFERRED, *(k for r in rows for k in r)]))
        widths = [55 if k == 'run_name' else 65 if re.search('source|folder|config_key', k)
                  else 20 for k in keys]
        sheet = table('逐run统计', [LABELS.get(k, k) for k in keys],
                      [[r.get(k) for k in keys] for r in rows], widths)
        formats = {'date': 'yyyy-mm-dd', 'run': '000', 'plot_id': '00', 'success_rate': '0.0%'}
        colors = {'BCI': '#0072B2', 'Joystick': '#D55E00'}
        styles = {}
        for i, row in enumerate(rows, 1):
            for j, key in enumerate(keys):
                fmt = formats.get(key, '0.000' if re.search('median|q1|q3|peak|dwell|timeout|gain|alpha|scale', key) else 'General')
                color = colors.get(row.get('control'), '#777777') if j < 6 else None
                if not color and fmt == 'General':
                    continue
                if (fmt, color) not in styles:
                    props = dict(num_format=fmt)
                    if color:
                        props.update(font_color=color, bold=True)
                    styles[fmt, color] = book.add_format(props)
                value = row.get(key)
                if key == 'date' and value:
                    value = date.fromisoformat(value)
                sheet.write(i, j, _value(value), styles[fmt, color])

        change_keys = ('config_key', 'previous', 'field', 'before', 'after', 'kind')
        table('历次配置变化', ['Run 配置对应键', '相对前一个 run', '配置字段', '之前', '当前', '类型'],
              [[r.get(k) for k in change_keys] for r in payload['changes']],
              [34, 34, 68, 34, 34, 34], height=50, wrap=True)
        descriptions = {'GRID_TASK.PREVIEW_NEXT_TARGET': '是否显示下一个目标',
                        'CONTROL.POS_SCALE_FACTOR': '摇杆位移增益', 'CONTROL.BCI_VELOCITY_SCALE': '脑控速度倍率'}
        fields = sorted({k for r in configs for k in r['fields']})
        data = []
        for field in fields:
            scope = {'GRID_TASK': 'Grid', 'CENTER_OUT_TASK': 'CO8'}.get(field.split('.')[0], '共用 / 配置保存值')
            values = [r['fields'].get(field, '未保存字段') for r in configs]
            data.append([field, descriptions.get(field, ''), scope,
                         *('null（保存值）' if v is None else v for v in values)])
        table('完整配置对比', ['配置字段', '中文说明', '适用范围', *(r['config_key'] for r in configs)],
              data, [72, 25, 25] + [32] * len(configs))
        dates = sorted(r['date'] for r in rows)
        notes = [
            ('范围', f'{dates[0]} 至 {dates[-1]}。' + (payload.get('selection_policy') or '正式编号 run，行为 CSV 独立于 XDF 可用性。')),
            ('对应关系', '图编号对应逐 run 统计，配置对应键由日期、任务和 run 组成。'),
            ('颜色', '蓝色代表脑控，橙色代表离线摇杆，灰色代表配置或行为数据缺失。'),
            ('BPS', payload['method']),
            ('TTT', '每个成功 trial 统计一次，包含 dwell。报告中位数、Q1 和 Q3，误差线表示四分位距。'),
            ('CO8', 'Neuralink、Wolpaw 和 Fitts 分开显示，区别于 Grid BPS。'),
            ('缺失值', 'n.a. 表示不可用或不适用。未保存字段表示配置中无此字段，null（保存值）表示原始空值。'),
            ('模型解释', '配置模型和在线更新是保存设置，无法证明外部解码器实际更新成功。'),
            ('命名解释', 'nearby1/2/3 对应 3×3/5×5/7×7。dw001 为 0.01 秒，ass150 为目标辅助速度 150 px/s。'),
            ('速度解释', 'POS_SCALE_FACTOR 为摇杆位移增益，BCI_VELOCITY_SCALE 为脑控速度倍率。纯辅助时速度倍率按 0 计，完整配置保留原值。'),
            *((r['config_key'], r['source']) for r in configs)]
        info = table('方法与来源', ['项目', '说明'], notes, [30, 110], height=48, wrap=True)
        info.set_row(4, 180)
