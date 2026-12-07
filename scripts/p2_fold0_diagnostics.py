"""P2 三折结果展示与 Fold 0 场景判读。Notebook 在 Colab 主内核读取 Drive 结果，不加载模型权重。"""

import csv
import json

import matplotlib.pyplot as plt
import numpy as np


CASES = ('case0005', 'case0006', 'case0007', 'case0010', 'case0021', 'case0033')
MODES = ('original', 'fusion3')
# 旧 Fold 0 末期影子损失累计下降约 0.08–0.12。此值是本实验的操作阈值。
SHADOW_DROP = 0.05
PP_TOL = 1e-9


def read_unit(root, mode, spec=None):
    # 早期发布的 Fold 0 笔记本仍以两个参数调用。
    if spec is None:
        spec = {'fold': 0, 'val_cases': CASES}
    directory = root / f"fold_{spec['fold']}" / mode
    path = directory / 'history.json'
    if not path.is_file():
        return None
    history = json.loads(path.read_text(encoding='utf-8'))
    val = [r for r in history if r['val_dice'] is not None]
    if not val:
        return None
    for record in val:
        validate_cases(record['validation'], mode, record['epoch'], directory, spec)
    best = max(val, key=lambda r: r['val_dice'])
    path = directory / 'best_validation.csv'
    if path.is_file():
        with path.open(newline='', encoding='utf-8') as stream:
            cases = list(csv.DictReader(stream))
        validate_cases(cases, mode, best['epoch'], path, spec)
    else:
        cases = best['validation']
    status = directory / 'STATUS.txt'
    complete = (path.is_file() and status.is_file() and status.read_text().strip() == 'COMPLETE'
                and [r['epoch'] for r in history] == list(range(1, 17))
                and [r['epoch'] for r in val] == list(range(2, 17, 2)))
    return dict(history=history, val=val, best=best, cases=cases, complete=complete,
                best_source=path.name if path.is_file() else 'history.json')


def validate_cases(rows, mode, epoch, path, spec):
    if (sorted(r['case'] for r in rows) != sorted(spec['val_cases']) or any(
        (int(r['fold']), r['mode'], int(r['epoch'])) != (spec['fold'], mode, epoch) for r in rows
    )):
        raise ValueError(f'{path} 的六例病人、折、模型或最佳轮次不匹配。')


def case_mean(rows, column):
    if not rows or any(r.get(column) in (None, '') for r in rows):
        return np.nan
    return float(np.mean([float(r[column]) for r in rows]))


def drops(unit):
    """Ep 4→6 为第一段，始终只比较相邻的验证轮次，单位 pp。"""
    return [(a['epoch'], b['epoch'], 100 * (a['val_dice'] - b['val_dice']))
            for a, b in zip(unit['val'], unit['val'][1:]) if b['epoch'] >= 6]


def tables(units):
    summary, pairs = [], []
    for (run, mode), unit in units.items():
        if unit is None:
            summary.append(dict(run=run, model=mode))
            continue
        best = unit['best']
        end = next((r for r in unit['val'] if r['epoch'] == 16), {})
        ep16 = 100 * end.get('val_dice', np.nan)
        peak = 100 * best['val_dice']
        summary.append(dict(run=run, model=mode, best_epoch=best['epoch'], best_val_dice_pct=peak,
                            ep16_val_dice_pct=ep16, ep16_minus_best_pp=ep16 - peak,
                            best_hd95_vox=case_mean(unit['cases'], 'macro_hd95_vox'),
                            ep16_organ_as_background_pct=100 * case_mean(end.get('validation'), 'organ_as_background'),
                            ep16_slice_absent_fp_rate_pct=100 * case_mean(end.get('validation'), 'slice_absent_fp_rate'),
                            max_drop_from_ep6_pp=max([0.] + [d for _, _, d in drops(unit)]),
                            best_source=unit['best_source']))
        for row in unit['cases']:
            pairs.append(dict(case=row['case'], run=run, model=mode, Dice_pct=100 * float(row['macro_dice']),
                              HD95_vox=float(row['macro_hd95_vox']),
                              organ_as_background_pct=100 * float(row['organ_as_background'])))
    return summary, pairs


def draw_comparison(units, path, fold=0):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), layout='constrained')
    dice, bg, loss, singular = axes.flat
    spike = singular.twinx()
    colors = {'original': '#16628b', 'fusion3': '#a84513'}
    fig.suptitle(f'Fold {fold} | Original and fusion3')
    if fold == 0:
        bg.axhspan(15, 20, alpha=.12, color='gray')
    for (run, mode), unit in units.items():
        if unit is None:
            continue
        h, val = unit['history'], unit['val']
        epochs = [r['epoch'] for r in h]
        x = [r['epoch'] for r in val]
        color = colors[mode]
        style = dict(color=color, linestyle='--' if run == 'old' else '-', label=f'{run} {mode}')
        dice.plot(x, [100 * r['val_dice'] for r in val], marker='o', **style)
        bg.plot(x, [100 * case_mean(r['validation'], 'organ_as_background') for r in val], marker='o', **style)
        if run == 'old':
            loss.plot(epochs, [r['train_loss'] for r in h], color=color, ls='--', label=f'{mode} old loss')
        else:
            for key, ls, name in [('train_legacy_loss', '-', 'shadow'), ('train_ce_loss', ':', 'CE'),
                                  ('train_dice_loss', '-.', 'Dice')]:
                loss.plot(epochs, [r[key] for r in h], color=color, ls=ls, label=f'{mode} {name}')
            singular.plot(epochs, [100 * r['absent_singularity_frac'] for r in h], color=color,
                          label=f'{mode} singular')
            spike.plot(epochs, [r['grad_spike_ratio'] for r in h], color=color, ls='--', label=f'{mode} spike')
    dice.set(title='Validation macro Dice', ylabel='Six-case mean (%)')
    bg.set(title='Organ predicted as background', ylabel='Six-case mean (%)')
    loss.set(title='Training losses', ylabel='Loss')
    singular.set(title='Absent classes and pre-step gradients', ylabel='Absent pairs in singular band (%)')
    spike.set_ylabel('Max / median gradient norm')
    for ax in axes.flat:
        ax.set_xlabel('Epoch')
        ax.set_xticks(range(2, 17, 2))
        ax.grid(axis='y', alpha=.2)
        handles, labels = ax.get_legend_handles_labels()
        if ax is singular:
            h2, l2 = spike.get_legend_handles_labels()
            handles, labels = handles + h2, labels + l2
        if handles:
            ax.legend(handles, labels, fontsize=8, ncol=2)
    try:
        fig.savefig(path, dpi=160)
    finally:
        plt.close(fig)


def drawdown(values):
    values = np.asarray(values)
    return float((np.maximum.accumulate(values) - values).max())


def classify(new, config, *, all_complete=False):
    """返回场景及判据，边界/不充分证据留待复核。"""
    if any(not new[m] or not new[m]['complete'] for m in MODES):
        return '待完成', ['需要新 Fold 0 两个 COMPLETE 单元、16 轮历史和最佳病例 CSV。']
    if (config['loss'], config['grad_accum_steps'], config['grad_clip']) != ('present_div8', 1, None):
        return '复测', ['当前配置用于对照或复测；A/B/C/D 判读适用于首次严格单变量实验。']

    evidence, collapse, late_ok, dives, spikes = [], [], [], [], []
    for mode in MODES:
        unit = new[mode]
        h = {r['epoch']: r for r in unit['history']}
        peak = unit['best']['val_dice']
        end_gap = 100 * (peak - h[16]['val_dice'])
        bg = [100 * case_mean(h[e]['validation'], 'organ_as_background') for e in (12, 14, 16)]
        shadow = drawdown([h[e]['train_legacy_loss'] for e in range(10, 17)])
        late_drop = drawdown([100 * h[e]['val_dice'] for e in (10, 12, 14, 16)])
        late_ok.append(end_gap <= 2 + PP_TOL and min(bg) >= 15 - PP_TOL and max(bg) <= 21 + PP_TOL
                       and shadow < SHADOW_DROP)
        if end_gap > 2 + PP_TOL and (late_drop >= 5 - PP_TOL or shadow >= SHADOW_DROP or max(bg) >= 27):
            collapse.append(mode)
        evidence.append(f'{mode}：Ep16 − 峰值 {-end_gap:+.2f} pp，末三次前景漏为背景 '
                        f'{min(bg):.1f}%–{max(bg):.1f}%，末期影子损失最大回撤 {shadow:.4f}。')
        for a, b, drop in drops(unit):
            if drop < 5 - PP_TOL:
                continue
            dives.append(f'{mode} Ep{a}→{b} 跌 {drop:.2f} pp')
            shadow_step = drawdown([h[e]['train_legacy_loss'] for e in range(a, b + 1)])
            for e in range(a + 1, b + 1):
                if h[e]['grad_spike_ratio'] > 10 and shadow_step < SHADOW_DROP:
                    spikes.append((drop, h[e]['grad_spike_ratio'], mode, e, h[e]['grad_norm_p99']))

    if collapse:
        return 'D', evidence + [f"{', '.join(collapse)} 仍有末期雪崩。奇点奖励不足以解释全部失稳，排查 LR、BN 和异常切片。"]
    if not all(late_ok):
        return '待复核', evidence + ['末期未满足全部稳定标准，亦未达到雪崩组合判据。']
    if spikes:
        _, ratio, mode, epoch, p99 = max(spikes, key=lambda event: event[:2])
        return 'B', evidence + dives + [
            f'{mode} Ep{epoch} 的梯度峰/中位数 {ratio:.1f}，观测 grad_norm_p99={p99}。',
            f'在全新 OUT 设置 GRAD_CLIP = {p99}，保持 GRAD_ACCUM_STEPS = 1。必要时另开目录测试累积 4 步。']
    if dives:
        return '待复核', evidence + dives + ['有中途跳水，但同一验证区间缺少场景 B 所需的联合证据。']

    original, fusion = (new[m] for m in MODES)
    hd = case_mean(fusion['cases'], 'macro_hd95_vox')
    if original['best']['val_dice'] < .70 or not 10 <= fusion['best']['epoch'] <= 16 or not hd < 25:
        return '待复核', evidence + ['稳定性过关；需复核 original 峰值、fusion3 最佳轮次和 HD95 的收敛目标。']
    by_case = [{r['case']: float(r['macro_dice']) for r in unit['cases']} for unit in (original, fusion)]
    delta = [100 * (by_case[1][c] - by_case[0][c]) for c in by_case[0]]
    deficit = np.mean(delta) <= -1.5 + PP_TOL
    behind = sum(d < 0 for d in delta)
    evidence.append(f'六例最佳权重配对，fusion3 − original 平均 {np.mean(delta):+.2f} pp，{behind}/6 例落后。')
    extend = '保持参数和 OUT_SUBDIR，FOLD 依次选 1、2 或直接选 all，复用已完成单元。'
    if all_complete:
        extend = '三折均已完成，可在最后一个单元查看 18 例的总体配对结果。'
    if deficit and behind >= 4:
        return 'C', evidence + [extend, '结合 case0021、case0006 的器官 Dice、HD95 和漏分率复核结构差异。']
    if deficit:
        return '待复核', evidence + ['均值差达到 1.5 pp，但落后病例少于四例。']
    return 'A', evidence + [extend]


def show_folds(out, baseline, folds=(0, 1, 2)):
    """展示指定折的已有输出，病例和顺序来自本次训练协议。"""
    import pandas as pd
    from IPython.display import Image, Markdown, display

    protocol = json.loads((out / 'cv_folds_protocol.json').read_text(encoding='utf-8'))
    specs = {spec['fold']: spec for spec in protocol['folds']}
    columns = pd.MultiIndex.from_product([['Dice_pct', 'HD95_vox', 'organ_as_background_pct'],
                                          ['old', 'new'], MODES])
    for fold in folds:
        spec = specs[fold]
        if len(spec['val_cases']) != 6 or len(set(spec['val_cases'])) != 6:
            raise ValueError(f'Fold {fold} 协议中应有六个不同的验证病例。')
        new = {mode: read_unit(out, mode, spec) for mode in MODES}
        if not any(new.values()):
            print(f'Fold {fold} 暂无新实验验证记录。')
            continue
        units = {('old', mode): read_unit(baseline, mode, spec) for mode in MODES}
        units.update({('new', mode): unit for mode, unit in new.items()})
        summary, pairs = tables(units)
        display(Markdown(f'### Fold {fold} · 新旧实验对比'))
        print('Dice、漏为背景与切片缺席误报率以 % 表示，差值为百分点，HD95 为体素。')
        display(pd.DataFrame(summary).round(3).fillna('—'))
        print('六例配对 · 各模型取各自最佳轮次。')
        paired = pd.DataFrame(pairs).pivot(index='case', columns=['run', 'model'])
        display(paired.reindex(index=spec['val_cases'], columns=columns).round(3).fillna('—'))

        figure = out / f'fold{fold}_diagnostic_comparison.png'
        draw_comparison(units, figure, fold)
        display(Image(filename=str(figure)))
        print('诊断图', figure)
        if fold == 0:
            config = json.loads((out / 'run_config.json').read_text(encoding='utf-8'))
            scenario, reasons = classify(new, config, all_complete=(out / 'cv_statistical_tests.json').is_file())
            print('Fold 0 判读', scenario)
            for reason in reasons:
                print('·', reason)
