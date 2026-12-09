#!/usr/bin/env python3
"""Synapse P3 预注册终验：18 例全量训练（2 × 2 因子设计）与 12 例官方独立测试集固定第 16 轮单次盲评。"""

import os
os.environ['MPLBACKEND'] = 'Agg'
import matplotlib
matplotlib.use('Agg')

import argparse
from collections import Counter
import hashlib
import io
import json
import math
from pathlib import Path
import random
import re
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
import torch

import run_colab_3fold_cv as cv

SEED = 2026
EPOCHS = 16
ARMS = (
    ('original', 'legacy'),
    ('fusion3', 'legacy'),
    ('original', 'present_div8'),
    ('fusion3', 'present_div8'),
)
ARM_NAMES = tuple('__'.join(arm) for arm in ARMS)
CENTERS_PER_CASE = 32
TRAIN_CASES = (
    'case0005', 'case0006', 'case0007', 'case0009', 'case0010', 'case0021',
    'case0023', 'case0024', 'case0026', 'case0027', 'case0028', 'case0030',
    'case0031', 'case0033', 'case0034', 'case0037', 'case0039', 'case0040',
)
# official/2D/lists/lists_Synapse/test_vol.txt 在权威基准 943ee90 中的精确病例集合与顺序。
TEST_CASES = (
    'case0008', 'case0022', 'case0038', 'case0036', 'case0032', 'case0002',
    'case0029', 'case0003', 'case0001', 'case0004', 'case0025', 'case0035',
)
LIST_DIR = 'official/2D/lists/lists_Synapse'
MANIFEST_NAME = 'p2_bundle_manifest.json'
FINAL_WEIGHTS = 'final_epoch16_model.pth'
FINAL_SEAL = 'final_epoch16_commit.json'
PROTECTED_OUTPUTS = ('p2_3fold_cv_2026', 'p2_3fold_present_dice_2026')

DIAGNOSTICS = (
    'train_loss', 'train_ce_loss', 'train_dice_loss', 'train_legacy_loss',
    'absent_singularity_frac', 'absent_collapsed_frac',
    'grad_norm_mean', 'grad_norm_median', 'grad_norm_p99',
    'max_grad_norm', 'grad_spike_ratio',
)
MACRO_METRICS = ('macro_dice', 'macro_hd95_vox', 'official_macro_dice', 'official_macro_hd95_vox')
ERROR_METRICS = ('slice_absent_fp_rate', 'organ_as_background', 'organ_as_other')
STRICT_DICE_COLUMNS = cv.DICE_COLUMNS
STRICT_HD_COLUMNS = cv.HD_COLUMNS
OFFICIAL_DICE_COLUMNS = tuple(f'official_{name}_dice' for name in cv.ORGANS)
OFFICIAL_HD_COLUMNS = tuple(f'official_{name}_hd95_vox' for name in cv.ORGANS)
CONTRAST_METRICS = (*MACRO_METRICS, *ERROR_METRICS, *STRICT_DICE_COLUMNS, *STRICT_HD_COLUMNS)
TIE_ATOL = 1e-12


def check_case_disjointness(test_cases, groups):
    """严格校验 12 例官方测试集与 18 例训练集零重叠、无重复、无遗漏。"""
    overlap = set(test_cases).intersection(groups)
    if overlap:
        raise ValueError(f'训练集与测试集病人 ID 存在交集：{sorted(overlap)}')
    if len(test_cases) != len(TEST_CASES) or len(set(test_cases)) != len(TEST_CASES) or set(test_cases) != set(TEST_CASES):
        raise ValueError('test_vol.txt 必须恰好包含官方 12 个互不重复的测试病例。')
    if len(groups) != len(TRAIN_CASES) or set(groups) != set(TRAIN_CASES):
        raise ValueError('训练切片分组必须恰好对应官方 18 个训练病例。')


def read_test_cases(code, groups):
    raw_lines = (code / LIST_DIR / 'test_vol.txt').read_text(encoding='utf-8').splitlines()
    test_cases = [line.strip() for line in raw_lines if line.strip()]
    if len(test_cases) != len(raw_lines):
        raise ValueError('test_vol.txt 包含空行。')
    check_case_disjointness(test_cases, groups)
    return test_cases


def verify_training_bundle(data, code):
    """校验训练数据包、代码辅助文件与测试集清单元数据，绝不触碰 test_vol_h5 目录。"""
    names, groups, _ = cv.verify_bundle(data, code)
    manifest = cv.read_json(data / MANIFEST_NAME)
    test_cases = read_test_cases(code, groups)
    if manifest.get('test_h5_files') != len(test_cases):
        raise ValueError(f"p2_bundle_manifest.json 的 test_h5_files 须为 12，实际为 {manifest.get('test_h5_files')!r}。")
    sizes = manifest.get('file_sizes', {})
    hashes = manifest.get('file_sha256', {})
    if sizes.get('shared_init.pth') != cv.INIT_BYTES or hashes.get('shared_init.pth') != cv.INIT_SHA256:
        raise ValueError('清单中的 shared_init.pth 大小或 SHA256 与锁定初始化权重不符。')
    expected_members = {f'test_vol_h5/{case}.npy.h5' for case in test_cases}
    for label, mapping in (('file_sizes', sizes), ('file_sha256', hashes)):
        actual_members = {key for key in mapping if key.startswith('test_vol_h5/')}
        if actual_members != expected_members:
            raise ValueError(f'清单 {label} 中的 test_vol_h5 条目与 test_vol.txt 12 例不一致。')
    for member in sorted(expected_members):
        size, sha = sizes[member], hashes[member]
        if type(size) is not int or size <= 0 or not isinstance(sha, str) or not re.fullmatch(r'[0-9a-f]{64}', sha):
            raise ValueError(f'清单中 {member} 的大小或 SHA256 格式无效。')
    return names, groups, manifest, test_cases


def verify_single_test_h5(data, manifest, case):
    """严格核验单个 test_vol_h5/{case}.npy.h5 的文件大小与 SHA256。"""
    if case not in TEST_CASES:
        raise ValueError(f'未知的官方测试病例：{case!r}')
    member = f'test_vol_h5/{case}.npy.h5'
    path = data / member
    if not path.is_file():
        raise ValueError(f'缺少官方测试体文件：{path}')
    if path.stat().st_size != manifest['file_sizes'][member]:
        raise ValueError(f'测试体文件大小与清单不符：{member}')
    if cv.digest(path) != manifest['file_sha256'][member]:
        raise ValueError(f'测试体文件 SHA256 与清单不符：{member}')
    return path


def verify_test_h5(data, manifest, test_cases):
    """核验 test_vol_h5 目录及全部 12 个官方测试 H5 文件的大小与 SHA256。"""
    test_dir = data / 'test_vol_h5'
    if not test_dir.is_dir():
        raise ValueError(f'未找到官方测试集目录：{test_dir}')
    found = {p.name for p in test_dir.iterdir() if not p.name.startswith('._') and p.name != '.DS_Store'}
    expected = {f'{case}.npy.h5' for case in test_cases}
    if found != expected:
        raise ValueError(f'test_vol_h5 目录必须恰好包含 12 个官方 .npy.h5 文件，实际差异：{sorted(found ^ expected)}')
    for case in test_cases:
        verify_single_test_h5(data, manifest, case)


def verify_bundle(data, code, *, include_test_h5=True):
    """完整数据包核验；训练与冒烟阶段传 include_test_h5=False 以物理隔离 test_vol_h5。"""
    names, groups, manifest, test_cases = verify_training_bundle(data, code)
    if include_test_h5:
        verify_test_h5(data, manifest, test_cases)
    return names, groups, manifest, test_cases


def configure_output(out, data, code):
    if set(PROTECTED_OUTPUTS).intersection(out.parts) or any((out / name).exists() for name in PROTECTED_OUTPUTS):
        raise ValueError(f'--out 与已有 P2 实验目录重合或嵌套：{out}。请使用独立 P3 输出目录。')
    for label, source in (('data', data), ('code', code)):
        if out == source or out in source.parents or source in out.parents:
            raise ValueError(f'--out 不能与 --{label} 目录重合或嵌套：{out}')
    config = {
        'experiment': 'p3_official_test12',
        'seed': SEED,
        'epochs': EPOCHS,
        'arms': list(ARM_NAMES),
        'trainer_sha256': cv.digest(Path(__file__).resolve()),
        'p2_common_sha256': cv.digest(Path(cv.__file__).resolve()),
        'bundle_manifest_sha256': cv.digest(data / MANIFEST_NAME),
    }
    cv.bind_config(out, 'run_config.json', config)
    return config


def make_protocol(data, groups, manifest, test_cases=TEST_CASES):
    """在全量 18 例训练病人上独立执行 P2 select_centers，生成零自由度预注册协议。"""
    check_case_disjointness(test_cases, groups)
    train_absent = cv.absent_organs(data, groups)
    centers = sorted(name for case in TRAIN_CASES for name in cv.select_centers(data, groups[case]))
    steps_per_epoch = len(TRAIN_CASES) * CENTERS_PER_CASE
    if (len(centers) != steps_per_epoch or len(set(centers)) != steps_per_epoch
            or Counter(name.split('_')[0] for name in centers) != dict.fromkeys(TRAIN_CASES, CENTERS_PER_CASE)):
        raise ValueError(f'全量 18 例采样必须产生 {steps_per_epoch} 张互不重复的中心切片（每例 32 张）。')
    return {
        'schema_version': 1,
        'experiment': 'p3_official_test12',
        'source_commit': manifest['source_commit'],
        'bundle_manifest_sha256': cv.digest(data / MANIFEST_NAME),
        'shared_init_sha256': manifest['shared_init_sha256'],
        'seed': SEED,
        'shuffle_seed': SEED,
        'epochs': EPOCHS,
        'arms': list(ARM_NAMES),
        'train_cases': list(TRAIN_CASES),
        'test_cases': list(test_cases),
        'train_missing_organs': train_absent,
        'centers_per_case': CENTERS_PER_CASE,
        'steps_per_epoch': steps_per_epoch,
        'optimizer_steps_per_arm': steps_per_epoch * EPOCHS,
        'centers': centers,
        'sampling': {
            'rule': 'P2 select_centers independently per training case across all 18 training cases',
            'uniform_initial': 16,
            'organ_order': list(cv.ORGAN_ORDER),
            'min_organ_pixels': 100,
            'fill_to': CENTERS_PER_CASE,
        },
        'augmentation': {
            'type': 'iaa.Affine',
            'rotate': [-10, 10],
            'translate_percent': {'x': [-0.04, 0.04], 'y': [-0.04, 0.04]},
            'seed': SEED,
        },
        'dataloader': {
            'batch_size': 1,
            'shuffle': True,
            'generator_seed': SEED,
            'num_workers': 0,
        },
        'batchnorm': 'all _BatchNorm layers locked to eval() throughout training',
        'optimizer': {'name': 'AdamW', 'lr': 3e-4},
        'scheduler': {'name': 'CosineAnnealingLR', 'T_max': EPOCHS, 'eta_min': 1e-5},
        'grad_accum_steps': 1,
        'grad_clip': None,
        'losses': {
            'legacy': '0.4 * CE + 0.6 * (1 - mean(dice[1:9]))',
            'present_div8': '0.4 * CE + 0.6 * (sum((1 - dice[1:9]) * present[1:9]) / 8)',
        },
        'test_evaluation_policy': {
            'smoke_reads_test_vol_h5': False,
            'intermediate_epochs_1_to_16_read_test_vol_h5': False,
            'checkpoint': FINAL_WEIGHTS,
            'checkpoint_epoch': EPOCHS,
            'evaluations_per_case_per_arm': 1,
        },
        'metric_conventions': {
            'strict': (
                'Primary endpoint: average Dice and 3D voxel HD95 over ground-truth present organs (gt_c > 0) only; '
                'if gt_c > 0 and pred_c == 0, HD95 equals the full 3D volume diagonal.'
            ),
            'official': (
                'Upstream official/2D/utils.py calculate_metric_percase over all 8 classes: '
                'pred>0 & gt>0 -> (dc, hd95); pred>0 & gt==0 -> (1.0, 0.0); pred==0 -> (0.0, 0.0); '
                'arithmetic mean across all 8 organs.'
            ),
        },
        'preregistered_contrasts': {
            'primary_arch_present': 'fusion3__present_div8 - original__present_div8',
            'loss_effect_on_fusion3': 'fusion3__present_div8 - fusion3__legacy',
            'loss_effect_on_original': 'original__present_div8 - original__legacy',
            'arch_under_legacy_and_interaction': {
                'architecture_under_legacy': 'fusion3__legacy - original__legacy',
                'interaction': '(fusion3__present_div8 - original__present_div8) - (fusion3__legacy - original__legacy)',
            },
        },
    }


def bind_protocol(out, expected):
    """写入或强制校验 out/p3_protocol.json，防止任何超参数、病例或中心切片被篡改。"""
    path = out / 'p3_protocol.json'
    with cv.runtime_lock(path):
        if path.exists():
            if cv.read_json(path) != expected:
                raise ValueError(f'{path} 与锁定的 P3 预注册协议不一致，拒绝继续运行。')
        else:
            if any((out / name).exists() for name in ARM_NAMES):
                raise ValueError(f'检测到已有训练单元目录但缺少 {path}，拒绝在无协议状态下恢复。')
            cv.write_json(path, expected)
    return cv.digest(path)


def seed_runtime(s, seed):
    s.ia.seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    s.torch.manual_seed(seed)
    if s.torch.cuda.is_available():
        s.torch.cuda.manual_seed_all(seed)


def rng_state(s, shuffle, augmentation):
    algo, keys, position, has_gauss, cached = np.random.get_state()
    imgaug = json.loads(json.dumps({
        'global': s.ia.random.get_global_rng().state,
        'affine': augmentation.random_state.state,
    }, default=lambda value: value.tolist()))
    cuda_state = s.torch.cuda.get_rng_state() if s.torch.cuda.is_available() else None
    return {
        'python': random.getstate(),
        'numpy': (algo, keys.tolist(), position, has_gauss, cached),
        'torch': s.torch.get_rng_state(),
        'cuda': cuda_state,
        'shuffle': shuffle.get_state(),
        'imgaug': imgaug,
    }


def restore_rng(saved, s, shuffle, augmentation):
    random.setstate(saved['python'])
    algo, keys, position, has_gauss, cached = saved['numpy']
    np.random.set_state((algo, np.array(keys, dtype=np.uint32), position, has_gauss, cached))
    s.torch.set_rng_state(saved['torch'])
    if saved.get('cuda') is not None and s.torch.cuda.is_available():
        s.torch.cuda.set_rng_state(saved['cuda'])
    shuffle.set_state(saved['shuffle'])
    s.ia.random.get_global_rng().state = saved['imgaug']['global']
    augmentation.random_state.state = saved['imgaug']['affine']


def training_components(s, f, mode, protocol, index, init=None):
    """构建严格种子对齐的模型、仿射增强、DataLoader、AdamW 与余弦退火调度器。"""
    torch_mod = s.torch
    seed_runtime(s, SEED)
    model = f.load_model(mode)
    if init is not None:
        weights = torch_mod.load(init, map_location='cpu', weights_only=True)
        missing, unexpected = model.load_state_dict(weights, strict=False)
        if unexpected or (bool(missing) != (mode == 'fusion3')) or any(
            not key.startswith('cross_slice_fusion.') for key in missing
        ):
            raise ValueError(f'{mode} 初始化权重不匹配：缺失 {missing}，多出 {unexpected}')
    # 模型构建后再次统一重置 SEED=2026，确保 4 个单元每步的切片洗牌序列与仿射变换完全一致。
    seed_runtime(s, SEED)
    augmentation = s.iaa.Affine(
        rotate=(-10, 10),
        translate_percent={'x': (-0.04, 0.04), 'y': (-0.04, 0.04)},
        seed=SEED,
    )
    dataset = s.train_data(mode, augmentation)
    shuffle = torch_mod.Generator().manual_seed(SEED)
    subset = torch_mod.utils.data.Subset(dataset, [index[name] for name in protocol['centers']])
    loader = torch_mod.utils.data.DataLoader(
        subset, batch_size=1, shuffle=True, generator=shuffle, num_workers=0,
    )
    optimizer = torch_mod.optim.AdamW(model.parameters(), lr=3e-4)
    scheduler = torch_mod.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)
    return model, augmentation, shuffle, loader, optimizer, scheduler


def training_step_config(loss_name):
    return {'loss': loss_name, 'grad_accum_steps': 1, 'grad_clip': None}


def coerce_prediction(pred, expected_shape, case):
    """校验模型 3D 预测形状与类别范围（0..8 整数），统一转为连续 uint8。"""
    pred_arr = np.asarray(pred)
    if pred_arr.shape != expected_shape or pred_arr.dtype.kind not in 'iu':
        raise ValueError(f'{case} 预测结果形状 {pred_arr.shape} 或类型 {pred_arr.dtype} 无效。')
    if pred_arr.min() < 0 or pred_arr.max() > 8:
        raise ValueError(f'{case} 预测类别超出 0..8 范围：[{pred_arr.min()}, {pred_arr.max()}]')
    return np.ascontiguousarray(pred_arr, dtype=np.uint8)


def case_metrics(pred, truth, f):
    """对同一份 3D 预测掩膜与真实标签同时计算 Strict 口径与 Official 兼容口径指标。"""
    from medpy.metric import binary

    if truth.ndim != 3 or truth.size == 0 or pred.shape != truth.shape:
        raise ValueError('预测体与真实标签必须为形状一致的非空三维数组。')
    for label_name, arr in (('truth', truth), ('pred', pred)):
        if arr.dtype.kind not in 'iu' or arr.min() < 0 or arr.max() > 8:
            raise ValueError(f'{label_name} 标签必须是 0..8 的整数数组。')

    # 逐切片构建 9×9 混淆矩阵，同时统计整例混淆与逐切片缺席器官假阳性。
    tables = np.stack([
        np.bincount((9 * gt.astype(np.intp, copy=False) + pr.astype(np.intp, copy=False)).ravel(),
                    minlength=81).reshape(9, 9)
        for gt, pr in zip(truth, pred)
    ])
    table = tables.sum(axis=0)
    gt_counts = table.sum(axis=1)
    pred_counts = table.sum(axis=0)
    foreground = int(gt_counts[1:].sum())
    if foreground == 0:
        raise ValueError('评测体整例无真实前景标签，无法计算 Strict 指标。')

    slice_absent = tables.sum(axis=2)[:, 1:] == 0
    volume_absent = gt_counts[1:] == 0
    row = {
        'absent_organs': '|'.join(organ for organ, missing in zip(cv.ORGANS, volume_absent) if missing),
        'macro_dice': None,
        'macro_hd95_vox': None,
        'official_macro_dice': None,
        'official_macro_hd95_vox': None,
        'right_kidney_recall': float(table[4, 4] / gt_counts[4]) if gt_counts[4] else None,
        'organ_as_background': float(table[1:, 0].sum() / foreground),
        'organ_as_other': float((table[1:, 1:].sum() - np.trace(table[1:, 1:])) / foreground),
        'volume_absent_fp_vox': int(pred_counts[1:][volume_absent].sum()),
        'slice_absent_fp_rate': float(tables.sum(axis=1)[:, 1:][slice_absent].sum() / foreground),
    }

    strict_dices, strict_hds = [], []
    official_dices, official_hds = [], []
    for cls_idx, organ in enumerate(cv.ORGANS, 1):
        gt_c = truth == cls_idx
        pred_c = pred == cls_idx
        gt_has = bool(gt_counts[cls_idx] > 0)
        pred_has = bool(pred_counts[cls_idx] > 0)

        if gt_has:
            s_dice = float((2.0 * table[cls_idx, cls_idx]) / (gt_counts[cls_idx] + pred_counts[cls_idx]))
            s_hd = float(f.hd95(gt_c, pred_c))
            strict_dices.append(s_dice)
            strict_hds.append(s_hd)
        else:
            s_dice = None
            s_hd = None

        # 严格复刻 official/2D/utils.py 的 calculate_metric_percase 分支规则。
        if pred_has and gt_has:
            o_dice = float(binary.dc(pred_c, gt_c))
            o_hd = float(binary.hd95(pred_c, gt_c))
        elif pred_has and not gt_has:
            o_dice, o_hd = 1.0, 0.0
        else:
            o_dice, o_hd = 0.0, 0.0
        official_dices.append(o_dice)
        official_hds.append(o_hd)

        row[f'{organ}_dice'] = s_dice
        row[f'{organ}_hd95_vox'] = s_hd
        row[f'official_{organ}_dice'] = o_dice
        row[f'official_{organ}_hd95_vox'] = o_hd

    row['macro_dice'] = float(np.mean(strict_dices))
    row['macro_hd95_vox'] = float(np.mean(strict_hds))
    row['official_macro_dice'] = float(np.mean(official_dices))
    row['official_macro_hd95_vox'] = float(np.mean(official_hds))
    return row


def check_history(history, expected_epochs):
    if not 1 <= expected_epochs <= EPOCHS or [row['epoch'] for row in history] != list(range(1, expected_epochs + 1)):
        raise ValueError('训练历史记录轮次不连续或超出 1..16 范围。')
    expected_keys = {'epoch', 'lr', 'next_lr', *DIAGNOSTICS}
    for row in history:
        if set(row) != expected_keys or not all(isinstance(row[k], (int, float)) and math.isfinite(row[k]) for k in row):
            raise ValueError('训练历史记录字段与 P3 锁定协议不符或包含非有限值。')


def check_final_commit(directory, unit):
    seal_path = directory / FINAL_SEAL
    weights_path = directory / FINAL_WEIGHTS
    history_path = directory / 'history.json'
    if not (seal_path.is_file() and weights_path.is_file() and history_path.is_file()):
        raise ValueError(f'{directory} 缺少第 16 轮最终权重提交文件。')
    if weights_path.stat().st_size == 0:
        raise ValueError(f'最终权重文件为空：{weights_path}')
    seal = cv.read_json(seal_path)
    history = cv.read_json(history_path)
    check_history(history, EPOCHS)
    expected = {
        'unit': unit,
        'epoch': EPOCHS,
        'weights_sha256': cv.digest(weights_path),
        'history_sha256': cv.digest(history_path),
    }
    if seal != expected:
        raise ValueError(f'{directory} 的最终权重或训练历史与第 16 轮提交印章不一致。')
    return seal, history


def train_to_final(directory, unit, data, protocol, index, s, f):
    """严格训练 1..16 轮，不做任何中途 3D 验证，不接触任何 test_vol_h5 数据。"""
    torch_mod = s.torch
    directory.mkdir(parents=True, exist_ok=True)
    for temp in directory.glob('.*.tmp'):
        temp.unlink(missing_ok=True)

    resume_path = directory / 'resume.pth'
    final_path = directory / FINAL_WEIGHTS
    seal_path = directory / FINAL_SEAL

    if seal_path.is_file():
        check_final_commit(directory, unit)
        cv.log(f"{unit['arm']} 第 16 轮最终权重已落盘校验通过。")
        return

    if any((directory / name).exists() for name in ('predictions', 'test12_evaluation.csv', 'STATUS.txt')):
        raise ValueError(f'{directory} 存在评估产物但缺少第 16 轮提交记录，拒绝继续。')
    if not resume_path.is_file() and (final_path.exists() or (directory / 'history.json').exists()):
        raise ValueError(f'{directory} 存在不完整训练痕迹且缺少 resume.pth，拒绝继续。')

    checkpoint = torch_mod.load(resume_path, map_location='cpu', weights_only=True) if resume_path.is_file() else None
    if checkpoint is not None and checkpoint.get('unit') != unit:
        raise ValueError(f'{resume_path} 的 unit 配置与当前锁定单元不匹配。')

    model, augmentation, shuffle, loader, optimizer, scheduler = training_components(
        s, f, unit['mode'], protocol, index,
        init=None if checkpoint is not None else data / 'shared_init.pth',
    )
    if len(loader) != protocol['steps_per_epoch']:
        raise ValueError(f"DataLoader 长度 {len(loader)} 与锁定步数 {protocol['steps_per_epoch']} 不符。")

    history = []
    if checkpoint is not None:
        last_epoch = checkpoint['epoch']
        history = checkpoint['history']
        check_history(history, last_epoch)
        model.load_state_dict(checkpoint['model'], strict=True)
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        if (scheduler.last_epoch != last_epoch or scheduler.T_max != EPOCHS or scheduler.eta_min != 1e-5
                or not math.isclose(optimizer.param_groups[0]['lr'], history[-1]['next_lr'], rel_tol=1e-12, abs_tol=0.0)
                or not math.isclose(scheduler.get_last_lr()[0], history[-1]['next_lr'], rel_tol=1e-12, abs_tol=0.0)):
            raise ValueError(f'{resume_path} 的优化器与余弦调度器状态不一致。')
        restore_rng(checkpoint['rng'], s, shuffle, augmentation)
        del checkpoint
        cv.write_json(directory / 'history.json', history)
        cv.log(f"{unit['arm']} 从已提交的 epoch {last_epoch}/{EPOCHS} 恢复训练。")

    step_cfg = training_step_config(unit['loss'])
    for epoch in range(len(history) + 1, EPOCHS + 1):
        started = time.monotonic()
        lr = float(optimizer.param_groups[0]['lr'])
        diagnostics = cv.train_epoch(model, optimizer, loader, f"{unit['arm']} epoch {epoch}", step_cfg)
        scheduler.step()
        next_lr = float(scheduler.get_last_lr()[0])
        history.append({'epoch': epoch, 'lr': lr, 'next_lr': next_lr, **diagnostics})
        check_history(history, epoch)
        cv.write_atomic(resume_path, lambda temp: torch_mod.save({
            'unit': unit,
            'epoch': epoch,
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
            'history': history,
            'rng': rng_state(s, shuffle, augmentation),
        }, temp))
        cv.write_json(directory / 'history.json', history)
        cv.log(
            f"{unit['arm']} epoch {epoch}/{EPOCHS} 已提交 | loss={diagnostics['train_loss']:.5f} "
            f"| legacy_shadow={diagnostics['train_legacy_loss']:.5f} "
            f"| singular={100 * diagnostics['absent_singularity_frac']:.2f}% "
            f"| lr={lr:.6g} -> {next_lr:.6g} | {time.monotonic() - started:.1f}s"
        )

    cv.save_weights(final_path, model, torch_mod)
    cv.write_json(seal_path, {
        'unit': unit,
        'epoch': EPOCHS,
        'weights_sha256': cv.digest(final_path),
        'history_sha256': cv.digest(directory / 'history.json'),
    })
    cv.log(f"{unit['arm']} 已完成 16 轮训练并原子保存 {FINAL_WEIGHTS}。")


def read_h5_volume(path):
    """从官方 .npy.h5 读取并严格校验 3D 连续 float32 图像与 0..8 uint8 整数标签。"""
    import h5py

    with h5py.File(path, 'r') as source:
        if not {'image', 'label'} <= set(source.keys()):
            raise ValueError(f'{path} 缺少 image 或 label 数据集。')
        raw_image = source['image'][:]
        raw_label = source['label'][:]
    if (raw_image.ndim != 3 or raw_image.size == 0 or raw_image.shape != raw_label.shape
            or raw_image.dtype.kind not in 'uif' or raw_label.dtype.kind not in 'buif'):
        raise ValueError(f'{path} 的三维形状或数值类型无效。')
    image = np.ascontiguousarray(raw_image, dtype=np.float32)
    if not np.isfinite(image).all() or not np.isfinite(raw_label).all():
        raise ValueError(f'{path} 包含 NaN 或 Inf。')
    if raw_label.min() < 0 or raw_label.max() > 8:
        raise ValueError(f'{path} 标签越界：[{raw_label.min()}, {raw_label.max()}]')
    truth = np.ascontiguousarray(raw_label, dtype=np.uint8)
    if not np.array_equal(raw_label, truth):
        raise ValueError(f'{path} 标签包含非整数值。')
    if not np.any(truth > 0):
        raise ValueError(f'{path} 整例无真实前景标签。')
    return image, truth


def test_volume(data, manifest, case, bundle_sha, f):
    """仅在终权重落盘后调用：校验 H5 SHA256，并在本地 data/test_resized 缓存 224×224 float32 输入体。"""
    h5_path = verify_single_test_h5(data, manifest, case)
    member = f'test_vol_h5/{case}.npy.h5'
    cache = data / 'test_resized'
    cache.mkdir(exist_ok=True)
    images_path = cache / f'{case}_images.npy'
    labels_path = cache / f'{case}_labels.npy'
    meta_path = cache / f'{case}_cache.json'
    expected_meta = {
        'bundle_manifest_sha256': bundle_sha,
        'member': member,
        'h5_size': manifest['file_sizes'][member],
        'h5_sha256': manifest['file_sha256'][member],
    }
    with cv.runtime_lock(meta_path):
        if meta_path.is_file() and images_path.is_file() and labels_path.is_file():
            try:
                meta = cv.read_json(meta_path)
                if {k: meta.get(k) for k in expected_meta} == expected_meta:
                    x = np.load(images_path, mmap_mode='r', allow_pickle=False)
                    y = np.load(labels_path, mmap_mode='r', allow_pickle=False)
                    if (x.ndim == 3 and y.ndim == 3 and len(x) == meta.get('slices') == len(y)
                            and x.shape[1:] == (224, 224) and x.dtype == np.float32
                            and tuple(y.shape) == tuple(meta.get('native_shape', ())) and y.dtype == np.uint8):
                        return x, y
            except (ValueError, EOFError, OSError, TypeError):
                cv.log(f'{case} 本地测试输入缓存校验未通过，重新构建。')
        meta_path.unlink(missing_ok=True)
        volume, truth = read_h5_volume(h5_path)
        resized = np.ascontiguousarray(f.prepared(volume), dtype=np.float32)
        if resized.shape != (len(volume), 224, 224) or not np.isfinite(resized).all():
            raise ValueError(f'{case} 缩放后的测试输入尺寸 {resized.shape} 或数值无效。')
        for target_path, array in ((images_path, resized), (labels_path, truth)):
            def save_npy(temp, arr=array):
                with temp.open('wb') as stream:
                    np.save(stream, arr, allow_pickle=False)
            cv.write_atomic(target_path, save_npy)
        cv.write_json(meta_path, {
            **expected_meta,
            'slices': len(volume),
            'native_shape': list(truth.shape),
        })
    return (
        np.load(images_path, mmap_mode='r', allow_pickle=False),
        np.load(labels_path, mmap_mode='r', allow_pickle=False),
    )


def evaluate_final(directory, unit, data, manifest, test_cases, f):
    """仅在 final_epoch16_model.pth 提交后，对 12 例官方测试集执行唯一一次推理评估并保存 uint8 掩膜。"""
    seal, _ = check_final_commit(directory, unit)
    weights_sha = seal['weights_sha256']
    verify_test_h5(data, manifest, test_cases)

    pred_dir = directory / 'predictions'
    pred_dir.mkdir(exist_ok=True)
    for temp in pred_dir.glob('.*.tmp'):
        temp.unlink(missing_ok=True)

    model = None
    rows = []
    for idx, case in enumerate(test_cases, 1):
        images, truth = test_volume(data, manifest, case, unit['bundle_manifest_sha256'], f)
        pred_path = pred_dir / f'{case}_pred.npz'
        pred = None
        if pred_path.is_file():
            with np.load(pred_path, allow_pickle=False) as saved:
                if {'prediction', 'case', 'weights_sha256'} <= set(saved.files):
                    if str(saved['case']) == case and str(saved['weights_sha256']) == weights_sha:
                        pred = coerce_prediction(saved['prediction'], truth.shape, case)
                    else:
                        raise ValueError(f'{pred_path} 的病例或终权重 SHA256 与当前单元不匹配。')
                else:
                    raise ValueError(f'{pred_path} 缺少元数据字段。')
        if pred is None:
            if model is None:
                model = f.load_model(unit['mode'])
                state = torch.load(directory / FINAL_WEIGHTS, map_location='cpu', weights_only=True)
                model.load_state_dict(state, strict=True)
                model.eval()
            raw_pred = f.predict(model, images, truth.shape[1:], unit['mode'])
            pred = coerce_prediction(raw_pred, truth.shape, case)

            def save_mask(temp, arr=pred, case_id=case):
                with temp.open('wb') as stream:
                    np.savez_compressed(stream, prediction=arr, case=case_id, weights_sha256=weights_sha)

            cv.write_atomic(pred_path, save_mask)

        metrics = case_metrics(pred, np.asarray(truth), f)
        row = {'case': case, 'arm': unit['arm'], 'epoch': EPOCHS, **metrics}
        rows.append(row)
        cv.log(
            f"{unit['arm']} 测试集 [{idx:02d}/{len(test_cases)}] {case} "
            f"| Strict Dice={100 * row['macro_dice']:.2f}% HD95={row['macro_hd95_vox']:.2f} "
            f"| Official Dice={100 * row['official_macro_dice']:.2f}% HD95={row['official_macro_hd95_vox']:.2f}"
        )

    cv.write_csv(directory / 'test12_evaluation.csv', rows)
    read_completed(directory, unit, test_cases)
    cv.write_atomic(directory / 'STATUS.txt', lambda temp: temp.write_text('COMPLETE\n', encoding='utf-8'))
    (directory / 'resume.pth').unlink(missing_ok=True)
    strict_mean = float(np.mean([r['macro_dice'] for r in rows]))
    official_mean = float(np.mean([r['official_macro_dice'] for r in rows]))
    cv.log(
        f"{unit['arm']} COMPLETE | 12 例平均 Strict Dice={100 * strict_mean:.2f}% "
        f"| Official Dice={100 * official_mean:.2f}%"
    )


def _parse_number(value):
    if value is None or value == '':
        return None
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f'指标包含非有限数值：{value!r}')
    return number


def read_completed(directory, unit, test_cases):
    """严格校验已完成单元的配置、终权重印章、16 轮历史、12 个预测掩膜及双口径评估表。"""
    cfg_path = directory / 'UNIT_CONFIG.json'
    if not cfg_path.is_file() or cv.read_json(cfg_path) != unit:
        raise ValueError(f'{cfg_path} 缺失或与当前锁定配置不匹配。')
    seal, history = check_final_commit(directory, unit)
    weights_sha = seal['weights_sha256']

    csv_path = directory / 'test12_evaluation.csv'
    if not csv_path.is_file():
        raise ValueError(f'完成单元缺少 {csv_path}')
    raw_rows = cv.read_csv(csv_path)
    if [r['case'] for r in raw_rows] != list(test_cases):
        raise ValueError(f'{csv_path} 的病例顺序或数量与 test_vol.txt 12 例不符。')

    numeric_cols = (
        *MACRO_METRICS, 'right_kidney_recall', *ERROR_METRICS,
        *STRICT_DICE_COLUMNS, *STRICT_HD_COLUMNS,
        *OFFICIAL_DICE_COLUMNS, *OFFICIAL_HD_COLUMNS,
    )
    parsed_rows = []
    for raw in raw_rows:
        case = raw['case']
        if raw['arm'] != unit['arm'] or int(raw['epoch']) != EPOCHS:
            raise ValueError(f'{csv_path} 中 {case} 的单元名或轮次与锁定协议不符。')
        pred_path = directory / 'predictions' / f'{case}_pred.npz'
        if not pred_path.is_file() or pred_path.stat().st_size == 0:
            raise ValueError(f'完成单元缺少压缩预测掩膜：{pred_path}')
        with np.load(pred_path, allow_pickle=False) as saved:
            if (not {'prediction', 'case', 'weights_sha256'} <= set(saved.files)
                    or str(saved['case']) != case or str(saved['weights_sha256']) != weights_sha
                    or saved['prediction'].dtype != np.uint8 or saved['prediction'].ndim != 3):
                raise ValueError(f'{pred_path} 掩膜内容或终权重签名校验失败。')

        row = {
            'case': case,
            'arm': raw['arm'],
            'epoch': int(raw['epoch']),
            'absent_organs': raw['absent_organs'],
            'volume_absent_fp_vox': int(raw['volume_absent_fp_vox']),
        }
        for col in numeric_cols:
            row[col] = _parse_number(raw[col])
        if any(row[m] is None for m in (*MACRO_METRICS, *ERROR_METRICS, *OFFICIAL_DICE_COLUMNS, *OFFICIAL_HD_COLUMNS)):
            raise ValueError(f'{csv_path} 中 {case} 缺少必填的汇总或官方口径指标。')
        for d_col, h_col in zip(STRICT_DICE_COLUMNS, STRICT_HD_COLUMNS):
            if (row[d_col] is None) != (row[h_col] is None):
                raise ValueError(f'{csv_path} 中 {case} 的 Strict 单器官 Dice/HD95 缺失状态不一致。')
        missing = [organ for organ in cv.ORGANS if row[f'{organ}_dice'] is None]
        if '|'.join(missing) != row['absent_organs']:
            raise ValueError(f'{csv_path} 中 {case} 的 absent_organs 记录与单器官缺失列不一致。')
        parsed_rows.append(row)
    return parsed_rows, history


def smoke_test(data, groups, protocol, index, bundle_sha, s, f):
    """冒烟自检：fusion3__present_div8 跑 4 步校验 BN + 切片最少的一例训练病人跑 3D 双口径与 Agg 绘图。"""
    torch_mod = s.torch
    model, _, _, loader, optimizer, _ = training_components(
        s, f, 'fusion3', protocol, index, init=data / 'shared_init.pth',
    )
    bn_layers = [m for m in model.modules() if isinstance(m, torch_mod.nn.modules.batchnorm._BatchNorm)]
    before = [[buf.detach().clone() for buf in layer.buffers(recurse=False)] for layer in bn_layers]
    diagnostics = cv.train_epoch(
        model, optimizer, loader, '冒烟 fusion3__present_div8',
        training_step_config('present_div8'), steps=4,
    )
    if not bn_layers or any(
        layer.training or any(not torch_mod.equal(prev, curr)
                              for prev, curr in zip(saved_bufs, layer.buffers(recurse=False)))
        for layer, saved_bufs in zip(bn_layers, before)
    ):
        raise RuntimeError('冒烟自检发现 BatchNorm 未锁定 eval() 或运行统计量发生变化。')

    # 严格从 18 例训练集中选切片数最少的一例（并列按病例号字典序），绝不接触 test_vol_h5。
    shortest_case = min(sorted(groups), key=lambda c: len(groups[c]))
    images, truth = cv.validation_volume(data, shortest_case, groups[shortest_case], bundle_sha, s, f)
    raw_pred = f.predict(model.eval(), images, truth.shape[1:], 'fusion3')
    pred = coerce_prediction(raw_pred, truth.shape, shortest_case)
    row = case_metrics(pred, np.asarray(truth), f)

    if matplotlib.get_backend().lower() != 'agg':
        raise RuntimeError('冒烟自检未使用 Agg 绘图后端。')
    fig, ax = plt.subplots()
    try:
        ax.bar(('Strict', 'Official'), (100 * row['macro_dice'], 100 * row['official_macro_dice']))
        buf = io.BytesIO()
        fig.savefig(buf, format='png')
        if buf.getvalue()[:8] != b'\x89PNG\r\n\x1a\n':
            raise RuntimeError('冒烟自检未能生成有效的 PNG 图像。')
    finally:
        plt.close(fig)

    peak_gib = torch_mod.cuda.max_memory_reserved() / 2**30 if torch_mod.cuda.is_available() else 0.0
    cv.log(
        f"冒烟自检通过 | fusion3__present_div8 | 4 步 loss={diagnostics['train_loss']:.5f} "
        f"| 训练病例 {shortest_case} ({len(groups[shortest_case])} 张切片) "
        f"| Strict Dice={100 * row['macro_dice']:.2f}% HD95={row['macro_hd95_vox']:.2f} "
        f"| Official Dice={100 * row['official_macro_dice']:.2f}% HD95={row['official_macro_hd95_vox']:.2f} "
        f"| GPU 峰值 {peak_gib:.2f} GiB"
    )


def describe(values):
    clean = [float(v) for v in values if v is not None and math.isfinite(v)]
    return {
        'n': len(clean),
        'mean': float(np.mean(clean)) if clean else None,
        'sd': float(np.std(clean, ddof=1)) if len(clean) > 1 else None,
        'median': float(np.median(clean)) if clean else None,
    }


def paired_contrast(differences, *, higher_is_better):
    delta = np.asarray(differences, dtype=np.float64)
    delta[np.abs(delta) <= TIE_ATOL] = 0.0
    stat = describe(delta)
    n = len(delta)
    wins = int(np.count_nonzero(delta > 0 if higher_is_better else delta < 0))
    ties = int(np.count_nonzero(delta == 0))
    losses = n - wins - ties
    t_pvalue = None
    if n >= 2 and np.ptp(delta) > 0:
        p = float(stats.ttest_1samp(delta, popmean=0.0, alternative='two-sided').pvalue)
        t_pvalue = p if math.isfinite(p) else None
    wilcoxon_pvalue = None
    if n >= 1:
        if ties == n:
            wilcoxon_pvalue = 1.0
        else:
            p = float(stats.wilcoxon(
                delta, zero_method='wilcox', correction=False, alternative='two-sided', method='auto',
            ).pvalue)
            wilcoxon_pvalue = p if math.isfinite(p) else None
    return {
        **stat,
        'wins': wins,
        'ties': ties,
        'losses': losses,
        'paired_t_pvalue': t_pvalue,
        'wilcoxon_pvalue': wilcoxon_pvalue,
    }


def compute_contrasts(rows_by_arm, test_cases):
    ol, fl, op, fp = ARM_NAMES
    groups = {
        'primary_arch_present': {
            'formula': 'fusion3__present_div8 - original__present_div8',
            'terms': {'difference': ((fp, 1.0), (op, -1.0))},
        },
        'loss_effect_on_fusion3': {
            'formula': 'fusion3__present_div8 - fusion3__legacy',
            'terms': {'difference': ((fp, 1.0), (fl, -1.0))},
        },
        'loss_effect_on_original': {
            'formula': 'original__present_div8 - original__legacy',
            'terms': {'difference': ((op, 1.0), (ol, -1.0))},
        },
        'arch_under_legacy_and_interaction': {
            'formula': (
                'fusion3__legacy - original__legacy; and '
                '(fusion3__present_div8 - original__present_div8) - (fusion3__legacy - original__legacy)'
            ),
            'terms': {
                'architecture_under_legacy': ((fl, 1.0), (ol, -1.0)),
                'interaction': ((fp, 1.0), (op, -1.0), (fl, -1.0), (ol, 1.0)),
            },
        },
    }
    output = {}
    for group_name, spec in groups.items():
        group_result = {'formula': spec['formula']}
        for contrast_name, terms in spec['terms'].items():
            metrics_out = {}
            for metric in CONTRAST_METRICS:
                deltas = []
                for case in test_cases:
                    vals = [_parse_number(rows_by_arm[arm][case][metric]) for arm, _ in terms]
                    if all(v is not None for v in vals):
                        deltas.append(sum(v * coef for v, (_, coef) in zip(vals, terms)))
                metrics_out[metric] = paired_contrast(
                    deltas, higher_is_better=metric.endswith(('_dice', '_recall')),
                )
            group_result[contrast_name] = metrics_out
        output[group_name] = group_result
    return output


def plot_summary(path, rows_by_arm, histories_by_arm, test_cases):
    """生成 P3 四联汇总图（Strict Dice 配对、Strict HD95 配对、16 轮影子损失与奇点曲线、8 器官柱状对比）。"""
    fig, axs = plt.subplots(2, 2, figsize=(13.5, 9.5), layout='constrained')
    colors = ('#a85a15', '#1d628c', '#d89b3c', '#008b74')
    short_labels = [arm.replace('__', '\n') for arm in ARM_NAMES]

    try:
        for ax, metric, scale, ylabel, title in (
            (axs[0, 0], 'macro_dice', 100.0, 'Strict Macro Dice (%)', '1. Test-12 Strict Macro Dice (Paired)'),
            (axs[0, 1], 'macro_hd95_vox', 1.0, 'Strict Macro HD95 (voxels)', '2. Test-12 Strict Macro HD95 (Paired)'),
        ):
            matrix = np.array(
                [[_parse_number(rows_by_arm[arm][case][metric]) for arm in ARM_NAMES] for case in test_cases],
                dtype=np.float64,
            ) * scale
            ax.boxplot(
                matrix, positions=range(len(ARM_NAMES)), widths=0.42, showfliers=False,
                medianprops={'color': '#181818', 'linewidth': 2.0},
            )
            ax.plot(range(len(ARM_NAMES)), matrix.T, color='#6c737a', alpha=0.38, linewidth=0.85)
            for i, color in enumerate(colors):
                ax.scatter(np.full(len(test_cases), i), matrix[:, i], s=22, color=color, alpha=0.88, zorder=3)
            ax.set(xticks=range(len(ARM_NAMES)), xticklabels=short_labels, ylabel=ylabel, title=title)

        ax_loss = axs[1, 0]
        ax_sing = ax_loss.twinx()
        for arm, color in zip(ARM_NAMES, colors):
            hist = histories_by_arm[arm]
            xs = [r['epoch'] for r in hist]
            ax_loss.plot(xs, [r['train_legacy_loss'] for r in hist], color=color, linewidth=1.8, label=arm)
            ax_sing.plot(xs, [100.0 * r['absent_singularity_frac'] for r in hist], color=color, linestyle='--', linewidth=1.5)
        ax_loss.set(
            xlabel='Epoch', ylabel='Shadow Legacy Loss (solid)',
            title='3. 18-Case Training Shadow Loss & Singularity Rate',
            xticks=(1, 4, 8, 12, 16),
        )
        ax_sing.set_ylabel('Absent Singularity Fraction (%, dashed)')
        ax_loss.legend(loc='best', fontsize=8, frameon=False)

        ax_org = axs[1, 1]
        x = np.arange(len(cv.ORGANS))
        organ_labels = []
        for offset, arm, color in zip((-0.19, 0.19), ARM_NAMES[2:], colors[2:]):
            means = []
            for organ in cv.ORGANS:
                vals = [_parse_number(rows_by_arm[arm][c][f'{organ}_dice']) for c in test_cases]
                stat = describe(vals)
                if offset < 0:
                    organ_labels.append(f"{organ.replace('_', ' ')}\n(n={stat['n']})")
                means.append(np.nan if stat['mean'] is None else 100.0 * stat['mean'])
            ax_org.bar(x + offset, means, width=0.36, color=color, label=arm)
        ax_org.set(
            xticks=x, xticklabels=organ_labels,
            ylabel='Mean Strict Dice (%)',
            title='4. Organ-Level Test-12 Dice (present_div8)',
        )
        ax_org.tick_params(axis='x', labelsize=8, labelrotation=20)
        ax_org.legend(loc='best', fontsize=8, frameon=False)

        for ax in axs.ravel():
            ax.grid(axis='y', alpha=0.22)
            ax.set_axisbelow(True)
            ax.spines[['top', 'right']].set_visible(False)
        ax_sing.spines['top'].set_visible(False)

        cv.write_atomic(path, lambda temp: fig.savefig(temp, format='png', dpi=170))
    finally:
        plt.close(fig)


def summarize(out, completed, test_cases=TEST_CASES):
    """当 4/4 个单元全部 COMPLETE 时，生成全部预注册统计表、JSON 检验报告与四联图。"""
    if set(completed) - set(ARM_NAMES):
        raise ValueError(f'存在未注册的训练单元：{sorted(set(completed) - set(ARM_NAMES))}')
    if len(completed) != len(ARM_NAMES):
        cv.log(f'当前已完成 {len(completed)}/{len(ARM_NAMES)} 个单元，待 4/4 全部完成后自动生成总表与统计检验。')
        return False

    rows_by_arm, histories_by_arm = {}, {}
    missing_by_case = {}
    arm_summary_rows, organ_summary_rows = [], []

    for arm in ARM_NAMES:
        case_rows, history = completed[arm]
        if len(case_rows) != len(test_cases) or {r['case'] for r in case_rows} != set(test_cases):
            raise ValueError(f'{arm} 的评估病例集合与官方 12 例不一致。')
        if any(r['arm'] != arm for r in case_rows):
            raise ValueError(f'{arm} 的评估行包含错误单元标识。')
        check_history(history, EPOCHS)
        rows_by_arm[arm] = {r['case']: r for r in case_rows}
        histories_by_arm[arm] = history

        for r in case_rows:
            missing = [o for o in cv.ORGANS if _parse_number(r[f'{o}_dice']) is None]
            if '|'.join(missing) != r['absent_organs']:
                raise ValueError(f"{arm} {r['case']} 的 absent_organs 字段与单器官缺失不一致。")
            recorded = missing_by_case.setdefault(r['case'], missing)
            if recorded != missing:
                raise ValueError(f"{r['case']} 在不同单元间的真值缺失器官记录不一致。")

        ordered_rows = [rows_by_arm[arm][c] for c in test_cases]
        summary_row = {'arm': arm, 'checkpoint_epoch': EPOCHS}
        for metric in (*MACRO_METRICS, *ERROR_METRICS, 'volume_absent_fp_vox', 'right_kidney_recall'):
            vals = [_parse_number(r[metric]) for r in ordered_rows]
            if metric != 'right_kidney_recall' and any(v is None for v in vals):
                raise ValueError(f'{arm} 在必填指标 {metric} 上出现空值。')
            stat = describe(vals)
            for key in ('n', 'mean', 'sd', 'median'):
                summary_row[f'{metric}_{key}'] = stat[key]
        ep16 = history[-1]
        for diag_key in DIAGNOSTICS:
            summary_row[f'ep16_{diag_key}'] = float(ep16[diag_key])
        arm_summary_rows.append(summary_row)

        for organ in cv.ORGANS:
            organ_row = {'organ': organ, 'arm': arm}
            for prefix in ('', 'official_'):
                for metric in ('dice', 'hd95_vox'):
                    vals = [_parse_number(r[f'{prefix}{organ}_{metric}']) for r in ordered_rows]
                    expected_present = [bool(prefix) or organ not in missing_by_case[c] for c in test_cases]
                    if [v is not None for v in vals] != expected_present:
                        raise ValueError(f'{arm} 的 {prefix}{organ}_{metric} 缺失模式不合法。')
                    stat = describe(vals)
                    organ_row[f'{prefix}n'] = stat['n']
                    organ_row[f'{prefix}{metric}_mean'] = stat['mean']
                    organ_row[f'{prefix}{metric}_sd'] = stat['sd']
                    organ_row[f'{prefix}{metric}_median'] = stat['median']
            organ_summary_rows.append(organ_row)

    # 写出 12 例宽表+明细对照：既保留每个病例×单元完整列，又附加同病例跨单元核心对比信息。
    detail_rows = [rows_by_arm[arm][case] for case in test_cases for arm in ARM_NAMES]
    contrasts = compute_contrasts(rows_by_arm, test_cases)
    cases_with_absent = {case: organs for case, organs in missing_by_case.items() if organs}

    tests_payload = {
        'experiment': 'p3_official_test12',
        'checkpoint_selection': f'Fixed final epoch {EPOCHS} ({FINAL_WEIGHTS}); zero intermediate test evaluations.',
        'n_test_cases': len(test_cases),
        'sd_ddof': 1,
        'tie_atol': TIE_ATOL,
        'statistical_methods': 'Two-sided paired t-test and two-sided Wilcoxon signed-rank test across 12 test patients.',
        'metric_conventions': {
            'strict': (
                'Mean over ground-truth present organs (gt_c > 0) per volume. '
                'If gt_c > 0 and pred_c == 0, Dice = 0 and HD95 = 3D volume diagonal (voxels). '
                'Ground-truth absent organs (gt_c == 0) are excluded from macro averages and monitored via volume_absent_fp_vox.'
            ),
            'official': (
                'Exact reproduction of official/2D/utils.py calculate_metric_percase averaged over all 8 classes: '
                'pred_c > 0 & gt_c > 0 -> (medpy dc, medpy hd95); '
                'pred_c > 0 & gt_c == 0 -> (1.0, 0.0); '
                'pred_c == 0 (whether gt_c == 0 or gt_c > 0) -> (0.0, 0.0). '
                'Differences from Strict arise whenever a test volume lacks an organ (e.g. gallbladder) or completely misses a present organ.'
            ),
        },
        'missing_organs_by_case': {case: missing_by_case[case] for case in test_cases},
        'cases_with_missing_organs': cases_with_absent,
        'groups': contrasts,
    }

    cv.write_csv(out / 'p3_12cases_all_arms.csv', detail_rows)
    cv.write_csv(out / 'p3_arm_summary.csv', arm_summary_rows)
    cv.write_csv(out / 'p3_organ_summary.csv', organ_summary_rows)
    cv.write_json(out / 'p3_statistical_tests.json', tests_payload)
    plot_summary(out / 'p3_summary_plots.png', rows_by_arm, histories_by_arm, test_cases)

    cv.log('=== P3 官方 12 例独立测试集（Epoch 16 固定终点）汇总 ===')
    for row in arm_summary_rows:
        cv.log(
            f"{row['arm']:22s} | Strict Dice {100 * row['macro_dice_mean']:.2f} ± {100 * row['macro_dice_sd']:.2f}% "
            f"(Med {100 * row['macro_dice_median']:.2f}%) | Strict HD95 {row['macro_hd95_vox_mean']:.2f} ± {row['macro_hd95_vox_sd']:.2f} "
            f"| Official Dice {100 * row['official_macro_dice_mean']:.2f} ± {100 * row['official_macro_dice_sd']:.2f}% "
            f"| Ep16 singular {100 * row['ep16_absent_singularity_frac']:.2f}%"
        )
    for group_name, subkey in (
        ('primary_arch_present', 'difference'),
        ('loss_effect_on_fusion3', 'difference'),
        ('loss_effect_on_original', 'difference'),
        ('arch_under_legacy_and_interaction', 'architecture_under_legacy'),
        ('arch_under_legacy_and_interaction', 'interaction'),
    ):
        res = contrasts[group_name][subkey]['macro_dice']
        p_t = f"{res['paired_t_pvalue']:.4g}" if res['paired_t_pvalue'] is not None else 'NA'
        p_w = f"{res['wilcoxon_pvalue']:.4g}" if res['wilcoxon_pvalue'] is not None else 'NA'
        cv.log(
            f"{group_name}.{subkey} | Strict Dice delta {100 * res['mean']:+.2f} ± {100 * res['sd']:.2f} pp "
            f"(Med {100 * res['median']:+.2f} pp) | W/T/L={res['wins']}/{res['ties']}/{res['losses']} "
            f"| t p={p_t} | Wilcoxon p={p_w}"
        )
    cv.log(f'P3 五项预注册汇总文件已写入：{out}')
    return True


def load_runtime(data, code):
    os.environ['LKA_COLAB_DATA'] = str(data)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    if str(code) not in sys.path:
        sys.path.insert(0, str(code))
    import run_stage2 as s
    import followup as f

    if (tuple(s.NAMES[1:]) != cv.ORGANS
            or s.LISTS.resolve() != (code / LIST_DIR).resolve()
            or s.NPZ.resolve() != (data / 'train_npz').resolve()):
        raise ValueError('基础 Colab 模块的器官类别或数据路径与锁定协议不一致。')
    if not s.torch.cuda.is_available():
        raise RuntimeError('请在 Colab 选择 GPU 运行时后运行训练或冒烟自检。')
    s.torch.cuda.set_device(0)
    s.torch.backends.cudnn.benchmark = False
    s.torch.backends.cudnn.deterministic = True
    return s, f


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path, help='解压后的本地数据目录')
    parser.add_argument('--code', type=Path, default=Path(__file__).resolve().parent, help='解压后的锁定基础代码目录')
    parser.add_argument('--out', required=True, type=Path, help='Google Drive 独立持久化输出目录')
    parser.add_argument('--arm', choices=('all', *ARM_NAMES), default='all', help='选择单个预注册单元或按顺序运行全部 4 个单元')
    parser.add_argument('--smoke', action='store_true', help='仅运行 4 步训练 BN 自检与最短训练病例 3D 双口径/绘图自检')
    args = parser.parse_args(argv)

    data, code, out = (path.expanduser().resolve() for path in (args.data, args.code, args.out))
    selected = ARM_NAMES if args.arm == 'all' else (args.arm,)

    with cv.runtime_lock(out):
        config = configure_output(out, data, code)
        # 启动、冒烟及训练期仅执行 verify_training_bundle，物理隔离 test_vol_h5！
        names, groups, manifest, test_cases = verify_bundle(data, code, include_test_h5=False)
        protocol = make_protocol(data, groups, manifest, test_cases=test_cases)
        protocol_sha = bind_protocol(out, protocol)

        units = {
            arm_name: {
                'arm': arm_name,
                'mode': mode,
                'loss': loss,
                'epoch': EPOCHS,
                'seed': SEED,
                'protocol_sha256': protocol_sha,
                **config,
            }
            for arm_name, (mode, loss) in zip(ARM_NAMES, ARMS)
        }
        index = {name: i for i, name in enumerate(names)}

        if args.smoke:
            s, f = load_runtime(data, code)
            smoke_test(data, groups, protocol, index, config['bundle_manifest_sha256'], s, f)
            return

        runtime = None
        completed = {}
        for arm_name, unit in units.items():
            unit_dir = out / arm_name
            if cv.is_complete(unit_dir):
                completed[arm_name] = read_completed(unit_dir, unit, test_cases)
                (unit_dir / 'resume.pth').unlink(missing_ok=True)
                cv.log(f'{arm_name} 已完成并校验通过，跳过重跑。')
            elif arm_name in selected:
                cv.bind_config(unit_dir, 'UNIT_CONFIG.json', unit)
                if runtime is None:
                    runtime = load_runtime(data, code)
                s, f = runtime
                train_to_final(unit_dir, unit, data, protocol, index, s, f)
                evaluate_final(unit_dir, unit, data, manifest, test_cases, f)
                completed[arm_name] = read_completed(unit_dir, unit, test_cases)
                if s.torch.cuda.is_available():
                    s.torch.cuda.empty_cache()

        summarize(out, completed, test_cases=test_cases)


if __name__ == '__main__':
    main()
