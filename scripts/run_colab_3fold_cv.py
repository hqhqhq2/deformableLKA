#!/usr/bin/env python3
"""在 Colab 上运行 Synapse 18 例病人级三折配对分割实验。"""

import os
os.environ['MPLBACKEND'] = 'Agg'
import matplotlib
matplotlib.use('Agg')

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import csv
import fcntl
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import tempfile
import time

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
import torch
import torch.nn.functional as F

SEED = 2026
EPOCHS = 16
FOLDS = (0, 1, 2)
MODES = ('original', 'fusion3')
EVAL_EPOCHS = tuple(range(2, EPOCHS + 1, 2))
HD_EPOCHS = (8, 12, 14, 16)
ORGANS = ('aorta', 'gallbladder', 'left_kidney', 'right_kidney', 'liver',
          'pancreas', 'spleen', 'stomach')
ORGAN_ORDER = (2, 3, 4, 6, 7, 8, 1, 5)
CASE_METRICS = ('macro_dice', 'macro_hd95_vox', 'right_kidney_recall',
                'organ_as_background', 'organ_as_other')
DICE_COLUMNS = tuple(f'{name}_dice' for name in ORGANS)
HD_COLUMNS = tuple(f'{name}_hd95_vox' for name in ORGANS)
METRICS = (*CASE_METRICS, *DICE_COLUMNS, *HD_COLUMNS)
COMMIT = '943ee9048ea297faae7458da2cbed74f59bfc37b'
INIT_SHA256 = 'ba90d56d4d1825c49c3586d4edcc44d05600db8e4a8239bb3b520663398d715c'
INIT_BYTES = 407_102_290
WRAPPERS = ('run_stage2.py', 'followup.py', 'train_colab.py', 'requirements-colab.txt')
LOSSES = ('present_div8', 'present_mean', 'legacy')


def log(message):
    print(time.strftime('%H:%M:%S'), message, flush=True)


def write_atomic(path, writer):
    # 保留上一份完整文件，直到新文件关闭并同步。
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f'.{path.name}.',
                                     suffix='.tmp', delete=False) as stream:
        temp = Path(stream.name)
    try:
        writer(temp)
        with temp.open('rb+') as stream:
            os.fsync(stream.fileno())
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def write_json(path, payload):
    write_atomic(path, lambda temp: temp.write_text(json.dumps(
        payload, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8'))


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_csv(path, rows):
    def save(temp):
        with temp.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    write_atomic(path, save)


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


@contextmanager
def runtime_lock(key):
    # 同一台 Colab 上串行提交同一份协议、缓存或训练单元。
    lock_dir = Path(tempfile.gettempdir()) / 'lka_p2_locks'
    lock_dir.mkdir(exist_ok=True)
    name = hashlib.sha256(str(key).encode()).hexdigest()
    with (lock_dir / name).open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f'当前运行时已在处理 {key}') from error
        yield


def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            sha.update(chunk)
    return sha.hexdigest()


def verify_bundle(data, code):
    manifest_path = data / 'p2_bundle_manifest.json'
    manifest = read_json(manifest_path)
    if (manifest.get('schema_version'), manifest.get('source_commit'),
            manifest.get('training_files'), manifest.get('shared_init_sha256')) != (
            1, COMMIT, 2211, INIT_SHA256):
        raise ValueError('数据包的基准、切片数或初始化权重不符合 P2 协议。')
    for name in WRAPPERS:
        if digest(code / name) != manifest['code_sha256'][name]:
            raise ValueError(f'代码包与数据包清单不匹配：{name}')
    train_list = code / 'official/2D/lists/lists_Synapse/train.txt'
    if digest(train_list) != manifest['train_list_sha256']:
        raise ValueError('train.txt 与数据包清单不匹配。')
    names = train_list.read_text(encoding='utf-8').splitlines()
    if len(names) != 2211 or len(set(names)) != 2211:
        raise ValueError('需要 2,211 个互不重复的训练切片。')
    groups = defaultdict(list)
    for name in names:
        match = re.fullmatch(r'(case\d{4})_slice(\d{3})', name)
        if match is None:
            raise ValueError(f'无效的切片名：{name!r}')
        groups[match[1]].append(name)
        member = f'train_npz/{name}.npz'
        if (data / member).stat().st_size != manifest['file_sizes'][member]:
            raise ValueError(f'切片文件大小与清单不符：{member}')
    if len(groups) != 18 or sorted(groups) != manifest['patients']:
        raise ValueError('病人名单与清单不一致。')
    for case, slices in groups.items():
        slices.sort()
        if len(slices) < 32 or slices != [f'{case}_slice{z:03d}' for z in range(len(slices))]:
            raise ValueError(f'{case} 至少需要 32 张切片，且编号须从 0 连续递增。')
    init = data / 'shared_init.pth'
    if init.stat().st_size != INIT_BYTES or digest(init) != INIT_SHA256:
        raise ValueError('shared_init.pth 未通过大小或 SHA256 校验。')
    return names, dict(groups), digest(manifest_path)


def bind_config(directory, filename, expected):
    """仅认领空目录；首次写入和后续校验均先于训练及断点清理。"""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    if path.exists():
        if read_json(path) != expected:
            raise ValueError(f'{path} 与本次配置不匹配。请恢复原参数和脚本，或选择全新的 --out。')
    elif any(directory.iterdir()):
        raise ValueError(f'{directory} 非空且缺少 {filename}，拒绝复用旧实验。请选择全新的 --out。')
    else:
        write_json(path, expected)


def configure_output(out, config, reference=None):
    if 'p2_3fold_cv_2026' in out.parts or (reference and reference.resolve().parent in (out, *out.parents)):
        raise ValueError(f'--out 指向旧实验目录：{out}。请使用独立的输出目录。')
    with runtime_lock(out):
        bind_config(out, 'run_config.json', config)


def verify_protocol(protocol, reference):
    old = read_json(reference)
    if protocol['missing_organs'] != old.get('missing_organs'):
        raise ValueError(f'协议与 {reference} 的 missing_organs 不一致。')
    if len(old.get('folds', [])) != len(FOLDS):
        raise ValueError(f'参考协议 {reference} 必须包含三折。')
    for spec, previous in zip(protocol['folds'], old['folds']):
        for key in ('fold', 'train_cases', 'val_cases', 'centers', 'shuffle_seed'):
            if spec[key] != previous.get(key):
                raise ValueError(f"Fold {spec['fold']} 的 {key} 与参考协议 {reference} 不一致。")


def load_mask(data, name):
    with np.load(data / 'train_npz' / f'{name}.npz', allow_pickle=False) as source:
        mask = source['label']
    if mask.ndim != 2 or mask.size == 0 or not (0 <= mask.min() <= mask.max() <= 8):
        raise ValueError(f'{name} 的标签尺寸或类别范围无效。')
    integers = mask.astype(np.uint8)
    if not np.array_equal(integers, mask):
        raise ValueError(f'{name} 的标签包含非整数。')
    return integers


def absent_organs(data, groups):
    # 只为分层统计病例级器官是否存在。齐全后立即结束该病例的扫描。
    absent = {}
    for case, names in sorted(groups.items()):
        present = set()
        for name in names:
            present.update(np.flatnonzero(np.bincount(load_mask(data, name).ravel())).tolist())
            if all(k in present for k in range(1, 9)):
                break
        if not present.intersection(range(1, 9)):
            raise ValueError(f'{case} 整例无前景标签。')
        absent[case] = [organ for k, organ in enumerate(ORGANS, 1) if k not in present]
    return absent


def split_cases(groups, absent):
    rare_sets = [{case for case in groups if organ in absent[case]} for organ in ORGANS]
    rare_sets.append({case for case in groups if absent[case]})
    constrained = [cases for cases in rare_sets if len(cases) >= 2]
    rng = random.Random(SEED)
    # 首选原始洗牌。违反分层条件时继续从排序名单做确定性的重新洗牌。
    for _ in range(10_000):
        cases = sorted(groups)
        rng.shuffle(cases)
        folds = [set(cases[6 * fold:6 * (fold + 1)]) for fold in FOLDS]
        if all(not special <= fold for special in constrained for fold in folds):
            return [sorted(fold) for fold in folds]
    raise ValueError('给定病人无法在确定性洗牌中找到满足缺失器官约束的三折划分。')


def uniform(names, n):
    if n == 0:
        return []
    return [names[i] for i in np.linspace(0, len(names) - 1, n, dtype=int)]


def select_centers(data, names):
    # 仅由调用方为当前折传入训练病例，面积统计按病例独立计算。
    areas = {name: np.bincount(load_mask(data, name).ravel(), minlength=9) for name in names}
    picked = set(uniform(names, min(16, len(names))))
    for k in ORGAN_ORDER:
        ranked = sorted((name for name in names if name not in picked and areas[name][k] >= 100),
                        key=lambda name: areas[name][k], reverse=True)
        if ranked:
            picked.add(ranked[0])
        if len(ranked) > 1:
            picked.add(ranked[len(ranked) // 2])
    picked.update(uniform([name for name in names if name not in picked], 32 - len(picked)))
    if len(picked) != 32:
        raise ValueError(f'{names[0]} 所在病例未选出 32 张中心切片。')
    return sorted(picked)


def get_protocol(out, data, groups, identity):
    path = out / 'cv_folds_protocol.json'
    with runtime_lock(path):
        if path.exists():
            protocol = read_json(path)
        else:
            absent = absent_organs(data, groups)
            folds = []
            for fold, val in enumerate(split_cases(groups, absent)):
                train = sorted(groups.keys() - set(val))
                log(f'Fold {fold} | 验证病例 {", ".join(val)} | 扫描 12 例训练病人的中心切片')
                centers = [name for case in train for name in select_centers(data, groups[case])]
                folds.append(dict(fold=fold, train_cases=train, val_cases=val,
                                  centers=centers, shuffle_seed=SEED + fold))
            protocol = dict(schema_version=1, seed=SEED, bundle_manifest_sha256=identity,
                            missing_organs=absent, folds=folds)
            write_json(path, protocol)
    if (protocol.get('schema_version'), protocol.get('seed'),
            protocol.get('bundle_manifest_sha256')) != (1, SEED, identity):
        raise ValueError(f'{path} 与当前数据包或协议不一致。')
    absent = protocol['missing_organs']
    if absent.keys() != groups.keys() or any(
        len(set(values)) != len(values) or not set(values) <= set(ORGANS) for values in absent.values()
    ):
        raise ValueError('协议中的缺失器官记录不合法。')
    folds = protocol['folds']
    if len(folds) != len(FOLDS):
        raise ValueError('协议必须包含三个折。')
    for fold, val in enumerate(split_cases(groups, absent)):
        spec = folds[fold]
        train = sorted(groups.keys() - set(val))
        centers = spec['centers']
        allowed = {name: case for case in train for name in groups[case]}
        if (spec['fold'], spec['val_cases'], spec['train_cases'], spec['shuffle_seed']) != (
            fold, val, train, SEED + fold
        ) or len(centers) != 384 or len(set(centers)) != 384 or any(
            name not in allowed for name in centers
        ) or Counter(allowed[name] for name in centers) != dict.fromkeys(train, 32):
            raise ValueError(f'Fold {fold} 的病人划分或中心切片协议不一致。')
    return protocol


def validation_volume(data, case, names, identity, s, f):
    cache = data / 'val_resized'
    cache.mkdir(exist_ok=True)
    images = cache / f'{case}_images.npy'
    labels = cache / f'{case}_labels.npy'
    ready = cache / f'{case}_cache.json'
    expected = {'bundle_manifest_sha256': identity, 'slices': len(names)}
    with runtime_lock(ready):
        if ready.is_file() and images.is_file() and labels.is_file():
            try:
                if read_json(ready) == expected:
                    x, y = (np.load(path, mmap_mode='r', allow_pickle=False) for path in (images, labels))
                    if x.shape == (len(names), 224, 224) and x.dtype == np.float32 and (
                        y.shape == (len(names), 512, 512) and y.dtype == np.uint8
                    ):
                        return x, y
            except (ValueError, EOFError, OSError):
                log(f'{case} 验证缓存需要重建。')
        ready.unlink(missing_ok=True)
        volume = np.empty((len(names), 512, 512), dtype=np.float32)
        truth = np.empty(volume.shape, dtype=np.uint8)
        for z, name in enumerate(names):
            if name != f'{case}_slice{z:03d}':
                raise ValueError(f'{case} 的切片编号不连续：{name}')
            image, mask = s.load_slice(name)
            if image.shape != volume.shape[1:] or mask.shape != image.shape or not np.isfinite(image).all():
                raise ValueError(f'{name} 的尺寸或图像数值无效。')
            if not (0 <= mask.min() <= mask.max() <= 8) or not np.array_equal(mask, mask.astype(np.uint8)):
                raise ValueError(f'{name} 的标签类别无效。')
            volume[z], truth[z] = image, mask
        resized = f.prepared(volume)
        for path, array in ((images, resized), (labels, truth)):
            def save(temp):
                with temp.open('wb') as stream:
                    np.save(stream, array, allow_pickle=False)
            write_atomic(path, save)
        write_json(ready, expected)
    log(f'{case} 验证缓存已写入，共 {len(names)} 张切片。')
    return tuple(np.load(path, mmap_mode='r', allow_pickle=False) for path in (images, labels))


def mean_sd(values):
    values = [value for value in values if value is not None and np.isfinite(value)]
    return {'n': len(values), 'mean': float(np.mean(values)) if values else None,
            'sd': float(np.std(values, ddof=1)) if len(values) > 1 else None}


def add_hd95(row, truth, prediction, f):
    for k, (dice, hd) in enumerate(zip(DICE_COLUMNS, HD_COLUMNS), 1):
        if row[dice] is not None:
            row[hd] = f.hd95(truth == k, prediction == k)
    row['macro_hd95_vox'] = mean_sd([row[hd] for hd in HD_COLUMNS])['mean']


def evaluate(model, mode, epoch, spec, volumes, s, f, best=-1.0, full_hd=False):
    model.eval()
    rows = []
    # 评估轮次先保留预测，算出整折 Dice 后即可决定是否为新最佳计算 HD95。
    predictions = {}
    for case, (images, truth) in volumes.items():
        pred = f.predict(model, images, truth.shape[1:], mode)
        if pred.shape != truth.shape or pred.max() > 8:
            raise ValueError(f'{case} 推理结果的形状或类别范围有误。')
        # 原有整例混淆矩阵按切片累加，同时复用行、列计数统计缺席器官误报。
        tables = np.stack([s.counts(gt, labels) for gt, labels in zip(truth, pred)])
        table = tables.sum(axis=0)
        slice_absent = tables.sum(axis=2)[:, 1:] == 0
        volume_absent = table.sum(axis=1)[1:] == 0
        foreground = table[1:, :].sum()
        kidney = table[4, :].sum()
        if foreground == 0:
            raise ValueError(f'{case} 验证标签无前景。')
        dice = s.scores(table)
        row = dict(fold=spec['fold'], mode=mode, epoch=epoch, case=case,
                   macro_dice=float(np.nanmean(s.dice(table)[1:])), macro_hd95_vox=None,
                   right_kidney_recall=float(table[4, 4] / kidney) if kidney else None,
                   volume_absent_fp_vox=int(table.sum(axis=0)[1:][volume_absent].sum()),
                   slice_absent_fp_rate=float(tables.sum(axis=1)[:, 1:][slice_absent].sum() / foreground),
                   organ_as_background=float(table[1:, 0].sum() / foreground),
                   organ_as_other=float((table[1:, 1:].sum() - np.trace(table[1:, 1:])) / foreground))
        row.update({f'{name}_dice': dice[name] for name in ORGANS})
        row.update(dict.fromkeys(HD_COLUMNS))
        rows.append(row)
        predictions[case] = pred
        log(f"Fold {spec['fold']} {mode} epoch {epoch} {case} Dice {100 * row['macro_dice']:.2f}%")
    avg = float(np.mean([row['macro_dice'] for row in rows]))
    if full_hd or epoch in HD_EPOCHS or avg > best:
        for row in rows:
            case = row['case']
            add_hd95(row, volumes[case][1], predictions.pop(case), f)
    return avg, rows


def seed_runtime(s, seed):
    # imgaug 首次构建全局生成器时会消耗 NumPy 的随机数，先初始化它。
    s.ia.seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    s.torch.manual_seed(seed)


def rng_state(s, shuffle, augmentation):
    # 将 NumPy 与 imgaug 的数组转换为基础类型，完整快照可用 weights_only 读取。
    algo, keys, position, has_gauss, cached = np.random.get_state()
    imgaug = json.loads(json.dumps({
        'global': s.ia.random.get_global_rng().state,
        'affine': augmentation.random_state.state,
    }, default=lambda value: value.tolist()))
    return {'python': random.getstate(), 'numpy': (algo, keys.tolist(), position, has_gauss, cached),
            'torch': s.torch.get_rng_state(), 'cuda': s.torch.cuda.get_rng_state(),
            'shuffle': shuffle.get_state(), 'imgaug': imgaug}


def restore_rng(saved, s, shuffle, augmentation):
    random.setstate(saved['python'])
    algo, keys, position, has_gauss, cached = saved['numpy']
    np.random.set_state((algo, np.array(keys, dtype=np.uint32), position, has_gauss, cached))
    s.torch.set_rng_state(saved['torch'])
    s.torch.cuda.set_rng_state(saved['cuda'])
    shuffle.set_state(saved['shuffle'])
    s.ia.random.get_global_rng().state = saved['imgaug']['global']
    augmentation.random_state.state = saved['imgaug']['affine']


def training_components(s, f, mode, spec, index, init=None):
    torch = s.torch
    seed_runtime(s, SEED)
    model = f.load_model(mode)
    if init is not None:
        weights = torch.load(init, map_location='cpu', weights_only=True)
        missing, unexpected = model.load_state_dict(weights, strict=False)
        if unexpected or (bool(missing) != (mode == 'fusion3')) or any(
            not key.startswith('cross_slice_fusion.') for key in missing
        ):
            raise ValueError(f'{mode} 初始化权重不匹配。缺失 {missing}，多出 {unexpected}')
    seed = spec['shuffle_seed']
    seed_runtime(s, seed)
    augmentation = s.iaa.Affine(rotate=(-10, 10), translate_percent={'x': (-.04, .04), 'y': (-.04, .04)},
                                seed=seed)
    dataset = s.train_data(mode, augmentation)
    shuffle = torch.Generator().manual_seed(seed)
    subset = torch.utils.data.Subset(dataset, [index[name] for name in spec['centers']])
    loader = torch.utils.data.DataLoader(subset, batch_size=1, shuffle=True, generator=shuffle, num_workers=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-5)
    return model, augmentation, shuffle, loader, optimizer, scheduler


def training_loss(logits, target, mode):
    probs = logits.softmax(1)
    onehot = F.one_hot(target, 9).permute(0, 3, 1, 2).float()
    dims = (0, 2, 3)
    inter = (probs * onehot).sum(dims)
    denom = (probs + onehot).sum(dims)
    dice = ((2 * inter + 1e-5) / (denom + 1e-5))[1:]
    present = onehot.sum(dims)[1:] > 0
    ce = F.cross_entropy(logits, target)
    if mode == 'legacy':
        dice_loss = 1 - dice.mean()
    elif mode in ('present_div8', 'present_mean'):
        divisor = 8 if mode == 'present_div8' else present.sum().clamp_min(1)
        dice_loss = ((1 - dice) * present).sum() / divisor
    else:
        raise ValueError(f'未知损失模式：{mode}')
    total = .4 * ce + .6 * dice_loss
    with torch.no_grad():
        # 对缺席类，denom 就是预测前景的概率和 S_c。
        mass = denom[1:]
        absent = ~present
        diagnostics = torch.stack((
            total, ce, dice_loss, .4 * ce + .6 * (1 - dice.mean()),
            absent.sum(), (absent & (mass >= 1e-6) & (mass <= 1e-4)).sum(),
            (absent & (mass < 1e-6)).sum(),
        ))
    return total, diagnostics


def train_epoch(model, optimizer, loader, prefix, config, steps=None):
    model.train()
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.eval()
    records, norms = [], []
    length = steps or len(loader)
    accum = config['grad_accum_steps']
    clip = config['grad_clip']
    device = next(model.parameters()).device
    for step, batch in enumerate(loader, 1):
        offset = (step - 1) % accum
        if offset == 0:
            optimizer.zero_grad(set_to_none=True)
            window = min(accum, length - step + 1)
        logits = model(batch['image'].float().to(device))
        target = batch['label'][:, 0].long().to(device)
        loss, diagnostics = training_loss(logits, target, config['loss'])
        if not torch.isfinite(loss):
            raise ValueError(f'{prefix} 第 {step} 步出现非有限损失。')
        (loss if window == 1 else loss / window).backward()
        if offset + 1 == window:
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip if clip is not None else float('inf'),
                                                  error_if_nonfinite=True)
            norms.append(norm.detach())
            optimizer.step()
        records.append(diagnostics)
        if step % 128 == 0 or step == length:
            log(f'{prefix} | {step}/{length} 步 | loss={torch.stack(records)[:, 0].mean().item():.5f}')
        if step == steps:
            break
    if len(records) != length:
        raise ValueError(f'{prefix} 的训练步数不符合协议。')
    values = torch.stack(records).cpu().numpy().astype(np.float64)
    metrics = dict(zip(('train_loss', 'train_ce_loss', 'train_dice_loss', 'train_legacy_loss'),
                       map(float, values[:, :4].mean(axis=0))))
    n_absent, singular, collapsed = values[:, 4:].sum(axis=0)
    norms = torch.stack(norms).cpu().numpy().astype(np.float64)
    median, p99 = np.percentile(norms, [50, 99])
    metrics.update(absent_singularity_frac=float(singular / max(n_absent, 1)),
                   absent_collapsed_frac=float(collapsed / max(n_absent, 1)),
                   grad_norm_mean=float(norms.mean()), grad_norm_median=float(median),
                   grad_norm_p99=float(p99), max_grad_norm=float(norms.max()),
                   grad_spike_ratio=float(norms.max() / max(median, 1e-12)))
    return metrics


def save_weights(path, model, torch):
    write_atomic(path, lambda temp: torch.save(model.state_dict(), temp))


def evaluation_path(directory, epoch):
    return directory / f'epoch_{epoch:02d}_validation.csv'


def publish_best(directory, best_epoch):
    # 断点提交后才替换公开最佳权重。中断后可从同一 epoch 的候选文件补做提交。
    if best_epoch:
        candidate = directory / f'.best_epoch_{best_epoch:02d}.pth'
        best = directory / 'best_model.pth'
        if candidate.exists():
            candidate.replace(best)
        if not best.is_file() or best.stat().st_size == 0:
            raise ValueError(f'断点缺少 epoch {best_epoch} 的最佳权重：{directory}')


def publish_history(directory, history, best_epoch, replay=False):
    for record in (history if replay else history[-1:]):
        if record['validation']:
            write_csv(evaluation_path(directory, record['epoch']), record['validation'])
    if best_epoch and (replay or history[-1]['epoch'] == best_epoch):
        write_csv(directory / 'best_validation.csv', history[best_epoch - 1]['validation'])
    write_json(directory / 'history.json', history)


def is_complete(directory):
    path = directory / 'STATUS.txt'
    return path.is_file() and path.read_text(encoding='utf-8').strip() == 'COMPLETE'


def check_history(history, epoch, spec, mode):
    if not 1 <= epoch <= EPOCHS or [row['epoch'] for row in history] != list(range(1, epoch + 1)):
        raise ValueError('断点或历史记录的 epoch 不连续。')
    for record in history:
        rows = record['validation']
        if record['epoch'] in EVAL_EPOCHS:
            if ([row['case'] for row in rows] != spec['val_cases'] or any(
                (row['fold'], row['mode'], row['epoch']) != (spec['fold'], mode, record['epoch']) for row in rows
            ) or not np.isfinite(record['val_dice'])):
                raise ValueError('历史记录与当前验证病例或轮次不匹配。')
        elif rows or record['val_dice'] is not None:
            raise ValueError('历史记录出现未安排的评估轮次。')


def unit_config(spec, mode, protocol_sha, config):
    return dict(fold=spec['fold'], mode=mode, protocol_sha256=protocol_sha, **config)


def train_unit(directory, data, groups, spec, mode, index, identity, protocol_sha, config, s, f):
    torch = s.torch
    directory.mkdir(parents=True, exist_ok=True)
    resume = directory / 'resume.pth'
    unit = f"Fold {spec['fold']} {mode}"
    with runtime_lock(directory):
        expected = unit_config(spec, mode, protocol_sha, config)
        bind_config(directory, 'UNIT_CONFIG.json', expected)
        # 强制断连可能留下无法在 finally 中清理的临时文件。
        for path in directory.glob('.*.tmp'):
            path.unlink()
        if is_complete(directory):
            read_completed(directory, spec, mode, expected)
            resume.unlink(missing_ok=True)
            log(f'{unit} 已完成，载入已保存结果。')
            return
        checkpoint = torch.load(resume, map_location='cpu', weights_only=True) if resume.is_file() else None
        if checkpoint is not None and checkpoint.get('unit') != expected:
            raise ValueError(f'{resume} 的 unit 与 UNIT_CONFIG 或病例协议不匹配。')
        volumes = {case: validation_volume(data, case, groups[case], identity, s, f)
                   for case in spec['val_cases']}
        model, augmentation, shuffle, loader, optimizer, scheduler = training_components(
            s, f, mode, spec, index, init=None if checkpoint is not None else data / 'shared_init.pth')
        last, best_epoch, best_dice, history = 0, 0, -1.0, []
        if checkpoint is not None:
            last = checkpoint['epoch']
            best_epoch, best_dice, history = checkpoint['best_epoch'], checkpoint['best_dice'], checkpoint['history']
            check_history(history, last, spec, mode)
            evaluated = [(row['val_dice'], -row['epoch']) for row in history if row['validation']]
            if (best_dice, -best_epoch) != max(evaluated, default=(-1.0, 0)):
                raise ValueError(f'{resume} 的最佳权重记录不符合验证历史。')
            model.load_state_dict(checkpoint['model'], strict=True)
            optimizer.load_state_dict(checkpoint['optimizer'])
            scheduler.load_state_dict(checkpoint['scheduler'])
            if scheduler.last_epoch != last or optimizer.param_groups[0]['lr'] != scheduler.get_last_lr()[0]:
                raise ValueError(f'{resume} 的优化器与余弦调度器状态不一致。')
            restore_rng(checkpoint['rng'], s, shuffle, augmentation)
            del checkpoint
            publish_best(directory, best_epoch)
            publish_history(directory, history, best_epoch, replay=True)
            log(f'{unit} 从已提交的 epoch {last} 恢复 AdamW、余弦调度器和随机状态。')
        for path in directory.glob('.best_epoch_*.pth'):
            path.unlink()

        for epoch in range(last + 1, EPOCHS + 1):
            started = time.monotonic()
            lr = optimizer.param_groups[0]['lr']
            metrics = train_epoch(model, optimizer, loader, f'{unit} epoch {epoch}', config)
            scheduler.step()
            val_dice, rows = None, []
            if epoch in EVAL_EPOCHS:
                val_dice, rows = evaluate(model, mode, epoch, spec, volumes, s, f, best=best_dice)
                if val_dice > best_dice:
                    best_epoch, best_dice = epoch, val_dice
                    save_weights(directory / f'.best_epoch_{epoch:02d}.pth', model, torch)
            history.append(dict(epoch=epoch, **metrics, lr=lr,
                                next_lr=scheduler.get_last_lr()[0], val_dice=val_dice, validation=rows))
            write_atomic(resume, lambda temp: torch.save({
                'unit': expected, 'epoch': epoch, 'model': model.state_dict(),
                'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
                'best_dice': best_dice, 'best_epoch': best_epoch, 'history': history,
                'rng': rng_state(s, shuffle, augmentation),
            }, temp))
            publish_best(directory, best_epoch)
            publish_history(directory, history, best_epoch)
            validation = f' | 验证 Dice={100 * val_dice:.2f}%' if val_dice is not None else ''
            log(f'{unit} epoch {epoch} 已提交 | lr={lr:.6g} → {scheduler.get_last_lr()[0]:.6g}'
                f'{validation} | {time.monotonic() - started:.1f} 秒')

        save_weights(directory / 'last_epoch16_model.pth', model, torch)
        del optimizer, scheduler
        model.load_state_dict(torch.load(directory / 'best_model.pth', map_location='cpu', weights_only=True), strict=True)
        _, rows = evaluate(model, mode, best_epoch, spec, volumes, s, f, full_hd=True)
        write_csv(directory / 'best_validation.csv', rows)
        read_completed(directory, spec, mode, expected)
        write_atomic(directory / 'STATUS.txt', lambda temp: temp.write_text('COMPLETE\n', encoding='utf-8'))
        resume.unlink(missing_ok=True)
        log(f'{unit} 完成。最佳 epoch {best_epoch} | Dice={100 * best_dice:.2f}%')


def read_completed(directory, spec, mode, expected):
    path = directory / 'UNIT_CONFIG.json'
    if not path.is_file() or read_json(path) != expected:
        raise ValueError(f'{path} 缺失或与本次配置不匹配，拒绝复用完成单元。')
    for name in ('best_model.pth', 'last_epoch16_model.pth'):
        if (directory / name).stat().st_size == 0:
            raise ValueError(f'完成单元的权重文件为空：{directory / name}')
    history = read_json(directory / 'history.json')
    check_history(history, EPOCHS, spec, mode)
    best = max((row for row in history if row['validation']), key=lambda row: row['val_dice'])
    rows = read_csv(directory / 'best_validation.csv')
    if [row['case'] for row in rows] != spec['val_cases']:
        raise ValueError(f'完成单元的病例与协议不符：{directory}')
    cases = {}
    for row in rows:
        if (int(row['fold']), row['mode'], int(row['epoch'])) != (spec['fold'], mode, best['epoch']):
            raise ValueError(f'完成单元的最佳评估与训练历史不符：{directory}')
        values = {key: float(row[key]) if row[key] else None for key in METRICS}
        if (values['macro_dice'] is None or values['macro_hd95_vox'] is None or any(
            (values[dice] is None) != (values[hd] is None) for dice, hd in zip(DICE_COLUMNS, HD_COLUMNS)
        ) or any(value is not None and not np.isfinite(value) for value in values.values())):
            raise ValueError(f'完成单元缺少完整、有限的最佳病例评估：{directory} {row["case"]}')
        cases[row['case']] = values
    return cases, best['epoch'], {row['epoch']: row['val_dice'] for row in history if row['validation']}


def smoke_test(data, groups, spec, mode, index, identity, config, s, f):
    case = min(spec['val_cases'], key=lambda name: len(groups[name]))
    volumes = {case: validation_volume(data, case, groups[case], identity, s, f)}
    model, _, _, loader, optimizer, scheduler = training_components(s, f, mode, spec, index, data / 'shared_init.pth')
    bn_layers = [layer for layer in model.modules() if isinstance(layer, s.torch.nn.modules.batchnorm._BatchNorm)]
    before = [[buffer.detach().clone() for buffer in layer.buffers(recurse=False)] for layer in bn_layers]
    metrics = train_epoch(model, optimizer, loader, f"冒烟 Fold {spec['fold']} {mode}", config, steps=4)
    if not bn_layers or any(layer.training or any(
        not s.torch.equal(previous, current) for previous, current in zip(buffers, layer.buffers(recurse=False))
    ) for layer, buffers in zip(bn_layers, before)):
        raise RuntimeError('冒烟自检发现 BatchNorm 未冻结或运行统计量已变化。')
    scheduler.step()
    avg, rows = evaluate(model, mode, 0, spec, volumes, s, f, full_hd=True)
    if matplotlib.get_backend().lower() != 'agg':
        raise RuntimeError('冒烟自检未使用 Agg 绘图后端。')
    with tempfile.TemporaryDirectory() as directory:
        figure, axes = plt.subplots()
        axes.bar(ORGANS, [rows[0][key] or 0 for key in DICE_COLUMNS])
        try:
            png = Path(directory) / 'smoke.png'
            write_atomic(png, lambda temp: figure.savefig(temp, format='png'))
            with png.open('rb') as stream:
                if stream.read(8) != b'\x89PNG\r\n\x1a\n':
                    raise ValueError('冒烟绘图没有生成有效的 PNG。')
        finally:
            plt.close(figure)
    log(f'冒烟自检通过 | {mode} | 4 步 loss={metrics["train_loss"]:.5f} | {case} 完整体 Dice={100 * avg:.2f}%'
        f' | HD95={rows[0]["macro_hd95_vox"]:.2f} 体素'
        f' | GPU 峰值 {s.torch.cuda.max_memory_reserved() / 2**30:.2f} GiB')


def paired_test(paired, metric, higher_is_better):
    values = [(row[f'original_{metric}'], row[f'fusion3_{metric}']) for row in paired
              if row[f'original_{metric}'] is not None and row[f'fusion3_{metric}'] is not None]
    if not values:
        raise ValueError(f'没有可比较的成对 {metric} 结果。')
    original, fusion = np.asarray(values).T
    delta = fusion - original
    wins = int(np.count_nonzero(delta > 0 if higher_is_better else delta < 0))
    ties = int(np.count_nonzero(delta == 0))
    ttest = stats.ttest_rel(fusion, original).pvalue if len(delta) >= 2 and ties != len(delta) else np.nan
    wilcoxon = stats.wilcoxon(delta).pvalue if ties != len(delta) else 1.0
    return {'original': mean_sd(original), 'fusion3': mean_sd(fusion), 'delta': mean_sd(delta),
            'paired_n': len(delta), 'fusion3_wins': wins, 'ties': ties, 'fusion3_win_rate': wins / len(delta),
            'paired_t_pvalue': float(ttest) if np.isfinite(ttest) else None,
            'wilcoxon_pvalue': float(wilcoxon) if np.isfinite(wilcoxon) else None}


def plot_summary(output, units, paired):
    figure, (curve, pairs) = plt.subplots(1, 2, figsize=(11, 4.8), layout='constrained')
    colors = {'original': '#b86325', 'fusion3': '#246e81'}
    for mode, color in colors.items():
        performance = np.array([[units[fold, mode][2][epoch] for epoch in EVAL_EPOCHS]
                                for fold in FOLDS]) * 100
        curve.fill_between(EVAL_EPOCHS, performance.min(0), performance.max(0), color=color, alpha=.16)
        curve.plot(EVAL_EPOCHS, performance.mean(0), color=color, marker='o', label=mode)
    curve.set(xlabel='Epoch', ylabel='Validation macro Dice (%)', xticks=EVAL_EPOCHS,
              title='Three-fold mean and range')
    curve.legend(loc='best', frameon=False)
    for row in paired:
        y = [100 * row[f'{mode}_macro_dice'] for mode in MODES]
        color = colors['fusion3'] if y[1] > y[0] else colors['original'] if y[1] < y[0] else '#777777'
        pairs.plot((0, 1), y, '-o', color=color, alpha=.57, markersize=4, linewidth=1)
    pairs.set(xlim=(-.25, 1.25), xticks=(0, 1), xticklabels=MODES, ylabel='Out-of-fold macro Dice (%)',
              title='Paired results for 18 patients')
    for axes in (curve, pairs):
        axes.grid(axis='y', alpha=.22)
        axes.spines[['top', 'right']].set_visible(False)
    try:
        write_atomic(output / 'cv_summary_plots.png', lambda temp: figure.savefig(temp, format='png', dpi=175))
    finally:
        plt.close(figure)


def summarize(out, protocol, protocol_sha, config):
    units = {}
    for spec in protocol['folds']:
        fold = spec['fold']
        for mode in MODES:
            directory = out / f'fold_{fold}' / mode
            if is_complete(directory):
                units[fold, mode] = read_completed(directory, spec, mode, unit_config(spec, mode, protocol_sha, config))
    if len(units) != 6:
        log(f'已完成 {len(units)}/6 个训练单元。全部完成后自动汇总。')
        return

    paired, fold_rows = [], []
    for spec in protocol['folds']:
        fold = spec['fold']
        summary = {'fold': f'Fold {fold}', 'patients': len(spec['val_cases'])}
        for mode in MODES:
            results, best_epoch, _ = units[fold, mode]
            summary[f'{mode}_best_epoch'] = best_epoch
            for metric in METRICS:
                name = f'{mode}_{metric}'
                values = mean_sd([results[case][metric] for case in spec['val_cases']])
                summary[f'{name}_mean'] = values['mean']
                summary[f'{name}_sd_across_folds'] = None
        fold_rows.append(summary)
        for case in spec['val_cases']:
            row = {'case': case, 'fold': fold}
            for mode in MODES:
                row.update({f'{mode}_{key}': value for key, value in units[fold, mode][0][case].items()})
            row['delta_dice'] = row['fusion3_macro_dice'] - row['original_macro_dice']
            paired.append(row)
    paired.sort(key=lambda row: row['case'])
    if len(paired) != 18 or len({row['case'] for row in paired}) != 18:
        raise ValueError('样本外汇总必须包含 18 个互不重复的病人。')
    overall = dict(fold='Mean ± SD', patients=len(paired))
    for mode in MODES:
        overall[f'{mode}_best_epoch'] = None
        for metric in METRICS:
            name = f'{mode}_{metric}'
            values = mean_sd([row[f'{name}_mean'] for row in fold_rows])
            overall[f'{name}_mean'] = values['mean']
            overall[f'{name}_sd_across_folds'] = values['sd']
    fold_rows.append(overall)

    organ_rows = []
    for organ in ORGANS:
        for mode in MODES:
            dice = mean_sd([row[f'{mode}_{organ}_dice'] for row in paired])
            hd = mean_sd([row[f'{mode}_{organ}_hd95_vox'] for row in paired])
            organ_rows.append(dict(organ=organ, mode=mode, n=dice['n'], dice_mean=dice['mean'], dice_sd=dice['sd'],
                                   hd95_vox_mean=hd['mean'], hd95_vox_sd=hd['sd']))
    dice = paired_test(paired, 'macro_dice', higher_is_better=True)
    dice['mean_delta_pp'] = 100 * dice['delta']['mean']
    hd = paired_test(paired, 'macro_hd95_vox', higher_is_better=False)
    tests = {'macro_dice': dice, 'macro_hd95_vox': hd, 'sd_ddof': 1,
             'checkpoint_selection': '每折用相同的六例选择最佳 epoch 并计算样本外指标。'}
    write_csv(out / 'cv_18cases_paired.csv', paired)
    write_csv(out / 'cv_fold_summary.csv', fold_rows)
    write_csv(out / 'cv_organ_summary.csv', organ_rows)
    write_json(out / 'cv_statistical_tests.json', tests)
    plot_summary(out, units, paired)

    def mean_text(result, multiplier):
        return f"{multiplier * result['mean']:.3f} ± {multiplier * result['sd']:.3f}"

    def p_text(value):
        return f'{value:.5g}' if value is not None else '未定义'

    log('18 例样本外配对结果（Mean ± 样本 SD）')
    log(f"宏平均 Dice（%） | original {mean_text(dice['original'], 100)} | "
        f"fusion3 {mean_text(dice['fusion3'], 100)} | 平均差 {dice['mean_delta_pp']:+.3f} pp | "
        f"fusion3 胜出 {dice['fusion3_wins']}/18（{dice['fusion3_win_rate']:.1%}）")
    log(f"宏平均 HD95（体素） | original {mean_text(hd['original'], 1)} | "
        f"fusion3 {mean_text(hd['fusion3'], 1)} | 平均差 {hd['delta']['mean']:+.3f}")
    for label, result in (('宏平均 Dice', dice), ('宏平均 HD95', hd)):
        log(f"{label} | 配对 t 检验 p={p_text(result['paired_t_pvalue'])} | "
            f"Wilcoxon p={p_text(result['wilcoxon_pvalue'])}")
    log(f'五项汇总已写入 {out}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path, help='解压后的本地数据目录')
    parser.add_argument('--code', type=Path, default=Path(__file__).resolve().parent, help='解压后的 Colab 代码目录')
    parser.add_argument('--out', required=True, type=Path, help='Google Drive 持久化输出目录')
    parser.add_argument('--fold', choices=('0', '1', '2', 'all'), default='all')
    parser.add_argument('--mode', choices=(*MODES, 'all'), default='all')
    parser.add_argument('--loss', choices=LOSSES, default='present_div8')
    parser.add_argument('--grad-accum-steps', type=int, default=1)
    parser.add_argument('--grad-clip', type=float, default=None)
    parser.add_argument('--verify-protocol-against', type=Path)
    parser.add_argument('--smoke', action='store_true', help='仅运行 4 个训练步骤、一例完整体推理和 Agg 画图')
    args = parser.parse_args()
    if args.grad_accum_steps < 1:
        parser.error('--grad-accum-steps 必须是正整数。')
    if args.grad_clip is not None and (not np.isfinite(args.grad_clip) or args.grad_clip <= 0):
        parser.error('--grad-clip 必须是有限正数；关闭裁剪时请省略该参数。')
    data, code, out = (path.expanduser().resolve() for path in (args.data, args.code, args.out))
    config = dict(loss=args.loss, grad_accum_steps=args.grad_accum_steps, grad_clip=args.grad_clip,
                  trainer_sha256=digest(Path(__file__).resolve()))
    configure_output(out, config, args.verify_protocol_against)
    names, groups, identity = verify_bundle(data, code)
    protocol = get_protocol(out, data, groups, identity)
    if args.verify_protocol_against is not None:
        verify_protocol(protocol, args.verify_protocol_against)
        log(f'已逐项核对三折协议：{args.verify_protocol_against}')
    protocol_sha = digest(out / 'cv_folds_protocol.json')
    folds = FOLDS if args.fold == 'all' else (int(args.fold),)
    modes = MODES if args.mode == 'all' else (args.mode,)
    if not args.smoke and all(is_complete(out / f'fold_{fold}' / mode) for fold in folds for mode in modes):
        for fold in folds:
            for mode in modes:
                directory = out / f'fold_{fold}' / mode
                with runtime_lock(directory):
                    spec = protocol['folds'][fold]
                    read_completed(directory, spec, mode, unit_config(spec, mode, protocol_sha, config))
                    (directory / 'resume.pth').unlink(missing_ok=True)
                    log(f'Fold {fold} {mode} 已完成，载入已保存结果。')
        summarize(out, protocol, protocol_sha, config)
        return

    os.environ['LKA_COLAB_DATA'] = str(data)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    sys.path.insert(0, str(code))
    import run_stage2 as s
    import followup as f

    if tuple(s.NAMES[1:]) != ORGANS or s.LISTS.resolve() != code / 'official/2D/lists/lists_Synapse':
        raise ValueError('基础 Colab 模块的类别或名单路径与协议不一致。')
    torch = s.torch
    if not torch.cuda.is_available():
        raise RuntimeError('请在 Colab 选择 GPU 运行时后重试。')
    torch.cuda.set_device(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    index = {name: i for i, name in enumerate(names)}
    if args.smoke:
        smoke_test(data, groups, protocol['folds'][folds[0]], modes[-1], index, identity, config, s, f)
        return
    for fold in folds:
        for mode in modes:
            train_unit(out / f'fold_{fold}' / mode, data, groups, protocol['folds'][fold], mode, index,
                       identity, protocol_sha, config, s, f)
            torch.cuda.empty_cache()
    summarize(out, protocol, protocol_sha, config)


if __name__ == '__main__':
    main()
