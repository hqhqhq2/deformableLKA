#!/usr/bin/env python3
"""P4 三折配对消融。只允许使用 P2 开发集，固定 epoch 16。"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix
import torch
from torch import nn
from torch.nn import functional as F

import run_colab_3fold_cv as cv

MODES = ('equal3', 'repeat_trained', 'fusion3_stable', 'fusion3_stable_drop')
SIMPLE = ('original', 'fusion3', 'equal3')
GRIDS = (7, 14, 28, 56)
P_DROP = 0.25
PROTOCOL = '2559476bec1d86ecd5684a4ca33d5b3f88fdd608e9b5ccab6ebaafd2a6794523'
MANIFEST = 'e2c8fd843d1166487e86e012a9b69dfb596ac49f8bbd6161ea30b32c93f9c4d4'
BACKBONE = 'd77f55a02b9839d09ab10ddd7b9a7f9e67a1e05ab568b7a667ae4c28abd8b5dd'
P2_CONFIG = dict(loss='present_div8', grad_accum_steps=1, grad_clip=None,
                 trainer_sha256='43787e201b5686800d55e0cc3222bc1a701468ca68df52eeb5221654983be8a9')
# docs/review_20261212/cases.csv, stage=P2, epoch=16, arm={mode}__present_div8.
HISTORY_DIGEST = {
    'original': 'e9a73391970e3b399bd501ec6fed4fbedff3eee285a8eb9ccd25fbd5f469c2b2',
    'fusion3': '4f83ef1b5628f91bca34b3155bae3a49d685dbbc3733eb907f6b9332449bd766',
}
STAGE1_PATIENTS = '1edd3ff9aa1d4c9a17ca873c04142bf4271583c6c51d71957a14113eb99a1ffd'
STAGE1_STATS = '66a085c6186e5cf4ba58422ba28f1c517abc193c439112fe64252da4aa3179de'
METRICS = ('macro_dice', 'macro_hd95_vox', 'slice_absent_fp_rate', *cv.DICE_COLUMNS)
REPORT = (*METRICS, 'distant_rate')
GROUPS = ('foreground', 'background', 'agree1', 'agree1_prev', 'agree1_next')


def check(condition, message):
    if not condition:
        raise ValueError(message)


class Fusion(nn.Module):
    """Reuse P2 convolution objects, including their seeded weights and zero projection."""

    def __init__(self, source, stable):
        super().__init__()
        self.stable = stable
        if stable:
            self.query, self.key = source.query, source.key
            self.logit_scale = nn.Parameter(source.value.weight.new_tensor(math.log(2.)))
            self.direction_bias = nn.Parameter(source.value.weight.new_zeros(3))
            # Per slice, never across z. No affine parameters or running statistics.
            self.norm = nn.GroupNorm(1, source.value.in_channels, affine=False)
        self.value, self.proj = source.value, source.proj

    def temperature_scale(self):
        return self.logit_scale.clamp(max=math.log(10.)).exp()

    def attention(self, features):
        b, s, c, h, w = features.shape
        if not self.stable:
            return features.new_full((b, s, h, w), 1 / 3)
        q = F.normalize(self.query(features[:, 1]), dim=1)
        k = F.normalize(self.key(features.flatten(0, 1)), dim=1).view(b, s, -1, h, w)
        logits = (q[:, None] * k).sum(2) * self.temperature_scale()
        return (logits + self.direction_bias.view(1, 3, 1, 1)).softmax(1)

    def forward(self, features):
        weights = self.attention(features)
        flat = features.flatten(0, 1)
        values = self.value(self.norm(flat) if self.stable else flat).view_as(features)
        return features[:, 1] + self.proj((weights[:, :, None] * values).sum(1))


class SlicePolicy:
    """P2 stacks z as channels. Its seeded XY Affine never reverses z.

    Apply after augmentation, before the encoder. A private RNG is checkpointed
    separately so neither the loader nor Python/NumPy/imgaug/torch sees a draw.
    """

    def __init__(self, mode, fold):
        self.mode = mode
        self.rng = random.Random(f'p4-neighbors/{cv.SEED}/{fold}')
        self.diagnostic = None

    def __call__(self, model, inputs):
        x, = inputs
        check(x.ndim == 4 and x.shape[1] == 3, 'Expected [B,3,H,W]')
        if self.diagnostic is not None:
            check(not model.training, 'Diagnostic override during training')
            repeat = self.diagnostic == 'repeat'
        else:
            repeat = self.mode == 'repeat_trained'
        if repeat:
            return (x[:, [1, 1, 1]],)
        if model.training and self.mode == 'fusion3_stable_drop':
            # B=1 in P2. Sample independently even for larger synthetic batches.
            y = x
            for i in range(len(x)):
                if self.rng.random() < P_DROP:
                    if y is x:
                        y = x.clone()
                    indices = self.rng.choice(([1, 1, 1], [0, 1, 1], [1, 1, 2]))
                    y[i] = x[i, indices]
            return (y,)
        return inputs


def adapt(model, mode, fold):
    check(mode in MODES and model.input_mode == 'fusion3', 'P4 requires P2 fusion3')
    if mode != 'repeat_trained':
        model.cross_slice_fusion = nn.ModuleList(
            Fusion(layer, stable=mode != 'equal3') for layer in model.cross_slice_fusion)
    # In P2 these branches always have grad=None (RGB input, decoder_3 has no skip).
    # Mark them explicitly inactive. AdamW already skips them, all state keys stay intact.
    for name, param in model.named_parameters():
        if name.startswith(('backbone.conv.', 'decoder_3.x1_linear.', 'decoder_3.layer_lka_')):
            param.requires_grad_(False)
    model.slice_policy = SlicePolicy(mode, fold)
    model.register_forward_pre_hook(model.slice_policy)
    return model


def components(s, f, mode, spec, index, init):
    # cv seeds model creation, verifies shared_init, reseeds augmentation and shuffle,
    # then constructs the original loader, optimizer and scheduler in that order.
    factory = SimpleNamespace(load_model=lambda base: adapt(f.load_model(base), mode, spec['fold']))
    return cv.training_components(s, factory, 'fusion3', spec, index, init)


def attention_stats(gt, maps):
    """Stage 1 fractional grid footprints. Keep both signs even in a mixed cell."""
    prev, center, nxt = gt[:-2], gt[1:-1], gt[2:]
    left = np.zeros_like(gt, dtype=bool)
    right = np.zeros_like(left)
    left[1:-1] = (prev == center) & (nxt != center)
    right[1:-1] = (prev != center) & (nxt == center)
    rows = []
    for grid in GRIDS:
        a = maps[grid].astype(np.float64)
        check(a.shape == (len(gt), 3, grid, grid) and np.isfinite(a).all()
              and a.min() >= 0 and np.allclose(a.sum(1), 1, atol=1e-6, rtol=0), 'Invalid attention')
        entropy = -(a * np.log(a.clip(min=1e-30))).sum(1)
        diff = a[:, 0] - a[:, 2]

        def overlap(n):
            edge = np.arange(grid + 1, dtype=float) * n / grid
            px = np.arange(n)
            return csr_matrix(np.maximum(0, np.minimum(edge[1:, None], px + 1)
                                         - np.maximum(edge[:-1, None], px)))

        h, w = map(overlap, gt.shape[1:])

        def project(mask):
            return np.stack([(w @ (h @ plane).T).T for plane in mask])

        fg, bg, p, n = map(project, (gt > 0, gt == 0, left, right))
        for group, mass, signed in zip(GROUPS, (fg, bg, p + n, p, n), (None, None, p - n, p, -n)):
            total = mass.sum()
            row = dict(grid=grid, group=group, pixels=round(float(total)))
            for key, values in zip(('prev', 'center', 'next', 'entropy'), (*a.transpose(1, 0, 2, 3), entropy)):
                row[key + '_mean'] = float((mass * values).sum() / total) if total else None
            row['matched_minus_unmatched'] = (
                float((diff * signed).sum() / total) if total and signed is not None else None)
            rows.append(row)
    return rows


def distant_rate(gt, pred):
    """Distance from the first/last GT slice, excluding volume-absent organs."""
    count = 0
    z = np.arange(len(gt))
    for k in range(1, 9):
        present = np.flatnonzero((gt == k).any((1, 2)))
        if len(present):
            far = np.maximum(present[0] - z, z - present[-1]) >= 5
            count += int((pred == k).sum((1, 2))[far].sum())
    return count / np.count_nonzero(gt)


@torch.inference_mode()
def observe(model, f, images, truth, arm):
    """Only the explicit counterfactual may bypass repeat_trained's normal input."""
    maps = {g: [] for g in GRIDS}
    maxima = {g: [] for g in GRIDS}

    def capture(layer, inputs, output):
        x, = inputs
        b, s, c, h, w = x.shape
        if isinstance(layer, Fusion):
            weights = layer.attention(x)
        else:  # Unmodified P2 module in repeat_trained.
            q = layer.query(x[:, 1]).unsqueeze(1)
            k = layer.key(x.flatten(0, 1)).view(b, s, -1, h, w)
            weights = ((q * k).sum(2) * layer.scale).softmax(1)
        maps[h].append(weights.cpu().numpy())
        maxima[h].append(output.abs().amax())

    model.eval()
    handles = [layer.register_forward_hook(capture) for layer in model.cross_slice_fusion]
    try:
        model.slice_policy.diagnostic = arm
        pred = f.predict(model, images, truth.shape[1:], 'fusion3')
    finally:
        model.slice_policy.diagnostic = None
        for handle in handles:
            handle.remove()
    check(pred.shape == truth.shape and pred.max() <= 8 and np.array_equal(pred, pred.astype(np.uint8)),
          'Mask format')
    pred = pred.astype(np.uint8, copy=False)
    stats = attention_stats(truth, {g: np.concatenate(v) for g, v in maps.items()})
    peaks = {g: torch.stack(v).max().item() for g, v in maxima.items()}
    for row in stats:
        row['fusion_max_abs'] = peaks[row['grid']]
    return pred, stats


def final_validation(directory, model, mode, spec, volumes, s, f):
    """One primary pass plus one paired diagnostic pass. P2 computes both sets of scores."""
    primary = 'repeat' if mode == 'repeat_trained' else 'real'
    patients, rows = [], []
    for case, (images, truth) in volumes.items():
        masks, scores, stats = {}, {}, {}
        for arm in (primary, 'real' if primary == 'repeat' else 'repeat'):
            pred, stats[arm] = observe(model, f, images, truth, arm)
            masks[arm] = pred
            # Reuse the exact P2 confusion matrix, Strict macro and HD95 implementations.
            replay = SimpleNamespace(predict=lambda *_: pred, hd95=f.hd95)
            _, (row,) = cv.evaluate(model, mode, 16, spec, {case: (images, truth)}, s, replay)
            row['distant_rate'] = distant_rate(truth, pred)
            scores[arm] = row
        path = directory / f'{case}.npz'

        def save(tmp):
            with tmp.open('wb') as stream:
                np.savez_compressed(stream, **masks)

        cv.write_atomic(path, save)
        delta = {k: scores['real'][k] - scores['repeat'][k] if scores['real'][k] is not None else None
                 for k in REPORT}
        patients.append(dict(case=case, scores=scores, real_minus_repeat=delta,
                             attention=stats, npz_sha256=cv.digest(path)))
        rows.append(scores[primary])
    paired = {k: cv.mean_sd([p['real_minus_repeat'][k] for p in patients])['mean'] for k in REPORT}
    cv.write_json(directory / 'diagnostics_epoch16.json',
                  dict(mode=mode, fold=spec['fold'], epoch=16, primary=primary,
                       mean_real_minus_repeat=paired, patients=patients))
    return float(np.mean([row['macro_dice'] for row in rows])), rows


def train_unit(directory, config, spec, mode, data, groups, index, s, f, smoke=False):
    expected = cv.unit_config(spec, mode, PROTOCOL, config)
    with cv.runtime_lock(directory):
        if not smoke:
            cv.bind_config(directory, 'UNIT_CONFIG.json', expected)
            if cv.is_complete(directory):
                completed(directory, expected, spec, mode)
                (directory / 'resume.pth').unlink(missing_ok=True)
                cv.log(f'{directory} 已完成并核验')
                return
            for path in directory.glob('.*.tmp'):
                path.unlink()
        resume = directory / 'resume.pth'
        state = None
        if not smoke and resume.exists():
            state = torch.load(resume, map_location='cpu', weights_only=True)
            check(state['unit'] == expected, 'Checkpoint identity mismatch')
        cases = spec['val_cases']
        if smoke:
            cases = [min(cases, key=lambda c: len(groups[c]))]
        volumes = {c: cv.validation_volume(data, c, groups[c], MANIFEST, s, f) for c in cases}
        model, aug, shuffle, loader, optimizer, scheduler = components(
            s, f, mode, spec, index, None if state else data / 'shared_init.pth')
        prefix = f"Fold {spec['fold']} {mode}"
        cv.log(f'{prefix} | parameters={sum(p.numel() for p in model.parameters()):,} | '
               f'trainable={sum(p.numel() for p in model.parameters() if p.requires_grad):,}')
        if smoke:
            import tempfile
            with tempfile.TemporaryDirectory() as tmp:
                cv.train_epoch(model, optimizer, loader, prefix, config, steps=4)
                check(all(not m.training for m in model.modules()
                          if isinstance(m, nn.modules.batchnorm._BatchNorm)), 'BN statistics')
                final_validation(Path(tmp), model, mode, spec, volumes, s, f)
            cv.log('四步训练、整卷验证、诊断与掩膜冒烟通过')
            return
        history = []
        if state:
            history = state['history']
            cv.check_history(history, state['epoch'], spec, mode)
            model.load_state_dict(state['model'], strict=True)
            optimizer.load_state_dict(state['optimizer'])
            scheduler.load_state_dict(state['scheduler'])
            check(scheduler.last_epoch == len(history)
                  and optimizer.param_groups[0]['lr'] == scheduler.get_last_lr()[0], 'Scheduler mismatch')
            cv.restore_rng(state['rng'], s, shuffle, aug)
            model.slice_policy.rng.setstate(state['neighbor_rng'])
            del state
            cv.log(f'{prefix} 从 epoch {len(history)} 恢复')
        # Keep the extra HD95 calculation on new interim highs exactly as in P2.
        # No best-epoch checkpoint or best-validation table is used for selection.
        predictor = SimpleNamespace(predict=lambda net, x, shape, _: f.predict(net, x, shape, 'fusion3'),
                                    hd95=f.hd95)
        durations = []
        for epoch in range(len(history) + 1, cv.EPOCHS + 1):
            started = time.monotonic()
            lr = optimizer.param_groups[0]['lr']
            metrics = cv.train_epoch(model, optimizer, loader, f'{prefix} epoch {epoch}', config)
            scheduler.step()
            avg, rows = None, []
            if epoch == cv.EPOCHS:
                avg, rows = final_validation(directory, model, mode, spec, volumes, s, f)
            elif epoch in cv.EVAL_EPOCHS:
                best = max((h['val_dice'] for h in history if h['validation']), default=-1.)
                avg, rows = cv.evaluate(model, mode, epoch, spec, volumes, s, predictor, best=best)
            # NumPy scalar metrics cannot be unpickled by torch 2.4 weights_only.
            record = dict(epoch=epoch, **metrics, lr=lr, next_lr=scheduler.get_last_lr()[0],
                          val_dice=avg, validation=rows)
            history.append(json.loads(json.dumps(record, allow_nan=False, default=lambda x: x.item())))
            cv.write_atomic(resume, lambda tmp: torch.save(dict(
                unit=expected, epoch=epoch, model=model.state_dict(), optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(), history=history, rng=cv.rng_state(s, shuffle, aug),
                neighbor_rng=model.slice_policy.rng.getstate()), tmp))
            cv.publish_history(directory, history, 0)
            durations.append(time.monotonic() - started)
            cv.log(f'{prefix} epoch {epoch} 已提交 | Dice={avg} | {durations[-1]:.1f}s')
            if len(durations) % 2 == 0 and epoch < cv.EPOCHS:
                eta = (cv.EPOCHS - epoch) * np.mean(durations) / 60
                cv.log(f'按当前运行时每两轮均耗时估算还需 {eta:.0f} 分钟，另计终轮额外诊断')
        cv.publish_history(directory, history, 0, replay=True)
        cv.save_weights(directory / 'last_epoch16_model.pth', model, torch)
        completed(directory, expected, spec, mode)
        cv.write_atomic(directory / 'STATUS.txt', lambda tmp: tmp.write_text('COMPLETE\n'))
        resume.unlink(missing_ok=True)


def read_final(directory, expected, spec, mode):
    check(cv.read_json(directory / 'UNIT_CONFIG.json') == expected, f'Unit mismatch: {directory}')
    path = directory / 'history.json'
    if mode in cv.MODES and not path.is_file():
        # Some exports kept only the fixed endpoint. Its 18-patient digest is still mandatory.
        rows = cv.read_csv(cv.evaluation_path(directory, 16))
        check([r['case'] for r in rows] == spec['val_cases'], 'P2 CSV patient mismatch')
        for row in rows:
            row['fold'], row['epoch'] = int(row['fold']), int(row['epoch'])
            check((row['fold'], row['mode'], row['epoch']) == (spec['fold'], mode, 16), 'P2 CSV identity')
            for k in METRICS:
                row[k] = float(row[k]) if row[k] else None
    else:
        history = cv.read_json(path)
        cv.check_history(history, 16, spec, mode)
        rows = history[-1]['validation']
        check(math.isclose(history[-1]['val_dice'], np.mean([r['macro_dice'] for r in rows])),
              'Inconsistent final Dice')
    for row in rows:
        check(all(math.isfinite(row[k]) for k in METRICS if k != 'gallbladder_dice'
                  or row['case'] != 'case0023'), f'Invalid P2 metrics: {directory}')
        check((row['gallbladder_dice'] is None) == (row['case'] == 'case0023'), 'Absent gallbladder')
    return rows


def completed(directory, expected, spec, mode):
    rows = read_final(directory, expected, spec, mode)
    check((directory / 'last_epoch16_model.pth').stat().st_size > 0, 'Empty checkpoint')
    diag = cv.read_json(directory / 'diagnostics_epoch16.json')
    primary = 'repeat' if mode == 'repeat_trained' else 'real'
    check((diag['primary'], diag['mode'], diag['fold'], diag['epoch']) == (primary, mode, spec['fold'], 16)
          and [p['case'] for p in diag['patients']] == spec['val_cases'], 'Diagnostic identity')
    for item, row in zip(diag['patients'], rows):
        check(item['scores'][primary] == row and math.isfinite(row['distant_rate'])
              and cv.digest(directory / (row['case'] + '.npz')) == item['npz_sha256'],
              f"Corrupt result: {directory}/{row['case']}")
    return rows, diag['patients']


def historical(source, protocol):
    check(cv.read_json(source / 'run_config.json') == P2_CONFIG, 'P2 present_div8 configuration')
    result = {}
    for mode in cv.MODES:
        rows = []
        for spec in protocol['folds']:
            directory = source / f"fold_{spec['fold']}" / mode
            check(cv.is_complete(directory), f'Incomplete P2: {directory}')
            rows.extend(read_final(directory, cv.unit_config(spec, mode, PROTOCOL, P2_CONFIG), spec, mode))
        rows.sort(key=lambda r: r['case'])
        payload = [[r['case'], r['fold'], *[format(r[k], '.10f') if r[k] is not None else None
                                           for k in METRICS]] for r in rows]
        check(hashlib.sha256(json.dumps(payload).encode()).hexdigest() == HISTORY_DIGEST[mode],
              f'{mode} 与已核验 P2 终轮不一致')
        result[mode] = rows
    return result


def supplement(source, out, baseline, replay=None):
    """P2 never stored distant FP. Join verified Stage 1 replay by (case, fold)."""
    path = source.parent / 'p4_stage1_ceiling_v1/patients.csv'
    if path.is_file():
        check(cv.digest(path) == STAGE1_PATIENTS, 'Stage 1 patients.csv mismatch')
        patients = {r['case']: r for r in cv.read_csv(path)}
        for mode, prefix in zip(cv.MODES, ('original', 'real')):
            for row in baseline[mode]:
                old = patients[row['case']]
                check(int(old['fold']) == row['fold']
                      and abs(float(old[prefix + '_dice']) - row['macro_dice']) <= .0005
                      and abs(float(old[prefix + '_hd']) - row['macro_hd95_vox']) <= .10
                      and abs(float(old[prefix + '_absent_fp_rate']) - row['slice_absent_fp_rate']) <= .0005,
                      'Stage 1 pairing mismatch')
                row['distant_rate'] = float(old[prefix + '_distant_rate'])
        return 'p4_stage1_ceiling_v1/patients.csv'
    # Fallback if the user kept only P2. Never retrain, never replace a historical metric.
    cache = out / 'p2_distant_rates.json'
    saved = cv.read_json(cache) if cache.exists() else {}
    for mode in cv.MODES:
        for fold in cv.FOLDS:
            key = f'fold_{fold}/{mode}'
            rows = [r for r in baseline[mode] if r['fold'] == fold]
            if key not in saved:
                check(replay is not None, '远处误报率缺失，需提供 Stage 1 患者表或在 GPU 执行汇总')
                data, groups, s, f = replay
                model = f.load_model(mode, source / key / 'last_epoch16_model.pth').eval()
                rates = {}
                for row in rows:
                    case = row['case']
                    x, y = cv.validation_volume(data, case, groups[case], MANIFEST, s, f)
                    pred = f.predict(model, x, y.shape[1:], mode)
                    proxy = SimpleNamespace(predict=lambda *_: pred, hd95=f.hd95)
                    _, (now,) = cv.evaluate(model, mode, 16, dict(fold=fold), {case: (x, y)}, s, proxy)
                    for k in METRICS:
                        if row[k] is None and now[k] is None:
                            continue
                        check(abs(row[k] - now[k]) <= (.10 if k == 'macro_hd95_vox' else .0005),
                              f'{case} failed P2 replay: {k}')
                    rates[case] = distant_rate(y, pred)
                del model
                saved[key] = rates
                cv.write_json(cache, saved)
            for row in rows:
                row['distant_rate'] = saved[key][row['case']]
    return cache.name


def paired_tables(results):
    """Patient-weighted OOF. All deltas are candidate minus reference."""
    ordered = {m: sorted(rows, key=lambda r: r['case']) for m, rows in results.items()}
    keys = [(r['case'], r['fold']) for r in ordered['original']]
    check(len(set(c for c, _ in keys)) == len(keys) == 18
          and all(sum(f == i for _, f in keys) == 6 for i in cv.FOLDS), 'Expected 18 OOF patients')
    paired = [dict(case=c, fold=f) for c, f in keys]
    for mode, rows in ordered.items():
        check([(r['case'], r['fold']) for r in rows] == keys, 'Patient pairing mismatch')
        for dest, r in zip(paired, rows):
            dest.update({mode + '_' + k: r[k] for k in REPORT})

    def values(mode, key='macro_dice'):
        return np.array([r[key] for r in ordered[mode]], dtype=float)

    reference = max(SIMPLE, key=lambda m: values(m).mean()) if 'equal3' in ordered else None
    folds = np.array([f for _, f in keys])
    summary, organs, contrasts = [], [], []
    for mode in ordered:
        dice, hd = values(mode) * 100, values(mode, 'macro_hd95_vox')
        worst = int(hd.argmax())
        row = dict(mode=mode, dice_pct=dice.mean(), median_pct=np.median(dice),
                   **{f'fold_{i}_pct': dice[folds == i].mean() for i in cv.FOLDS},
                   hd95_vox=hd.mean(), worst_hd95_vox=hd[worst], worst_case=keys[worst][0],
                   absent_pct=100 * values(mode, 'slice_absent_fp_rate').mean(),
                   distant_pct=100 * values(mode, 'distant_rate').mean(), reference=reference)
        for organ, name in zip(cv.ORGANS, cv.DICE_COLUMNS):
            a = values(mode, name) * 100
            organs.append(dict(mode=mode, organ=organ, n=int(np.isfinite(a).sum()),
                               mean_pct=np.nanmean(a), median_pct=np.nanmedian(a)))
        for other in ordered:
            if other == mode and other != reference:
                continue
            d = (values(mode) - values(other)) * 100
            by_fold = [float(d[folds == i].mean()) for i in cv.FOLDS]
            effect = dict(delta_pp=d.mean(), median_delta_pp=np.median(d),
                          **{f'fold_{i}_pp': v for i, v in enumerate(by_fold)},
                          positive_folds=sum(v > 0 for v in by_fold),
                          wins=int((d > 0).sum()), ties=int((d == 0).sum()), losses=int((d < 0).sum()),
                          loo_min_pp=float(((d.sum() - d) / 17).min()),
                          delta_hd95_vox=(hd - values(other, 'macro_hd95_vox')).mean())
            for k in REPORT[2:]:
                effect['delta_' + k + '_pp'] = 100 * np.nanmean(values(mode, k) - values(other, k))
            contrasts.append(dict(mode=mode, reference=other, **effect))
            if other == reference:
                row.update(effect)
                # Small tolerance only on inclusive decimal boundaries, never for wins.
                row['passes'] = bool(effect['delta_pp'] >= .5 - 1e-12 and effect['positive_folds'] >= 2
                                     and effect['wins'] >= 11 and effect['delta_hd95_vox'] <= 1 + 1e-12
                                     and min(effect['delta_' + k + '_kidney_dice_pp']
                                             for k in ('left', 'right')) >= -.5 - 1e-12)
        summary.append(row)
    return paired, summary, organs, contrasts


def summarize(out, source, protocol, config, results, replay=None):
    diagnostics, attention = [], []
    for mode in MODES:
        rows = []
        for spec in protocol['folds']:
            directory = out / f"fold_{spec['fold']}" / mode
            if not cv.is_complete(directory):
                continue
            unit = cv.unit_config(spec, mode, PROTOCOL, config)
            scores, patients = completed(directory, unit, spec, mode)
            rows.extend(scores)
            for p in patients:
                key = dict(case=p['case'], fold=spec['fold'], mode=mode)
                d = dict(key)
                for arm in ('real', 'repeat'):
                    d.update({arm + '_' + k: p['scores'][arm][k] for k in REPORT})
                    attention.extend(dict(**key, arm=arm, **r) for r in p['attention'][arm])
                d.update({'real_minus_repeat_' + k: v for k, v in p['real_minus_repeat'].items()})
                diagnostics.append(d)
        cv.log(f'{mode} 已完成 {len(rows)//6}/3 折')
        if len(rows) == 18:
            results[mode] = rows
    if not diagnostics:
        return
    path = source.parent / 'p4_stage1_ceiling_v1/gate_attn_stats.csv'
    if path.exists():
        check(cv.digest(path) == STAGE1_STATS, 'Stage 1 gate_attn_stats.csv mismatch')
        for r in cv.read_csv(path):
            if r['group'] in GROUPS:
                attention.append({k: r.get(k) for k in attention[0]}
                                 | dict(mode='fusion3', arm='real'))
    cv.write_csv(out / 'gate_attn_stats.csv', attention)
    cv.write_csv(out / 'real_vs_repeat.csv', diagnostics)
    if len(results) == 2:
        return
    origin = supplement(source, out, results, replay)
    paired, summary, organs, contrasts = paired_tables(results)
    for name, table in zip(('paired_18cases', 'summary', 'organs', 'contrasts'),
                           (paired, summary, organs, contrasts)):
        cv.write_csv(out / f'{name}.csv', table)
    cv.write_json(out / 'decision.json', dict(
        epoch=16, seed=cv.SEED, distant_source=origin, modes=list(results),
        reference=summary[0]['reference'], complete=len(results) == 6,
        thresholds=dict(min_delta_pp=.5, min_positive_folds=2, min_wins=11,
                        max_delta_hd95_vox=1., min_each_kidney_delta_pp=-.5),
        passed=[r['mode'] for r in summary if r.get('passes')]))
    for r in summary:
        cv.log(f"{r['mode']} Dice={r['dice_pct']:.3f}% | vs {r['reference']} | pass={r.get('passes')}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--code', required=True, type=Path)
    parser.add_argument('--runs', type=Path, default=Path('runs'))
    parser.add_argument('--fold', type=int, choices=cv.FOLDS, default=0)
    parser.add_argument('--mode', choices=MODES, default='equal3')
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument('--smoke', action='store_true')
    actions.add_argument('--summary-only', action='store_true')
    args = parser.parse_args()
    data, code, runs = [p.expanduser().resolve() for p in (args.data, args.code, args.runs)]
    source = runs / 'p2_3fold_present_dice_2026'
    out = runs / 'p4_fusion_ablation_2026'
    check(not out.is_symlink() and source.resolve().parent == runs and source.resolve() != out
          and source.name not in runs.parts and source.resolve() not in (data, *data.parents),
          'Use a separate P4 output directory')
    ref = source / 'cv_folds_protocol.json'
    check(cv.digest(ref) == PROTOCOL and cv.digest(data / 'p2_bundle_manifest.json') == MANIFEST,
          'Protocol or manifest mismatch')
    check(cv.digest(Path(cv.__file__)) == P2_CONFIG['trainer_sha256']
          and cv.digest(code / 'official/2D/networks/MaxViT_deform_LKA.py') == BACKBONE,
          'P2 trainer or backbone mismatch')
    names, groups, identity = cv.verify_bundle(data, code)
    manifest = cv.read_json(data / 'p2_bundle_manifest.json')
    for name in names:
        member = f'train_npz/{name}.npz'
        check(cv.digest(data / member) == manifest['file_sha256'][member], f'Data mismatch: {name}')
    baseline = historical(source, cv.read_json(ref))
    config = dict(**P2_CONFIG, p4_sha256=cv.digest(Path(__file__)), seed=cv.SEED,
                  init_sha256=cv.INIT_SHA256, manifest_sha256=identity, neighbor_drop=P_DROP,
                  eval_epochs=list(cv.EVAL_EPOCHS), hd_epochs=list(cv.HD_EPOCHS), primary_epoch=16)
    cv.configure_output(out, config, ref)
    with cv.runtime_lock(out):
        copy = out / ref.name
        if not copy.exists():
            cv.write_atomic(copy, lambda tmp: tmp.write_bytes(ref.read_bytes()))
        check(cv.digest(copy) == PROTOCOL, 'P4 protocol copy mismatch')
    # Even the potentially writing P2 protocol helper only sees the private verified copy.
    protocol = cv.get_protocol(out, data, groups, identity)
    os.environ.update(LKA_COLAB_DATA=str(data), CUBLAS_WORKSPACE_CONFIG=':4096:8')
    sys.path.insert(0, str(code))
    import run_stage2 as s
    import followup as f

    check(tuple(s.NAMES[1:]) == cv.ORGANS and s.LISTS.resolve() == code / 'official/2D/lists/lists_Synapse',
          'P2 label or dataset mismatch')
    if torch.cuda.is_available():
        torch.cuda.set_device(0)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    if not args.summary_only:
        check(torch.cuda.is_available(), '请选择 Colab GPU')
        directory = out / f'fold_{args.fold}' / args.mode
        train_unit(directory, config, protocol['folds'][args.fold], args.mode, data, groups,
                   {n: i for i, n in enumerate(names)}, s, f, args.smoke)
        if args.smoke:
            return
        torch.cuda.empty_cache()
    with cv.runtime_lock(out):
        summarize(out, source, protocol, config, baseline, (data, groups, s, f))


if __name__ == '__main__':
    main()
