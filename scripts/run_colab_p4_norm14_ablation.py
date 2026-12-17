#!/usr/bin/env python3
"""P4 Grid-14 出口无仿射 LayerNorm 与邻层丢弃对照实验（仅 P2 开发集）。"""

import argparse
from collections import defaultdict
import csv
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
import torch
from torch import nn
from torch.nn import functional as F

import run_colab_3fold_cv as cv
import run_colab_p4_fusion_ablation as p4
import run_colab_p4_mechanism_diag as mech

MODES = ('fusion3_stable_drop_norm14', 'original_norm14', 'fusion3_norm14', 'fusion3_drop')
DEFAULT_MODE = MODES[0]
GRIDS = (7, 14, 28, 56)
P_DROP = 0.25
PROTOCOL = p4.PROTOCOL
MANIFEST = p4.MANIFEST
BACKBONE = p4.BACKBONE
MERIT_NETWORKS = '4b74afc01be10ec80aa9b2eade89acd468bb07e4089e115eac1ca83f62b3512f'
MAXXVIT_4OUT = '2d3e98c2796cd2dc19d4771ae31e385486256c48b252c5457c3a6c3bee6aef12'
P2_CONFIG = p4.P2_CONFIG
OUTPUT = 'p4_norm14_ablation_2026'
P2_DIR = 'p2_3fold_present_dice_2026'
P4_DIR = 'p4_fusion_ablation_2026'
MECHANISM_ARMS = ('normal', 'grid14_skip_shift', 'grid14_skip_zero', 'grid7_shift', 'grid7_zero')
OLD_F0 = dict(dice=0.68771, hd95=23.91, distant=0.01144, grid14_skip_shift_pp=0.02,
              res_center=1.23e-5, pre_ln_rms=42857.0)
P2_F0 = dict(fusion3_dice=0.70365, fusion3_hd95=14.88,
             original_dice=0.69651, original_hd95=14.94)
# Verified v1 script SHA-256: training & epoch-16 validation for fusion3_stable_drop_norm14
# were bit-for-bit identical; only post-training mechanism_unit failed on skip_capture arity.
LEGACY_V1_SCRIPT_SHA256 = '66f1f79e2d76dcec16efc887276fb6e1a7dbed47b048d396d1585dea3f14a65b'
LEGACY_V1_COMPAT_MODES = ('fusion3_stable_drop_norm14',)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def normalize_grid14(x):
    """Normalize channels independently at each slice and spatial position."""
    check(x.ndim == 4 and x.shape[1:] == (384, 14, 14), f'Grid 14 shape: {tuple(x.shape)}')
    y = x.permute(0, 2, 3, 1)
    y = F.layer_norm(y, (y.shape[-1],), weight=None, bias=None, eps=1e-5)
    return y.permute(0, 3, 1, 2).contiguous()


class Norm14Hook:
    """Replace only the second feature returned by model.backbone (or passively capture when disabled)."""

    def __init__(self, apply_norm=True):
        self.apply_norm = apply_norm
        self.pre = None
        self.post = None
        self.capture = False

    def __call__(self, module, inputs, output):
        check(isinstance(output, (tuple, list)) and len(output) == 4,
              'model.backbone must return Grid 7/14/28/56 features')
        x2 = output[1]
        y2 = normalize_grid14(x2) if self.apply_norm else x2
        if self.capture:
            self.pre = x2.detach()
            self.post = y2.detach()
        if not self.apply_norm:
            return None
        values = list(output)
        values[1] = y2
        return tuple(values) if isinstance(output, tuple) else values


class NeighborPolicy:
    """P4's private per-fold RNG and exact 25% replacement protocol."""

    def __init__(self, mode, fold):
        self.mode = mode
        self.rng = random.Random(f'p4-neighbors/{cv.SEED}/{fold}')
        self.diagnostic = None
        self.last_replacements = 0
        self.force_drop = False

    def __call__(self, model, inputs):
        (x,) = inputs
        check(x.ndim == 4 and x.shape[1] == 3, 'Expected [B,3,H,W] input')
        if self.diagnostic is not None:
            check(not model.training, 'Diagnostic input override during training')
            if self.diagnostic == 'repeat':
                return (x[:, [1, 1, 1]],)
            check(self.diagnostic == 'real', f'Unknown diagnostic {self.diagnostic}')
            return inputs
        self.last_replacements = 0
        if model.training and self.mode in ('fusion3_stable_drop_norm14', 'fusion3_drop'):
            y = x
            for i in range(len(x)):
                drop = self.force_drop or self.rng.random() < P_DROP
                if drop:
                    if y is x:
                        y = x.clone()
                    indices = self.rng.choice(([1, 1, 1], [0, 1, 1], [1, 1, 2]))
                    y[i] = x[i, indices]
                    self.last_replacements += 1
            return (y,)
        return inputs


def adapt_model(model, mode, fold):
    input_mode = 'original' if mode == 'original_norm14' else 'fusion3'
    check(model.input_mode == input_mode, f'{mode} requires input_mode={input_mode}')
    if mode == 'fusion3_stable_drop_norm14':
        model.cross_slice_fusion = nn.ModuleList(
            p4.Fusion(layer, stable=True) for layer in model.cross_slice_fusion)
    freeze_dead_branches(model)
    model.slice_policy = None
    if input_mode == 'fusion3':
        policy = NeighborPolicy(mode, fold)
        model.slice_policy = policy
        model.register_forward_pre_hook(policy)
    hook = Norm14Hook(apply_norm=(mode != 'fusion3_drop'))
    model.norm14_hook = hook
    model.norm14_handle = model.backbone.register_forward_hook(hook)
    return model


def freeze_dead_branches(model):
    for name, param in model.named_parameters():
        if name.startswith(('backbone.conv.', 'decoder_3.x1_linear.', 'decoder_3.layer_lka_')):
            param.requires_grad_(False)


def training_components(s, f, mode, spec, index, init=None):
    """Use P2's exact seeding, augmentation, loader, optimizer, and scheduler order."""
    torch = s.torch
    cv.seed_runtime(s, cv.SEED)
    base_mode = 'original' if mode == 'original_norm14' else 'fusion3'
    model = adapt_model(f.load_model(base_mode), mode, spec['fold'])
    if init is not None:
        state = torch.load(init, map_location='cpu', weights_only=True)
        missing, unexpected = model.load_state_dict(state, strict=False)
        check(not unexpected and all(k.startswith('cross_slice_fusion.') for k in missing),
              f'shared_init mismatch: missing={missing}, unexpected={unexpected}')
        expected_missing = mode != 'original_norm14'
        check(bool(missing) == expected_missing, f'Unexpected shared_init omissions: {missing}')
    seed = spec['shuffle_seed']
    cv.seed_runtime(s, seed)
    augmentation = s.iaa.Affine(rotate=(-10, 10),
                                translate_percent={'x': (-.04, .04), 'y': (-.04, .04)}, seed=seed)
    dataset = s.train_data(base_mode, augmentation)
    shuffle = torch.Generator().manual_seed(seed)
    subset = torch.utils.data.Subset(dataset, [index[name] for name in spec['centers']])
    loader = torch.utils.data.DataLoader(subset, batch_size=1, shuffle=True,
                                         generator=shuffle, num_workers=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=16, eta_min=1e-5)
    return model, augmentation, shuffle, loader, optimizer, scheduler


def _prediction(model, f, images, truth, input_mode, arm):
    if input_mode == 'original':
        pred = f.predict(model, images, truth.shape[1:], 'original')
        return pred, []
    model.slice_policy.diagnostic = arm
    try:
        return p4.observe(model, f, images, truth, arm)
    finally:
        model.slice_policy.diagnostic = None


def final_validation(directory, model, mode, spec, volumes, s, f):
    input_mode = 'original' if mode == 'original_norm14' else 'fusion3'
    model.eval()
    patients, primary_rows = [], []
    for case, (images, truth) in volumes.items():
        arms = ('normal',) if input_mode == 'original' else ('real', 'repeat')
        masks, scores, attention = {}, {}, {}
        for arm in arms:
            pred, stats = _prediction(model, f, images, truth, input_mode, arm)
            check(pred.shape == truth.shape and pred.max() <= 8, f'{case} prediction shape/classes')
            pred = pred.astype(np.uint8, copy=False)
            masks[arm] = pred
            # Preserve the regular P2 scoring code and only substitute its predicted mask.
            _, (row,) = cv.evaluate(model, mode, 16, spec, {case: (images, truth)}, s,
                                    SimpleNamespace(predict=lambda *_: pred, hd95=f.hd95))
            row['distant_rate'] = p4.distant_rate(truth, pred)
            scores[arm] = row
            attention[arm] = stats
        path = directory / f'{case}.npz'
        cv.write_atomic(path, lambda tmp: _save_mask_archive(tmp, masks))
        primary = 'normal' if input_mode == 'original' else 'real'
        paired = ({key: scores['real'][key] - scores['repeat'][key]
                   for key in p4.REPORT if scores['real'].get(key) is not None}
                  if input_mode == 'fusion3' else None)
        primary_rows.append(scores[primary])
        patients.append(dict(case=case, scores=scores, attention=attention,
                             real_minus_repeat=paired, npz_sha256=cv.digest(path)))
    cv.write_json(directory / 'diagnostics_epoch16.json',
                  dict(mode=mode, fold=spec['fold'], epoch=16,
                       primary='normal' if input_mode == 'original' else 'real', patients=patients))
    return float(np.mean([r['macro_dice'] for r in primary_rows])), primary_rows


def _save_mask_archive(path, masks):
    with path.open('wb') as stream:
        np.savez_compressed(stream, **masks)


def _rms(x):
    value = float(torch.sqrt(torch.mean(x.detach().double().square())).cpu())
    check(math.isfinite(value), 'non-finite activation RMS')
    return value


def _as_nchw(x, grid):
    if x.ndim == 3:
        return x.detach().reshape(x.shape[0], grid, grid, x.shape[-1]).permute(0, 3, 1, 2)
    return x.detach()


def activation_summary(x):
    x = x.detach().float().cpu().numpy()
    check(np.isfinite(x).all() and np.any(x), 'non-finite or all-zero activation')
    n, c, h, w = x.shape
    energy = np.einsum('nchw,nchw->c', x, x, dtype=np.float64, optimize=False)
    order = np.argsort(-energy, kind='stable')
    total = float(energy.sum())
    rest = order[5:]
    return dict(rms=float(np.sqrt(total / x.size)), max_abs=float(np.abs(x).max()),
                top5_ch_energy_frac=float(energy[order[:5]].sum() / total),
                non_top5_rms=float(np.sqrt(energy[rest].sum() / (n * h * w * len(rest)))))


def _mean_stats(rows):
    keys = tuple(rows[0])
    return {key: float(np.mean([row[key] for row in rows], dtype=np.float64)) for key in keys}


@torch.inference_mode()
def mechanism_case(model, mode, case, fold, volume, baseline_row, s, f, smoke=False):
    """Collect 24 stratified encoder samples and five cached-decoder interventions."""
    images, truth = volume(case)
    sample_rows = mech.sample(fold, case, truth)
    chosen = [row['slice_idx'] for row in sample_rows]
    hook = model.norm14_hook
    hook.capture = True
    traces, block_values, up_ratios, residuals = {}, defaultdict(list), [], []
    lka_ratios = {1: [], 2: []}
    handles = []
    backbone = model.backbone.backbone

    def block_hook(index):
        def capture(_, __, output):
            block_values[index].append(_as_nchw(output, 14).cpu())
        return capture

    for i, block in enumerate(backbone.stages[2].blocks):
        handles.append(block.register_forward_hook(block_hook(i)))

    def fusion14(layer, args, output):
        if isinstance(layer, p4.Fusion):
            center = args[0][:, 1]
            residuals.append((_rms(output - center), _rms(center)))
        else:
            center = args[0][:, 1]
            residuals.append((_rms(output - center), _rms(center)))

    if getattr(model, 'cross_slice_fusion', None):
        handles.append(model.cross_slice_fusion[1].register_forward_hook(
            lambda m, a, y: fusion14(m, a, y)))

    def up_capture(_, __, output):
        up_ratios.append(_as_nchw(output, 14).detach().cpu())

    def skip_capture(_, args):
        traces.setdefault('skip14', []).append(args[1].detach().permute(0, 3, 1, 2).cpu())

    handles.append(model.decoder_2.x1_linear.register_forward_hook(up_capture))
    handles.append(model.decoder_2.register_forward_pre_hook(skip_capture))
    for i in (1, 2):
        layer = getattr(model.decoder_2, f'layer_lka_{i}')
        def lka_capture(_, args, output, index=i):
            lka_ratios[index].append((_rms(output - args[0]), _rms(args[0])))
        handles.append(layer.register_forward_hook(lka_capture))

    center_slice = (lambda t: t[1:2]) if model.input_mode == 'fusion3' else (lambda t: t)
    model.eval()
    try:
        with torch.inference_mode(), mech.observe(model, detailed=False) as trace:
            for z in chosen:
                trace.clear()
                model(mech.inputs(model, images, z))
                check(hook.pre is not None and hook.post is not None, 'norm14 capture missing')
                check(4 in block_values and torch.equal(hook.pre.cpu(), block_values[4][-1]),
                      'Grid14 export is not the untouched stages[2].blocks[4] output')
                traces.setdefault('pre14', []).append(center_slice(hook.pre.cpu()))
                traces.setdefault('post14', []).append(center_slice(hook.post.cpu()))
                maps = mech.features(trace)
                traces.setdefault('decoder_features', []).append(maps[1].detach().cpu())
        pre_stats = activation_summary(torch.cat(traces['pre14']))
        post = torch.cat(traces['post14'])
        block_stats = {f'stages2_block_{i}': activation_summary(
            torch.cat([center_slice(x) for x in vals])) for i, vals in block_values.items()}
        post_stats = activation_summary(post)
        balance = torch.cat(up_ratios)
        skip = torch.cat(traces['skip14'])
        ratio = mech.pos_rms(balance.numpy()) / (mech.pos_rms(skip.numpy()) + 1e-12)
        lka = [dict(layer=i, residual_ratio=float(np.mean([a for a, _ in vals]) /
                                                  (np.mean([b for _, b in vals]) + 1e-12)))
               for i, vals in lka_ratios.items()]
        residual_ratio = (float(np.mean([a for a, _ in residuals]) /
                                (np.mean([b for _, b in residuals]) + 1e-12)) if residuals else None)
        learned = []
        if mode == 'fusion3_stable_drop_norm14':
            for grid, layer in zip(GRIDS, model.cross_slice_fusion):
                learned.append(dict(grid=grid, logit_scale=float(layer.logit_scale.detach().cpu()),
                                    temperature=float(layer.temperature_scale().detach().cpu()),
                                    direction_bias=[float(x) for x in layer.direction_bias.detach().cpu()]))
    finally:
        hook.capture = False
        for handle in handles:
            handle.remove()

    # A single encoder pass is cached and reused for all interventions.
    bank, full = mech.encode_volume(model, images)
    normal_masks, normal_diffs = [], []
    for z, reference in enumerate(full):
        logits = mech.decode(model, mech.intervene(bank, {}, z, 'normal'))
        difference = (logits - reference).double()
        normal_diffs.append(torch.stack((difference.abs().mean(), difference.square().mean(),
                                         difference.abs().amax())))
        normal_masks.append(logits.argmax(1).to(torch.uint8))
    normal_diffs = torch.stack(normal_diffs)
    normal_max_error = float(normal_diffs[:, 2].max().cpu())
    check(normal_max_error <= 1e-4, f'cached normal vs model(x) max logit error {normal_max_error}')
    index = mech.zoom(np.arange(224), 512 / 224, order=0)
    normal = torch.cat(normal_masks).cpu().numpy()[:, index[:, None], index[None, :]]
    logits = dict(logits_l1_diff=float(normal_diffs[:, 0].mean().cpu()),
                  logits_l2_diff=float(torch.sqrt(normal_diffs[:, 1].mean()).cpu()),
                  logits_max_abs_diff=normal_max_error,
                  pred_change_rate_gt_fg=0.0, pred_change_rate_all=0.0)
    base = mech.Strict(truth).score(normal)
    _match_epoch16(base, baseline_row, case)
    means = {g: mech.channel_mean(bank, g) for g in (7, 14)}
    scorer = mech.Strict(truth)
    rows = []
    foreground = truth > 0
    for arm in MECHANISM_ARMS:
        if arm == 'normal':
            pred, diff = normal, logits
        else:
            decoded, values = mech.decode_volume(model, bank, means, arm, full)
            change = decoded != normal
            values['pred_change_rate_gt_fg'] = float(np.count_nonzero(change & foreground) / scorer.total)
            values['pred_change_rate_all'] = float(np.mean(change))
            pred, diff = decoded, values
        metric = scorer.score(pred)
        row = dict(case=case, mode=mode, condition=arm,
                   delta_dice_pp=(base['macro_dice'] - metric['macro_dice']) * 100,
                   delta_hd95_vox=metric['macro_hd95_vox'] - base['macro_hd95_vox'], **diff)
        rows.append(row)
    del bank, full
    torch.cuda.empty_cache()
    pre_tail = block_stats.get('stages2_block_4', pre_stats)
    return dict(case=case, sampled_slices=chosen, pre_ln_grid14=pre_stats,
                pre_ln_after_stage2=pre_tail, stages2_blocks=block_stats, post_ln_grid14=post_stats,
                grid14_res_center_rms_ratio=residual_ratio,
                decoder2_x1_expand_over_x2_pos_rms_p50=float(np.percentile(ratio, 50)),
                decoder2_layer_lka= lka, stable_fusion_params=learned,
                interventions=rows, logits_cache_normal_max_abs=normal_max_error)


def _match_epoch16(now, old, case):
    for key in ('macro_dice', *cv.DICE_COLUMNS, 'macro_hd95_vox'):
        a, b = now.get(key), old.get(key)
        if key == 'gallbladder_dice' and case == 'case0023':
            check(a is None and b is None, 'case0023 gallbladder must be absent')
        else:
            tol = .10 if key == 'macro_hd95_vox' else .0005
            check(a is not None and b is not None and abs(a - b) <= tol,
                  f'normal intervention replay mismatch {case}/{key}: {a} vs {b}')


def mechanism_unit(directory, model, mode, spec, volumes, s, f, smoke=False):
    scores, cases = {}, []
    selected = ([min(spec['val_cases'], key=lambda c: len(volumes[c][0]))] if smoke
                else list(spec['val_cases']))
    history = cv.read_json(directory / 'history.json')
    expected_rows = {r['case']: r for r in history[-1]['validation']}
    for case in selected:
        record = mechanism_case(model, mode, case, spec['fold'], lambda _: volumes[case],
                                expected_rows[case], s, f, smoke)
        cases.append(record)
        scores[case] = record['interventions']
    payload = dict(mode=mode, fold=spec['fold'], epoch=16, cases=cases,
                   training_stability=training_stability(history))
    cv.write_json(directory / 'mechanism_epoch16.json', payload)
    return payload


def training_stability(history):
    result = {}
    records = {row['epoch']: row for row in history}
    late_means = []
    for epoch in (12, 14, 16):
        record = records.get(epoch)
        values = [row['macro_dice'] for row in record['validation']
                  if row.get('macro_dice') is not None] if record else []
        ep_mean = float(np.mean(values)) if values else None
        if ep_mean is not None:
            late_means.append(ep_mean)
        result[f'val_dice_epoch_{epoch}_mean'] = ep_mean
        result[f'val_dice_epoch_{epoch}_sd'] = (float(np.std(values, ddof=1))
                                                if len(values) > 1 else None)
        result[f'val_dice_epoch_{epoch}_range'] = (float(max(values) - min(values))
                                                   if values else None)
    result['val_dice_ep12_14_16_mean'] = float(np.mean(late_means)) if late_means else None
    result['val_dice_ep12_14_16_sd'] = float(np.std(late_means, ddof=1)) if len(late_means) > 1 else None
    result['val_dice_ep12_14_16_range'] = (float(max(late_means) - min(late_means))
                                           if late_means else None)
    norms = [value for record in history for value in record.get('grad_norm_values', [])]
    result.update(grad_norm_samples=len(norms),
                  grad_norm_median=float(np.percentile(norms, 50)) if norms else None,
                  grad_norm_p99=float(np.percentile(norms, 99)) if norms else None,
                  grad_norm_max=float(max(norms)) if norms else None)
    return result


def _is_legacy_v1_config(saved, expected):
    if saved.get('norm14_script_sha256') != LEGACY_V1_SCRIPT_SHA256:
        return False
    return {k: v for k, v in saved.items() if k != 'norm14_script_sha256'} == {
        k: v for k, v in expected.items() if k != 'norm14_script_sha256'}


def _bind_or_accept_unit(directory, expected, mode):
    path = directory / 'UNIT_CONFIG.json'
    if mode in LEGACY_V1_COMPAT_MODES and path.is_file():
        saved = cv.read_json(path)
        if _is_legacy_v1_config(saved, expected):
            cv.log(f'{directory} 命中已核验 v1 配置 ({LEGACY_V1_SCRIPT_SHA256[:12]})，保留原训练指纹免重训')
            return saved
    cv.bind_config(directory, 'UNIT_CONFIG.json', expected)
    return expected


def train_unit(directory, config, spec, mode, data, groups, index, s, f, smoke=False):
    expected = cv.unit_config(spec, mode, PROTOCOL, config)
    with cv.runtime_lock(directory):
        if not smoke:
            expected = _bind_or_accept_unit(directory, expected, mode)
            if cv.is_complete(directory):
                completed(directory, expected, spec, mode)
                (directory / 'resume.pth').unlink(missing_ok=True)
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
        model, augmentation, shuffle, loader, optimizer, scheduler = training_components(
            s, f, mode, spec, index, None if state else data / 'shared_init.pth')
        if smoke:
            if model.slice_policy and mode in ('fusion3_drop', 'fusion3_stable_drop_norm14'):
                model.slice_policy.force_drop = True
            cv.train_epoch(model, optimizer, loader, f'smoke {mode}', config, steps=1)
            bn = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
            check(bool(bn) and all(not m.training for m in bn), 'BatchNorm must remain frozen')
            if model.slice_policy and mode in ('fusion3_drop', 'fusion3_stable_drop_norm14'):
                check(model.slice_policy.last_replacements > 0, f'{mode} neighbor drop did not fire')
            with __import__('tempfile').TemporaryDirectory() as tmp:
                _, rows = final_validation(Path(tmp), model, mode, spec, volumes, s, f)
                cv.write_json(Path(tmp) / 'history.json', [dict(epoch=16, validation=rows)])
                mechanism_unit(Path(tmp), model, mode, spec, volumes, s, f, smoke=True)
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
            cv.restore_rng(state['rng'], s, shuffle, augmentation)
            if model.slice_policy is not None:
                model.slice_policy.rng.setstate(state['neighbor_rng'])
            cv.log(f'Fold {spec["fold"]} {mode} 从 epoch {len(history)} 断点恢复'
                   + ('（训练已满 16 轮，直接补跑终轮机制复查）' if len(history) == cv.EPOCHS else ''))
            del state
        input_mode = 'original' if mode == 'original_norm14' else 'fusion3'
        predictor = SimpleNamespace(predict=lambda net, x, shape, _: f.predict(net, x, shape, input_mode),
                                    hd95=f.hd95)
        for epoch in range(len(history) + 1, cv.EPOCHS + 1):
            started = time.monotonic()
            lr = optimizer.param_groups[0]['lr']
            saved_clip = torch.nn.utils.clip_grad_norm_
            norm_values = []
            def capture_norm(*args, **kwargs):
                value = saved_clip(*args, **kwargs)
                norm_values.append(float(value.detach().double().cpu()))
                return value
            torch.nn.utils.clip_grad_norm_ = capture_norm
            try:
                metrics = cv.train_epoch(model, optimizer, loader, f'Fold {spec["fold"]} {mode} epoch {epoch}',
                                         config)
            finally:
                torch.nn.utils.clip_grad_norm_ = saved_clip
            metrics['grad_norm_values'] = norm_values
            scheduler.step()
            val_dice, rows = None, []
            if epoch == cv.EPOCHS:
                val_dice, rows = final_validation(directory, model, mode, spec, volumes, s, f)
            elif epoch in cv.EVAL_EPOCHS:
                val_dice, rows = cv.evaluate(model, mode, epoch, spec, volumes, s, predictor)
            record = dict(epoch=epoch, **metrics, lr=lr, next_lr=scheduler.get_last_lr()[0],
                          val_dice=val_dice, validation=rows)
            history.append(json.loads(json.dumps(record, allow_nan=False)))
            cv.write_atomic(resume, lambda tmp: torch.save(dict(
                unit=expected, epoch=epoch, model=model.state_dict(), optimizer=optimizer.state_dict(),
                scheduler=scheduler.state_dict(), history=history, rng=cv.rng_state(s, shuffle, augmentation),
                neighbor_rng=model.slice_policy.rng.getstate() if model.slice_policy is not None else None), tmp))
            cv.publish_history(directory, history, 0)
            cv.log(f'Fold {spec["fold"]} {mode} epoch {epoch} committed | Dice={val_dice} | '
                   f'{time.monotonic() - started:.1f}s')
        cv.save_weights(directory / 'last_epoch16_model.pth', model, torch)
        mechanism_unit(directory, model, mode, spec, volumes, s, f)
        completed(directory, expected, spec, mode)
        cv.write_atomic(directory / 'STATUS.txt', lambda tmp: tmp.write_text('COMPLETE\n', encoding='utf-8'))
        resume.unlink(missing_ok=True)


def completed(directory, expected, spec, mode):
    saved_unit = cv.read_json(directory / 'UNIT_CONFIG.json')
    matches = saved_unit == expected or (
        mode in LEGACY_V1_COMPAT_MODES and _is_legacy_v1_config(saved_unit, expected))
    check(matches, f'Unit mismatch: {directory}')
    history = cv.read_json(directory / 'history.json')
    cv.check_history(history, 16, spec, mode)
    rows = history[-1]['validation']
    check([r['case'] for r in rows] == spec['val_cases'], f'{directory} validation cases')
    check((directory / 'last_epoch16_model.pth').stat().st_size > 0, f'{directory} missing epoch 16 model')
    diag = cv.read_json(directory / 'diagnostics_epoch16.json')
    check(diag['mode'] == mode and diag['fold'] == spec['fold'] and diag['epoch'] == 16,
          f'{directory} diagnostic identity')
    mechanism = cv.read_json(directory / 'mechanism_epoch16.json')
    check(mechanism['mode'] == mode and mechanism['fold'] == spec['fold'], 'mechanism identity')
    for patient in diag['patients']:
        path = directory / f"{patient['case']}.npz"
        check(path.is_file() and cv.digest(path) == patient['npz_sha256'], f'Corrupt mask {path}')
    return rows, diag, mechanism


def _rows_from_unit(directory, spec, mode, config):
    expected = cv.unit_config(spec, mode, PROTOCOL, config)
    rows, diag, mechanism = completed(directory, expected, spec, mode)
    return rows, diag, mechanism


def _historical_p4(runs, protocol, cfg):
    path = runs / P4_DIR
    result = {}
    if not path.is_dir():
        return result
    run_cfg = path / 'run_config.json'
    if not run_cfg.is_file():
        return result
    expected_cfg = dict(**P2_CONFIG, p4_sha256=cv.digest(Path(p4.__file__)), seed=cv.SEED,
                        init_sha256=cv.INIT_SHA256, manifest_sha256=MANIFEST, neighbor_drop=p4.P_DROP,
                        eval_epochs=list(cv.EVAL_EPOCHS), hd_epochs=list(cv.HD_EPOCHS), primary_epoch=16)
    if cv.read_json(run_cfg) != expected_cfg:
        return result
    for mode in p4.MODES:
        folds = cv.FOLDS if mode == 'equal3' else (0,)
        all_rows = []
        for fold in folds:
            spec = protocol['folds'][fold]
            directory = path / f'fold_{fold}' / mode
            if not cv.is_complete(directory):
                continue
            expected = cv.unit_config(spec, mode, PROTOCOL, expected_cfg)
            rows, _ = p4.completed(directory, expected, spec, mode)
            all_rows.extend(rows)
        if all_rows:
            result[mode] = all_rows
    return result


def _mean(rows, key):
    values = [r[key] for r in rows if r.get(key) is not None and np.isfinite(r[key])]
    return float(np.mean(values)) if values else None


def _summarize_unit(rows, fold, mode):
    return dict(fold=fold, mode=mode, cases=len(rows), dice_mean=_mean(rows, 'macro_dice'),
                dice_pct=100 * _mean(rows, 'macro_dice') if rows else None,
                hd95_mean=_mean(rows, 'macro_hd95_vox'), distant_rate_mean=_mean(rows, 'distant_rate'))


def _mechanism_metrics(items):
    interventions = [row for case in items for row in case['interventions']]
    by_arm = defaultdict(list)
    for row in interventions:
        by_arm[row['condition']].append(row)
    result = {}
    for arm, rows in by_arm.items():
        result[arm] = dict(delta_dice_pp=_mean(rows, 'delta_dice_pp'),
                           delta_hd95_vox=_mean(rows, 'delta_hd95_vox'),
                           pred_change_rate_gt_fg=_mean(rows, 'pred_change_rate_gt_fg'),
                           logits_l1_diff=_mean(rows, 'logits_l1_diff'),
                           logits_max_abs_diff=max((r.get('logits_max_abs_diff', 0.) for r in rows), default=0.))
    result['pre_ln_stage2_block4_rms'] = _mean([c['pre_ln_after_stage2'] for c in items], 'rms')
    result['post_ln_rms'] = _mean([c['post_ln_grid14'] for c in items], 'rms')
    result['res_center_rms_ratio'] = float(np.mean([c['grid14_res_center_rms_ratio'] for c in items
                                                   if c['grid14_res_center_rms_ratio'] is not None])) if any(
        c['grid14_res_center_rms_ratio'] is not None for c in items) else None
    result['decoder2_x1_expand_over_x2_pos_rms_p50'] = _mean(items, 'decoder2_x1_expand_over_x2_pos_rms_p50')
    result['decoder2_layer_lka'] = [c['decoder2_layer_lka'] for c in items]
    result['stable_fusion_params'] = items[0]['stable_fusion_params'] if items else []
    return result


def _mechanism_csv_row(fold, mode, items):
    nested = _mechanism_metrics(items)
    row = dict(fold=fold, mode=mode)
    for key, value in nested.items():
        if isinstance(value, dict):
            for metric, number in value.items():
                if isinstance(number, (int, float)) or number is None:
                    row[f'{key}_{metric}'] = number
        elif isinstance(value, (int, float)) or value is None:
            row[key] = value
    return row


def _write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    def save(tmp):
        with tmp.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=keys, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(rows)
    cv.write_atomic(path, save)


def summarize(out, runs, protocol, config, baseline, p4_history):
    fold_rows, mechanism_rows, paired = [], [], []
    complete = {}
    for spec in protocol['folds']:
        for mode in MODES:
            directory = out / f"fold_{spec['fold']}" / mode
            if not cv.is_complete(directory):
                continue
            rows, diag, mechanism = _rows_from_unit(directory, spec, mode, config)
            complete[spec['fold'], mode] = rows
            fold_rows.append(_summarize_unit(rows, spec['fold'], mode))
            mechanism_rows.append(_mechanism_csv_row(spec['fold'], mode, mechanism['cases']) |
                                  mechanism.get('training_stability', {}))
            for row in rows:
                paired.append(dict(fold=spec['fold'], case=row['case'], mode=mode,
                                   macro_dice=row['macro_dice'], macro_dice_pct=100 * row['macro_dice'],
                                   macro_hd95_vox=row['macro_hd95_vox'], distant_rate=row['distant_rate']))
    for mode in cv.MODES:
        fold_rows.extend(_summarize_unit([r for r in baseline[mode] if r['fold'] == i], i,
                                         f'p2_{mode}') for i in cv.FOLDS)
    for mode, rows in p4_history.items():
        for fold in sorted({r['fold'] for r in rows}):
            fold_rows.append(_summarize_unit([r for r in rows if r['fold'] == fold], fold,
                                             f'p4_{mode}'))
    if 'fusion3_stable_drop' not in p4_history:
        fold_rows.append(dict(fold=0, mode='p4_fusion3_stable_drop_known', cases=6,
                              dice_mean=OLD_F0['dice'], dice_pct=100 * OLD_F0['dice'],
                              hd95_mean=OLD_F0['hd95'], distant_rate_mean=OLD_F0['distant']))
        mechanism_rows.append(dict(fold=0, mode='p4_fusion3_stable_drop_known',
                                   grid14_skip_shift_delta_dice_pp=OLD_F0['grid14_skip_shift_pp'],
                                   res_center_rms_ratio=OLD_F0['res_center'],
                                   pre_ln_stage2_block4_rms=OLD_F0['pre_ln_rms']))
    _write_csv(out / 'fold_summary.csv', fold_rows)
    _write_csv(out / 'mechanism_summary.csv', mechanism_rows)

    current = {mode: rows for (fold, mode), rows in complete.items() if fold == 0}
    reference_modes = {'p2_original': [r for r in baseline['original'] if r['fold'] == 0],
                       'p2_fusion3': [r for r in baseline['fusion3'] if r['fold'] == 0]}
    if 'equal3' in p4_history:
        reference_modes['p4_equal3'] = p4_history['equal3']
    old = [r for r in p4_history.get('fusion3_stable_drop', []) if r['fold'] == 0]
    for mode, rows in current.items():
        refs = dict(reference_modes)
        for historical_mode, historical_rows in p4_history.items():
            fold_zero = [r for r in historical_rows if r['fold'] == 0]
            if fold_zero:
                refs[f'p4_{historical_mode}'] = fold_zero
        by_case = {r['case']: r for r in rows}
        for ref_name, ref_rows in refs.items():
            ref_map = {r['case']: r for r in ref_rows}
            for case in sorted(by_case.keys() & ref_map.keys()):
                a, b = by_case[case], ref_map[case]
                paired.append(dict(fold=0, case=case, mode=mode, reference=ref_name,
                                   candidate_dice=a['macro_dice'], reference_dice=b['macro_dice'],
                                   delta_dice_pp=(a['macro_dice'] - b['macro_dice']) * 100,
                                   candidate_hd95_vox=a['macro_hd95_vox'], reference_hd95_vox=b['macro_hd95_vox'],
                                   delta_hd95_vox=a['macro_hd95_vox'] - b['macro_hd95_vox'],
                                   candidate_distant_rate=a.get('distant_rate'),
                                   reference_distant_rate=b.get('distant_rate'),
                                   delta_distant_pp=(
                                       (a['distant_rate'] - b['distant_rate']) * 100
                                       if a.get('distant_rate') is not None and b.get('distant_rate') is not None
                                       else None),
                                   winner=('candidate' if a['macro_dice'] > b['macro_dice'] else
                                           'reference' if a['macro_dice'] < b['macro_dice'] else 'tie')))
    _write_csv(out / 'paired_cases.csv', paired)
    branch = branch_decision(out, current, p4_history)
    cv.write_json(out / 'branch_decision.json', branch)
    decision3 = decision_threefold(complete, baseline, p4_history)
    if decision3 is not None:
        cv.write_json(out / 'decision_3fold.json', decision3)
    return fold_rows, mechanism_rows, paired, branch, decision3


def branch_decision(out, current, p4_history):
    rows = current.get(DEFAULT_MODE)
    mechanism_file = out / 'fold_0' / DEFAULT_MODE / 'mechanism_epoch16.json'
    if not rows or not mechanism_file.is_file():
        return dict(branch='PENDING_FOLD0_JOINT', fold=0,
                    message='完成 Fold 0 的 fusion3_stable_drop_norm14 后生成分流判定。')
    data = cv.read_json(mechanism_file)
    stats = _mechanism_metrics(data['cases'])
    skip = stats.get('grid14_skip_shift', {})
    normal = _mean(rows, 'macro_dice')
    old_rows = [r for r in p4_history.get('fusion3_stable_drop', []) if r['fold'] == 0]
    old_dice = _mean(old_rows, 'macro_dice') if old_rows else OLD_F0['dice']
    old_hd = _mean(old_rows, 'macro_hd95_vox') if old_rows else OLD_F0['hd95']
    old_dist = _mean(old_rows, 'distant_rate') if old_rows else OLD_F0['distant']
    new_hd = _mean(rows, 'macro_hd95_vox')
    new_dist = _mean(rows, 'distant_rate')
    pre = stats.get('pre_ln_stage2_block4_rms')
    res = stats.get('res_center_rms_ratio')
    skip_effect = skip.get('delta_dice_pp')
    change = skip.get('pred_change_rate_gt_fg')
    recovered = bool(skip_effect is not None and skip_effect >= 5 and change is not None and change >= .10
                     and res is not None and res >= .05)
    performance = bool(normal is not None and old_dice is not None and (normal - old_dice) * 100 >= .50
                       and ((new_hd is not None and old_hd is not None and new_hd <= old_hd - 1.0)
                            or (new_dist is not None and old_dist is not None
                                and (new_dist - old_dist) * 100 <= -.10)))
    if recovered and performance:
        branch = 'BRANCH_1_MECHANISM_AND_PERF_RECOVERED'
        action = '继续补齐 original_norm14、fusion3_norm14、fusion3_drop。'
    elif recovered:
        branch = 'BRANCH_2_MECHANISM_RECOVERED_PERF_FLAT'
        action = '优先单跑 fusion3_drop，验证原版融合加邻层丢弃。'
    elif pre is not None and pre >= 1e4 and (skip_effect is None or skip_effect < 1):
        branch = 'BRANCH_3_PRE_LN_STILL_EXPLODING_COLLAPSED'
        action = '出口 LN 无法阻止主干内部塌缩；转向 grad_clip 或 Stage 2 内部稳压。'
    else:
        branch = 'BRANCH_4_NO_RECOVERY_NO_GAIN'
        action = '暂缓联合方案，优先验证 fusion3_drop 并摸底第二随机种子方差。'
    return dict(branch=branch, fold=0, action=action,
                criteria=dict(grid14_skip_shift_delta_dice_pp=skip_effect,
                              grid14_skip_shift_pred_change_rate_gt_fg=change,
                              grid14_res_center_rms_ratio=res, pre_ln_stage2_block4_rms=pre,
                              dice_vs_old_pp=(normal - old_dice) * 100 if normal is not None and old_dice is not None else None,
                              hd95_vs_old_delta=new_hd - old_hd if new_hd is not None and old_hd is not None else None,
                              distant_vs_old_delta_pp=(new_dist - old_dist) * 100
                              if new_dist is not None and old_dist is not None else None),
                historical=dict(old_fusion3_stable_drop_dice=old_dice, old_hd95=old_hd,
                                old_distant_rate=old_dist, known_old_grid14_skip_shift_pp=OLD_F0['grid14_skip_shift_pp'],
                                known_old_res_center=OLD_F0['res_center'], known_old_pre_ln_rms=OLD_F0['pre_ln_rms'],
                                p2_f0=P2_F0))


def decision_threefold(complete, baseline, p4_history):
    modes = [mode for mode in MODES if all((fold, mode) in complete for fold in cv.FOLDS)]
    if not modes:
        return None
    equal = p4_history.get('equal3')
    if equal is None or len(equal) != 18:
        return None
    ref = {}
    for mode in ('original', 'fusion3'):
        ref.update({r['case']: r for r in baseline[mode]})
    ref.update({r['case']: r for r in equal})
    output = {}
    for mode in modes:
        candidate = [r for fold in cv.FOLDS for r in complete[fold, mode]]
        by_case = {r['case']: r for r in candidate}
        if len(by_case) != 18 or set(by_case) != set(ref):
            continue
        # Baseline is the per-case maximum across original, fusion3, and equal3.
        refs = {}
        for case in by_case:
            options = [r for group in (baseline['original'], baseline['fusion3'], equal)
                       for r in group if r['case'] == case]
            refs[case] = max(options, key=lambda r: r['macro_dice'])
        deltas = [(by_case[c]['macro_dice'] - refs[c]['macro_dice']) * 100 for c in sorted(by_case)]
        folds = [r['fold'] for r in candidate]
        fold_delta = {fold: float(np.mean([d for d, r in zip(deltas, sorted(candidate, key=lambda x: x['case']))
                                           if r['fold'] == fold])) for fold in cv.FOLDS}
        wins = sum(d > 0 for d in deltas)
        delta_hd = float(np.mean([by_case[c]['macro_hd95_vox'] - refs[c]['macro_hd95_vox']
                                  for c in by_case]))
        organ_delta = {}
        for organ in ('left_kidney', 'right_kidney'):
            key = f'{organ}_dice'
            organ_delta[key] = float(np.mean([by_case[c][key] - refs[c][key] for c in by_case
                                             if by_case[c].get(key) is not None and refs[c].get(key) is not None]) * 100)
        passed = (float(np.mean(deltas)) >= .50 and sum(x > 0 for x in fold_delta.values()) >= 2
                  and wins >= 11 and delta_hd <= 1.0
                  and min(organ_delta.values(), default=-99) >= -.50)
        output[mode] = dict(candidate_cases=18, reference='per_case_max(original, fusion3, equal3)',
                            delta_dice_pp_mean=float(np.mean(deltas)), fold_delta_pp=fold_delta,
                            positive_folds=sum(x > 0 for x in fold_delta.values()), wins=wins,
                            delta_hd95_vox=delta_hd, kidney_delta_pp=organ_delta, passes=bool(passed))
    return dict(criteria=dict(mean_delta_pp_min=.50, positive_folds_min=2, wins_min=11,
                              delta_hd95_vox_max=1.0, each_kidney_delta_pp_min=-.50), results=output)


def smoke_test(data, groups, protocol, index, identity, config, s, f):
    spec = protocol['folds'][0]
    totals, trainables, models = {}, {}, {}
    for mode in MODES:
        model, aug, shuffle, loader, optimizer, scheduler = training_components(
            s, f, mode, spec, index, data / 'shared_init.pth')
        totals[mode] = sum(p.numel() for p in model.parameters())
        trainables[mode] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        models[mode] = (model, aug, shuffle, loader, optimizer, scheduler)
    expected_counts = {}
    expected_trainables = {}
    for base_mode in ('original', 'fusion3'):
        base = f.load_model(base_mode)
        freeze_dead_branches(base)
        expected_counts[base_mode] = sum(p.numel() for p in base.parameters())
        expected_trainables[base_mode] = sum(p.numel() for p in base.parameters() if p.requires_grad)
        del base
        torch.cuda.empty_cache()
    check(totals['original_norm14'] == expected_counts['original']
          and totals['fusion3_norm14'] == expected_counts['fusion3']
          and totals['fusion3_drop'] == expected_counts['fusion3']
          and totals['fusion3_stable_drop_norm14'] == expected_counts['fusion3'] + 16,
          f'Unexpected parameter totals: {totals}, expected={expected_counts}')
    check(trainables['original_norm14'] == expected_trainables['original']
          and trainables['fusion3_norm14'] == expected_trainables['fusion3']
          and trainables['fusion3_drop'] == expected_trainables['fusion3']
          and trainables['fusion3_stable_drop_norm14'] == expected_trainables['fusion3'] + 16,
          f'Unexpected trainable totals: {trainables}, expected={expected_trainables}')
    check(totals['original_norm14'] > 0 and totals['fusion3_norm14'] == totals['fusion3_drop']
          and totals['fusion3_stable_drop_norm14'] == totals['fusion3_norm14'] + 16,
          f'Unexpected parameter totals: {totals}')
    model = models['fusion3_stable_drop_norm14'][0]
    model.eval()
    x = torch.randn(3, 3, 224, 224, device='cuda')
    stage3 = []
    stage3_inputs = []
    handle = model.backbone.backbone.stages[3].register_forward_hook(
        lambda _, __, output: stage3.append(output.detach().clone()))
    handle_pre = model.backbone.backbone.stages[3].register_forward_pre_hook(
        lambda _, args: stage3_inputs.append(args[0].detach().clone()))
    hook = model.norm14_hook
    hook.capture = True
    raw_handle = model.norm14_handle
    raw_handle.remove()
    with torch.inference_mode():
        raw = model.backbone(x)
    handle.remove()
    handle_pre.remove()
    raw_stage3 = stage3[-1]
    raw_stage3_input = stage3_inputs[-1]
    stage3.clear()
    stage3_inputs.clear()
    stage_handle = model.backbone.backbone.stages[3].register_forward_hook(
        lambda _, __, output: stage3.append(output.detach().clone()))
    stage_handle_pre = model.backbone.backbone.stages[3].register_forward_pre_hook(
        lambda _, args: stage3_inputs.append(args[0].detach().clone()))
    model.norm14_handle = model.backbone.register_forward_hook(hook)
    with torch.inference_mode():
        normalized = model.backbone(x)
    stage_handle.remove()
    stage_handle_pre.remove()
    check(torch.equal(raw_stage3, stage3[-1]), 'Grid14 hook changed stages[2] -> stages[3] computation')
    check(torch.equal(raw_stage3_input, stage3_inputs[-1]), 'Grid14 hook changed stages[3] input')
    for idx in (0, 2, 3):
        check(torch.equal(raw[idx], normalized[idx]), f'Grid {GRIDS[idx]} changed')
    check(torch.equal(normalized[1], normalize_grid14(hook.pre)), 'Hook output differs from output_enc_2 LN')
    y = normalized[1].permute(0, 2, 3, 1)
    check(float(y.mean(-1).abs().max()) < 1e-4 and
          float((y.var(-1, unbiased=False) - 1).abs().max()) < 2e-4,
          'Grid14 output is not normalized per position')
    changed = x.clone()
    changed[2].add_(1.0)
    with torch.inference_mode():
        model.backbone(x)
        first = hook.post.clone()
        model.backbone(changed)
        second = hook.post.clone()
    check(torch.equal(first[:2], second[:2]), 'Grid14 normalization mixed slice samples')
    hook.capture = False
    # Verify fusion3_drop does NOT normalize Grid 14 and original_norm14 has no slice_policy.
    check(models['original_norm14'][0].slice_policy is None, 'original_norm14 must not attach slice_policy')
    drop_model = models['fusion3_drop'][0]
    drop_model.eval()
    check(not drop_model.norm14_hook.apply_norm, 'fusion3_drop must not apply norm14')
    drop_model.norm14_hook.capture = True
    with torch.inference_mode():
        drop_out = drop_model.backbone(x)
    drop_model.norm14_hook.capture = False
    check(torch.equal(drop_out[1], drop_model.norm14_hook.pre),
          'fusion3_drop unexpectedly modified Grid 14 features')

    # One optimizer step per mode is four total GPU steps. Force the two drop policies to fire.
    for mode in MODES:
        model, aug, shuffle, loader, optimizer, scheduler = models[mode]
        if mode in ('fusion3_drop', 'fusion3_stable_drop_norm14'):
            model.slice_policy.force_drop = True
        cv.train_epoch(model, optimizer, loader, f'smoke {mode}', config, steps=1)
        if model.slice_policy and mode in ('fusion3_drop', 'fusion3_stable_drop_norm14'):
            check(model.slice_policy.last_replacements > 0, f'{mode} replacement path not exercised')
        check(all(not m.training for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)),
              f'{mode}: BatchNorm not frozen')
        model.eval()
        image = torch.randn(1, 1 if mode == 'original_norm14' else 3, 224, 224, device='cuda')
        with torch.inference_mode():
            check(torch.isfinite(model(image)).all().item(), f'{mode} forward is not finite')
        if model.slice_policy:
            model.slice_policy.force_drop = False
    case = min(spec['val_cases'], key=lambda c: len(groups[c]))
    volume = cv.validation_volume(data, case, groups[case], identity, s, f)
    smoke_model = models[DEFAULT_MODE][0]
    with __import__('tempfile').TemporaryDirectory() as tmp:
        one_spec = dict(spec, val_cases=[case])
        final_validation(Path(tmp), smoke_model, DEFAULT_MODE, one_spec, {case: volume}, s, f)
        cv.write_json(Path(tmp) / 'history.json', [dict(epoch=16, validation=cv.read_json(
            Path(tmp) / 'diagnostics_epoch16.json')['patients'][0]['scores']['real'] and
            [cv.read_json(Path(tmp) / 'diagnostics_epoch16.json')['patients'][0]['scores']['real']])])
        mechanism_unit(Path(tmp), smoke_model, DEFAULT_MODE, one_spec, {case: volume}, s, f, smoke=True)
        mechanism = cv.read_json(Path(tmp) / 'mechanism_epoch16.json')
        check(mechanism['cases'][0]['logits_cache_normal_max_abs'] <= 1e-4 and all(
            math.isfinite(row['delta_dice_pp']) and math.isfinite(row['delta_hd95_vox'])
            for row in mechanism['cases'][0]['interventions']), 'Smoke mechanism values are not finite')
    cv.log(f'GPU smoke passed: counts={totals}; four optimizer steps and one-case mechanism completed.')


def setup_runtime(data, code):
    os.environ.update(LKA_COLAB_DATA=str(data), CUBLAS_WORKSPACE_CONFIG=':4096:8')
    sys.path.insert(0, str(code))
    import run_stage2 as s
    import followup as f
    check(tuple(s.NAMES[1:]) == cv.ORGANS and
          s.LISTS.resolve() == code / 'official/2D/lists/lists_Synapse', 'P2 labels/list path mismatch')
    check(torch.cuda.is_available(), '请在 Colab 选择 GPU 运行时。')
    torch.cuda.set_device(0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    return s, f


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--code', required=True, type=Path)
    parser.add_argument('--runs', required=True, type=Path)
    parser.add_argument('--fold', choices=('0', '1', '2', 'all'), default='0')
    parser.add_argument('--mode', choices=(*MODES, 'all'), default=DEFAULT_MODE)
    parser.add_argument('--smoke-test', action='store_true')
    parser.add_argument('--summary-only', action='store_true')
    args = parser.parse_args()
    data, code, runs = (p.expanduser().resolve() for p in (args.data, args.code, args.runs))
    source = runs / P2_DIR
    out = runs / OUTPUT
    check(not out.is_symlink() and source.resolve() != out.resolve()
          and all(x not in runs.parts for x in (OUTPUT, P2_DIR, P4_DIR)), 'Use the isolated P4 output path')
    check(cv.digest(Path(cv.__file__)) == P2_CONFIG['trainer_sha256'], 'P2 trainer SHA mismatch')
    check(cv.digest(code / 'official/2D/networks/MaxViT_deform_LKA.py') == BACKBONE,
          'MaxViT backbone SHA mismatch')
    check(cv.digest(code / 'official/2D/networks/merit_lib/networks.py') == MERIT_NETWORKS
          and cv.digest(code / 'official/2D/networks/merit_lib/maxxvit_4out.py') == MAXXVIT_4OUT,
          'MaxViT feature-export code SHA mismatch')
    ref = source / 'cv_folds_protocol.json'
    check(cv.digest(ref) == PROTOCOL and cv.digest(data / 'p2_bundle_manifest.json') == MANIFEST,
          'P2 protocol or bundle manifest mismatch')
    names, groups, identity = cv.verify_bundle(data, code)
    manifest = cv.read_json(data / 'p2_bundle_manifest.json')
    for name in names:
        member = f'train_npz/{name}.npz'
        check(cv.digest(data / member) == manifest['file_sha256'][member],
              f'P2 slice checksum mismatch: {name}')
    protocol = cv.read_json(ref)
    check(protocol['bundle_manifest_sha256'] == identity, 'P2 protocol/bundle identity mismatch')
    p2_baseline = p4.historical(source, protocol)
    s, f = setup_runtime(data, code)
    if args.smoke_test:
        smoke_test(data, groups, protocol, {name: i for i, name in enumerate(names)}, identity,
                   dict(loss='present_div8', grad_accum_steps=1, grad_clip=None), s, f)
        return
    p4_history = _historical_p4(runs, protocol, {})
    distant_file = runs / 'p4_stage1_ceiling_v1' / 'patients.csv'
    distant_source = ('p4_stage1_ceiling_v1/patients.csv' if distant_file.is_file()
                      else 'p2_distant_rates.json')
    config = dict(**P2_CONFIG, p4_sha256=cv.digest(Path(p4.__file__)),
                  norm14_script_sha256=cv.digest(Path(__file__)), seed=cv.SEED,
                  init_sha256=cv.INIT_SHA256, manifest_sha256=identity,
                  neighbor_drop=P_DROP, modes=list(MODES), eval_epochs=list(cv.EVAL_EPOCHS),
                  hd_epochs=list(cv.HD_EPOCHS), primary_epoch=16, output_dir=OUTPUT,
                  distant_source=distant_source)
    out.mkdir(parents=True, exist_ok=True)
    with cv.runtime_lock(out):
        existing_cfg = out / 'run_config.json'
        if existing_cfg.is_file():
            saved_cfg = cv.read_json(existing_cfg)
            if _is_legacy_v1_config(saved_cfg, config):
                cv.log(f'Upgrading {existing_cfg} from verified v1 ({LEGACY_V1_SCRIPT_SHA256[:12]}) '
                       f'to fixed script ({config["norm14_script_sha256"][:12]})')
                cv.write_json(out / 'v1_upgrade_audit.json',
                              dict(previous_script_sha256=LEGACY_V1_SCRIPT_SHA256,
                                   upgraded_script_sha256=config['norm14_script_sha256'],
                                   compat_modes=list(LEGACY_V1_COMPAT_MODES)))
                cv.write_json(existing_cfg, config)
    cv.configure_output(out, config, ref)
    with cv.runtime_lock(out):
        actual_distant_source = p4.supplement(source, out, p2_baseline, (data, groups, s, f))
        check(actual_distant_source == distant_source, 'Historical distant-FP source changed')
        protocol_copy = out / 'cv_folds_protocol.json'
        if not protocol_copy.exists():
            cv.write_atomic(protocol_copy, lambda tmp: tmp.write_bytes(ref.read_bytes()))
        check(cv.digest(protocol_copy) == PROTOCOL, 'Output protocol copy mismatch')
    protocol = cv.get_protocol(out, data, groups, identity)
    check(cv.digest(out / 'cv_folds_protocol.json') == PROTOCOL, 'P2 protocol changed')
    if args.summary_only:
        with cv.runtime_lock(out):
            summarize(out, runs, protocol, config, p2_baseline, p4_history)
        return
    folds = cv.FOLDS if args.fold == 'all' else (int(args.fold),)
    modes = MODES if args.mode == 'all' else (args.mode,)
    for fold in folds:
        for mode in modes:
            spec = protocol['folds'][fold]
            train_unit(out / f'fold_{fold}' / mode, config, spec, mode, data, groups,
                       {name: i for i, name in enumerate(names)}, s, f)
            torch.cuda.empty_cache()
            with cv.runtime_lock(out):
                summarize(out, runs, protocol, config, p2_baseline, p4_history)


if __name__ == '__main__':
    main()
