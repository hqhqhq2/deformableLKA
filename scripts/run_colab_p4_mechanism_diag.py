#!/usr/bin/env python3
"""P4 P0 · frozen epoch-16 mechanisms and decision gate 1 (P2 validation cases only)."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
from itertools import combinations
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
import time

os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import numpy as np
from scipy.ndimage import binary_erosion, find_objects, generate_binary_structure, zoom
from scipy.spatial import cKDTree
from scipy.stats import pearsonr, spearmanr
import torch
from torch.nn import functional as F

import run_colab_3fold_cv as cv
import run_colab_p4_fusion_ablation as p4
from run_colab_p4_fusion_ablation import GRIDS, MANIFEST, PROTOCOL, check

SEED = 20261216
P4_SHA = 'ab5737228f6de452aa8b1676be47efc9815387c92061bdaedfd29d95390a7f96'
P2_DIR, P4_DIR = 'p2_3fold_present_dice_2026', 'p4_fusion_ablation_2026'
OUTPUT = 'p4_mechanism_diag_v1'
INIT = 'init_f0_original'
MODELS = {f'p2_f{fold}_{m}': (fold, m) for m in cv.MODES for fold in cv.FOLDS}
MODELS.update({f'p4_f0_{m}': (0, m) for m in p4.MODES})
COUNTER = ('p2_f1_fusion3', 'p2_f2_fusion3')
DECISIVE = ('p2_f0_fusion3', *COUNTER, 'p4_f0_equal3', 'p4_f0_fusion3_stable_drop', 'p2_f0_original')
SETS = {'decisive_6': DECISIVE, 'all_10': tuple(MODELS), 'skip': ()}
SMOKE = ('p2_f0_original', 'p2_f0_fusion3', 'p4_f0_fusion3_stable_drop')
G7 = ('grid7_zero', 'grid7_mean', 'grid7_shift')
RES = ('grid14_res_zero', 'grid14_res_shift')
SKIP = ('grid14_skip_zero', 'grid14_skip_mean', 'grid14_skip_shift')
BLOCKS = tuple(f'stages[2].blocks[{i}]' for i in range(5))
POINTS = ('stages[0]', 'stages[1]', *BLOCKS, 'stages[3]', 'norm')
CENTERS = dict(zip(GRIDS, ('norm', BLOCKS[-1], 'stages[1]', 'stages[0]')))
CHANNELS = dict(zip(GRIDS, (768, 384, 192, 96)))
A_TABLES = ('encoder_activations', 'fusion_residuals', 'skip_balance',
            'grad_and_attention', 'learned_fusion_params')
B_METRICS = (*p4.REPORT, 'delta_dice_pp', 'delta_hd95_vox', 'delta_distant_pp', 'delta_absent_pp',
             'logits_l1_diff', 'logits_l2_diff', 'logits_max_abs_diff',
             'pred_change_rate_all', 'pred_change_rate_gt_fg')
GRAD_NOTE = '梯度仅反映第 16 轮终点权重，不能直接证明训练早期是否被压制。'


def fingerprint(obj):
    raw = json.dumps(obj, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()
    return hashlib.sha256(raw).hexdigest()


def save_record(path, key, payload):
    body = dict(key=key, payload=payload)
    cv.write_json(path, dict(**body, sha256=fingerprint(body)))


def read_record(path, key):
    body = cv.read_json(path)
    sha = body.pop('sha256')
    check(body['key'] == key and sha == fingerprint(body), f'断点来源或内容不符 {path}')
    return body['payload']


def history(runs):
    """The P4 reader pins both P2 HISTORY_DIGEST values and validates patient identities."""
    source, ablation = runs / P2_DIR, runs / P4_DIR
    ref = source / 'cv_folds_protocol.json'
    check(cv.digest(ref) == cv.digest(ablation / ref.name) == PROTOCOL, 'P2/P4 protocol SHA-256')
    protocol = cv.read_json(ref)
    check(protocol['bundle_manifest_sha256'] == MANIFEST, 'Protocol manifest')
    p2 = p4.historical(source, protocol)
    cfg = dict(**p4.P2_CONFIG, p4_sha256=P4_SHA, seed=cv.SEED, init_sha256=cv.INIT_SHA256,
               manifest_sha256=MANIFEST, neighbor_drop=p4.P_DROP, eval_epochs=list(cv.EVAL_EPOCHS),
               hd_epochs=list(cv.HD_EPOCHS), primary_epoch=16)
    check(cv.read_json(ablation / 'run_config.json') == cfg, 'P4 run_config mismatch')
    # P2 did not save this metric. With no verified Stage 1 table, replay normal in Part B.
    if (runs / 'p4_stage1_ceiling_v1/patients.csv').is_file():
        p4.supplement(source, None, p2)
    histories, paths = {}, {}
    for mid, (fold, mode) in MODELS.items():
        spec = protocol['folds'][fold]
        unit = (source if mode in cv.MODES else ablation) / f'fold_{fold}' / mode
        check(cv.is_complete(unit), f'Incomplete {unit}')
        if mode in cv.MODES:
            rows = [r for r in p2[mode] if r['fold'] == fold]
        else:
            expected = cv.unit_config(spec, mode, PROTOCOL, cfg)
            rows = p4.read_final(unit, expected, spec, mode)
            diag = cv.read_json(unit / 'diagnostics_epoch16.json')
            arm = 'repeat' if mode == 'repeat_trained' else 'real'
            check((diag['primary'], diag['mode'], diag['fold'], diag['epoch']) == (arm, mode, fold, 16)
                  and [p['scores'][arm] for p in diag['patients']] == rows, f'P4 primary {mid}')
            check(all(math.isfinite(r['distant_rate']) for r in rows), mid)
        check([r['case'] for r in rows] == spec['val_cases'] and len(rows) == 6, mid)
        histories[mid] = {r['case']: {k: r.get(k) for k in p4.REPORT} for r in rows}
        paths[mid] = unit / 'last_epoch16_model.pth'
        check(paths[mid].stat().st_size > 0, f'Empty checkpoint {mid}')
    return histories, paths


def stage_weights(paths, work):
    """Read each Drive checkpoint once. The private copy is used for strict loads and both parts."""
    hashes = {}
    for mid, path in paths.items():
        local = work / (mid + '.pth')
        digest = hashlib.sha256()
        with path.open('rb') as src, local.open('wb') as dst:
            for block in iter(lambda: src.read(8 << 20), b''):
                digest.update(block)
                dst.write(block)
        check(local.stat().st_size == path.stat().st_size, mid)
        hashes[mid], paths[mid] = digest.hexdigest(), local
        cv.log(f'{mid} COMPLETE · SHA-256 {hashes[mid]}')
    return hashes


def frozen(model):
    bn = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    check(not model.training and bn and all(not m.training for m in bn), 'BatchNorm must stay in eval')


def load_model(mid, path, f):
    fold, mode = MODELS[mid] if mid != INIT else (0, 'original')
    model = f.load_model('original' if mode == 'original' else 'fusion3')
    if mode in p4.MODES:
        model = p4.adapt(model, mode, fold)
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
    model.eval()
    frozen(model)
    if mode == 'repeat_trained':
        x = torch.arange(3, device='cuda').view(1, 3, 1, 1)
        policy = model.slice_policy
        check(isinstance(policy, p4.SlicePolicy) and policy.diagnostic is None
              and policy in model._forward_pre_hooks.values()
              and torch.equal(policy(model, (x,))[0], x[:, [1, 1, 1]]), 'repeat_trained default input')
    return model


def prepare(data, code):
    check(torch.cuda.is_available(), '请在 Colab 选择 GPU')
    check(cv.digest(data / 'p2_bundle_manifest.json') == MANIFEST, 'Bundle SHA-256')
    names, groups, _ = cv.verify_bundle(data, code)  # includes shared_init size and INIT_SHA256
    files = cv.read_json(data / 'p2_bundle_manifest.json')['file_sha256']
    for name in names:
        member = f'train_npz/{name}.npz'
        check(cv.digest(data / member) == files[member], name)
    for name, sha in {
        'MaxViT_deform_LKA.py': p4.BACKBONE,
        'merit_lib/networks.py': '4b74afc01be10ec80aa9b2eade89acd468bb07e4089e115eac1ca83f62b3512f',
        'merit_lib/maxxvit_4out.py': '2d3e98c2796cd2dc19d4771ae31e385486256c48b252c5457c3a6c3bee6aef12',
    }.items():
        check(cv.digest(code / 'official/2D/networks' / name) == sha, name)
    os.environ['LKA_COLAB_DATA'] = str(data)
    sys.path.insert(0, str(code))
    import run_stage2 as s
    import followup as f

    check(tuple(s.NAMES[1:]) == cv.ORGANS and s.LISTS.resolve() == code / 'official/2D/lists/lists_Synapse',
          'P2 classes / lists')
    torch.cuda.set_device(0)
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False

    def volume(case):
        return cv.validation_volume(data, case, groups[case], MANIFEST, s, f)

    return groups, volume, f


def sample(fold, case, gt):
    counts = np.stack([np.bincount(a.ravel(), minlength=9) for a in gt])
    fg = counts[:, 1:].sum(1)
    rng = random.Random(f'{SEED}/{fold}/{case}')
    chosen = {}

    def take(indices, limit, label):
        for z in indices:
            if len(chosen) == limit:
                break
            chosen.setdefault(int(z), label)

    ends = []
    for organ in (2, 6, 3, 4, 7, 8, 1, 5):
        z = np.flatnonzero(counts[:, organ])
        if len(z):
            ends.extend([z[0], z[-1]])
    take(ends, 10, 'boundary')
    take((z + d for d in (1, -1) for z in ends if 0 <= z + d < len(gt) and fg[z + d]),
         10, 'near_boundary')
    active = np.flatnonzero(fg)
    remaining = [int(z) for z in active if z not in chosen]
    rng.shuffle(remaining)
    remaining.sort(key=lambda z: fg[z], reverse=True)
    dense = remaining[:max(8, (len(remaining) + 1) // 2)]
    take(cv.uniform(dense, min(8, len(dense))), 18, 'dense')
    bg = [z for z in range(len(gt)) if not fg[z]]
    rng.shuffle(bg)
    take((z for z in bg if max(active[0] - z, z - active[-1]) >= 5), 24, 'far_background')
    take(bg, 24, 'background')
    take(reversed(remaining), 24, 'low_fg_fallback')
    check(len(chosen) == 24 and sum(fg[z] > 0 for z in chosen) >= 8, f'Sampling {case}')
    return [dict(fold=fold, case=case, slice_idx=z, stratum=t, fg_pixels=int(fg[z]))
            for z, t in sorted(chosen.items())]


def inputs(model, images, z):
    # P4 adapt's pre-hook applies repeat exactly once, just as in primary validation.
    indices = [z] if model.input_mode == 'original' else [max(0, z-1), z, min(len(images)-1, z+1)]
    return torch.from_numpy((images[indices] - .5) / .5)[None].cuda()


def ensure_finite(a, label):
    check(np.isfinite(a).all(), f'NaN/Inf in {label}')
    return a


def mean(values):
    return float(np.mean(values, dtype=np.float64))


def percentiles(a, ps):
    return {f'p{p:02d}' if p != 99.9 else 'p999': float(q)
            for p, q in zip(ps, np.percentile(a, ps))}


def energy(x):
    # Input [N,C,H,W] remains FP32. Multiply and sum in FP64, including the excluded channels.
    return np.einsum('nchw,nchw->nc', x, x, dtype=np.float64, optimize=False)


def pos_rms(x):
    return np.sqrt(np.einsum('nchw,nchw->nhw', x, x, dtype=np.float64, optimize=False) / x.shape[1])


def amplitude(x, total=None):
    absolute = np.abs(x)
    peak = float(absolute.max())
    if total is None:
        total = energy(x).sum()
    q = np.percentile(absolute, (50, 95, 99, 99.9), overwrite_input=True)
    return dict(rms=math.sqrt(total / x.size), max_abs=peak,
                **dict(zip(('p50', 'p95', 'p99', 'p999'), map(float, q))))


def top5(e):
    return np.argsort(-e, kind='stable')[:5]


def activation(point, x):
    n, c, h, w = x.shape
    per_slice = energy(x)
    e = per_slice.sum(0)
    order = np.argsort(-e, kind='stable')
    high, rest = order[:5], order[5:]
    total = float(e.sum())
    check(total > 0, point)
    peaks = np.abs(x).max((0, 2, 3))
    sets = [set(top5(a)) for a in per_slice]
    overlap = mean([len(a & b) / len(a | b) for a, b in combinations(sets, 2)])
    row = dict(point=point, grid=h, channels=c, slices=n, **amplitude(x, total),
               effective_channels=float(total**2 / np.dot(e, e)),
               non_top5_rms=math.sqrt(e[rest].sum() / (n * h * w * len(rest))),
               non_top5_max_abs=float(peaks[rest].max()),
               top1_spatial_dominance=mean(np.abs(x).argmax(1) == high[0]),
               top5_slice_jaccard=overlap)
    for k in (1, 5, 10):
        row[f'top{k}_ch_energy_frac'] = float(e[order[:k]].sum() / total)
    for i, ch in enumerate(high, 1):
        row[f'top{i}_ch'] = int(ch)
        row[f'top{i}_rms'] = math.sqrt(e[ch] / (n * h * w))
        row[f'top{i}_max_abs'] = float(peaks[ch])
    return row


def fusion_stats(grid, center, res, out):
    row = dict(grid=grid)
    for name, x in (('center', center), ('fusion_res', res), ('fusion_out', out)):
        row.update({name + '_' + k: v for k, v in amplitude(x).items()})
    row['res_center_rms_ratio'] = row['fusion_res_rms'] / (row['center_rms'] + 1e-12)
    ratio = pos_rms(res) / (pos_rms(center) + 1e-12)
    row.update({'res_center_pos_' + k: v for k, v in percentiles(ratio, (50, 95)).items()})
    return row


def balance(grid, up, skip, lka):
    r = pos_rms(up) / (pos_rms(skip) + 1e-12)
    row = dict(grid=grid, **percentiles(r, (5, 25, 50, 75, 95)), mean=mean(r),
               frac_lt_001=mean(r < .01), frac_lt_01=mean(r < .1))
    if grid == 14:
        a, b = energy(up).sum(0), energy(skip).sum(0)
        indices = top5(b)
        row['x2_top5'] = json.dumps(indices.tolist())
        for name, idx in [('top5', indices), ('non_top5', np.setdiff1d(np.arange(len(b)), indices))]:
            row[name + '_rms_ratio'] = math.sqrt(a[idx].sum() / b[idx].sum())
        for i in (1, 2):
            dx, x = np.sum(lka[i], axis=0, dtype=np.float64)
            row[f'layer_lka_{i}_res_ratio'] = math.sqrt(dx / x)
    return row


@contextmanager
def observe(model, detailed):
    """One passive trace per forward. Keep the real projection, including small residuals."""
    trace, handles = {}, []

    def watch(module, key, select=lambda args, y: y):
        def capture(_, args, output):
            check(key not in trace, f'Duplicate hook {key}')
            trace[key] = select(args, output)
        handles.append(module.register_forward_hook(capture))

    try:
        if model.input_mode == 'original':
            watch(model.backbone, 'encoded')
        else:
            for g, m in zip(GRIDS, model.cross_slice_fusion):
                watch(m, ('out', g))
                if detailed or g == 14:
                    watch(m.proj, ('res', g))
                    watch(m, ('center', g), lambda a, _: a[0][:, 1])
                if detailed and hasattr(m, 'query'):
                    watch(m.query, ('query', g))
                    watch(m.key, ('key', g))
        if detailed:
            b = model.backbone.backbone
            check(tuple(len(s.blocks) for s in b.stages) == (2, 2, 5, 2), 'MaxViT depths')
            for name, layer in zip(POINTS, (b.stages[0], b.stages[1], *b.stages[2].blocks,
                                            b.stages[3], b.norm)):
                watch(layer, name)
            for g, d in zip(GRIDS[1:], (model.decoder_2, model.decoder_1, model.decoder_0)):
                watch(d.x1_linear, ('up', g))
                watch(d, ('skip', g), lambda a, _: a[1])
            for i in (1, 2):
                watch(getattr(model.decoder_2, f'layer_lka_{i}'), ('lka', i), lambda a, y: (a[0], y))
        yield trace
    finally:
        for h in handles:
            h.remove()
        trace.clear()


def features(trace):
    if 'encoded' in trace:
        return trace['encoded']
    return tuple(trace['out', g] for g in GRIDS)


def fusion_kind(m):
    if isinstance(m, p4.Fusion):
        return 'cosine' if m.stable else 'equal'
    return 'dot'


def learned(model):
    rows = []
    for g, m in zip(GRIDS, getattr(model, 'cross_slice_fusion', ())):
        kind = fusion_kind(m)
        row = dict(grid=g, kind=kind, scale=getattr(m, 'scale', None), logit_scale=None,
                   temperature=None, direction_bias_prev=None, direction_bias_center=None,
                   direction_bias_next=None)
        if kind == 'cosine':
            row.update(logit_scale=m.logit_scale.item(), temperature=m.temperature_scale().item())
            for side, bias in zip(('prev', 'center', 'next'), m.direction_bias.tolist()):
                row['direction_bias_' + side] = bias
        rows.append(row)
    return rows


def attention(m, g, trace):
    kind = fusion_kind(m)
    if kind == 'equal':
        scores = trace['out', g].new_zeros((1, 3, g, g))
        raw = None  # Equal3 has no query/key. Missing is different from a measured zero.
    else:
        q, k = trace['query', g], trace['key', g]
        if kind == 'cosine':
            q, k = F.normalize(q, dim=1), F.normalize(k, dim=1)
        raw = (q[:, None] * k.view(1, 3, -1, g, g)).sum(2)
        if kind == 'cosine':
            scores = raw * m.temperature_scale() + m.direction_bias.view(1, 3, 1, 1)
        else:
            scores = raw * m.scale
    w = scores.softmax(1).double()
    metrics = dict(entropy=-(w * w.clamp_min(1e-30).log()).sum(1), center_weight=w[:, 1])
    for name, vals in [('qk', raw), ('logit', scores)]:
        if vals is not None:
            v = vals.double()
            metrics[name + '_range'] = v.amax(1) - v.amin(1)
            metrics[name + '_std'] = v.std(1, unbiased=False)
    return metrics


def gradient_groups(model):
    groups = {}
    for name in ('decoder_3.layer_up', 'decoder_2.x1_linear', 'decoder_2.layer_lka_1',
                 'decoder_2.layer_lka_2'):
        groups[name] = list(model.get_submodule(name).parameters())
    for i, layer in enumerate(model.backbone.backbone.stages):
        groups[f'backbone.backbone.stages[{i}]'] = list(layer.parameters())
    for i, layer in enumerate(getattr(model, 'cross_slice_fusion', ())):
        for key in ('query', 'key', 'value', 'proj', 'logit_scale', 'direction_bias'):
            m = getattr(layer, key, None)
            if m is not None:
                groups[f'cross_slice_fusion[{i}].{key}'] = [m] if torch.is_tensor(m) else list(m.parameters())
    return groups


def grad_norm(tensors):
    active = [v for v in tensors if v is not None]
    check(active, 'Unexpected disconnected gradient group')
    norms = [torch.linalg.vector_norm(x.detach(), dtype=torch.float64) for x in active]
    l2 = torch.linalg.vector_norm(torch.stack(norms))
    return torch.stack([l2, l2 / math.sqrt(sum(v.numel() for v in active))])


def probe(model, groups, trace, logits, label):
    frozen(model)
    tensors = {f'output_enc_{3-i}': t for i, t in enumerate(features(trace))}
    tensors.update({'decoder_2.x1_expand': trace['up', 14], 'decoder_2.x2': trace['skip', 14]})
    values, handles = {}, []

    def record(name):
        def hook(grad):
            values[name] = grad_norm([grad])
        return hook

    try:
        for name, tensor in tensors.items():
            handles.append(tensor.register_hook(record(name)))
        target = zoom(label, (224 / 512, 224 / 512), order=0)
        target = torch.from_numpy(target)[None].long().cuda()
        loss, _ = cv.training_loss(logits, target, 'present_div8')
        check(torch.isfinite(loss).item() and target.any().item(), 'Invalid foreground loss')
        loss.backward()
        check(values.keys() == tensors.keys(), 'Missing tensor gradients')
        for name, params in groups.items():
            values[name] = grad_norm([p.grad for p in params])
        array = ensure_finite(torch.stack(list(values.values())).cpu().numpy(), 'gradients')
        return dict(zip(values, array))
    finally:
        model.zero_grad(set_to_none=True)
        for h in handles:
            h.remove()


def state_digest(model):
    # Also covers scalar num_batches_tracked and signed zero. Never compare with a tolerance.
    sha = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        sha.update(name.encode())
        sha.update(tensor.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy())
    return sha.hexdigest()


class Observations:
    """Only one model of sampled FP32 maps in host memory. Aggregate the maps in FP64."""

    def __init__(self):
        self.maps, self.attn, self.grads, self.lka = (defaultdict(list) for _ in range(4))

    @torch.no_grad()
    def add(self, model, trace, encoder_only):
        fusion = model.input_mode == 'fusion3'
        for point, g in zip(POINTS, (56, 28, 14, 14, 14, 14, 14, 7, 7)):
            x = trace[point]
            check(x.shape == (3 if fusion else 1, CHANNELS[g], g, g), f'Hook shape {point}')
            self.maps[point].append(x[int(fusion)].detach().cpu().numpy())
        if encoder_only:
            return
        aligned = []
        for i, g in enumerate(GRIDS):
            if fusion:
                center = trace['center', g]
                aligned.append((center == trace[CENTERS[g]][1:2]).all())
                aligned.append((center + trace['res', g] == trace['out', g]).all())
                for key in ('res', 'out'):
                    self.maps[key, g].append(trace[key, g][0].detach().cpu().numpy())
                m = model.cross_slice_fusion[i]
                for k, v in attention(m, g, trace).items():
                    self.attn[g, k].append(v.cpu().numpy())
            if g > 7:
                aligned.append((trace['skip', g].permute(0, 3, 1, 2) == features(trace)[i]).all())
                up = trace['up', g][0].T.reshape(CHANNELS[g], g, g)
                self.maps['up', g].append(up.detach().cpu().numpy())
        check(torch.stack(aligned).all().item(), 'Center, projection or skip hook mismatch')
        for i in (1, 2):
            x, y = trace['lka', i]
            a = torch.stack([((y.double() - x.double())**2).sum(), x.double().square().sum()])
            self.lka[i].append(a.cpu().numpy())

    def finish(self, mid, model):
        def stack(key):
            return ensure_finite(np.stack(self.maps.pop(key)), key)

        enc, residual, skips, diagnostics = [], [], [], []
        for point in POINTS:
            x = stack(point)
            row = activation(point, x)
            enc.append(row)
            g = row['grid']
            if mid == INIT or CENTERS[g] != point:
                continue
            skip = x
            if model.input_mode == 'fusion3':
                skip = stack(('out', g))
                residual.append(fusion_stats(g, x, stack(('res', g)), skip))
            if g > 7:
                skips.append(balance(g, stack(('up', g)), skip, self.lka))
            del skip
        for (g, key), values in self.attn.items():
            a = ensure_finite(np.stack(values), key)
            diagnostics.append(dict(kind='attention', name=key, grid=g, n=a.size, mean=mean(a),
                                    **percentiles(a, (5, 50, 95))))
        for name, values in self.grads.items():
            a = np.stack(values)
            diagnostics.append(dict(kind='gradient', name=name, n=len(a), l2=mean(a[:, 0]),
                                    rms=mean(a[:, 1]), rms_p50=float(np.median(a[:, 1])),
                                    nonzero_frac=mean(a[:, 0] > 0)))
        tables = dict(zip(A_TABLES, (enc, residual, skips, diagnostics, learned(model))))
        check([r['point'] for r in enc] == list(POINTS) and not self.maps, 'Incomplete hook coverage')
        check(mid == INIT or (len(skips) == 3 and self.grads and
                              len(residual) == (4 if model.input_mode == 'fusion3' else 0)), mid)
        for rows in tables.values():
            for row in rows:
                row['model_id'] = mid
        fingerprint(tables)  # reject any non-finite aggregate, even during smoke
        return tables


def part_a(mid, model, cases, samples, volume, smoke=False):
    before = state_digest(model)
    obs, groups = Observations(), gradient_groups(model)
    model.zero_grad(set_to_none=True)
    with observe(model, detailed=True) as trace:
        for case in cases:
            images, gt = volume(case)
            subset = [r['slice_idx'] for r in samples if r['case'] == case]
            fg = [z for z in subset if gt[z].any() and zoom(gt[z], (224/512, 224/512), order=0).any()]
            check(len(fg) >= 8, f'Insufficient probe slices {case}')
            chosen = set(cv.uniform(fg, min(10, len(fg)))) if mid != INIT else set()
            if smoke:
                chosen = {fg[len(fg)//2]}
                subset = sorted(chosen | {subset[0], subset[-1]})
            for z in subset:
                trace.clear()
                with torch.set_grad_enabled(z in chosen):
                    logits = model(inputs(model, images, z))
                    check(torch.isfinite(logits).all().item(), f'Logits {mid}/{case}/{z}')
                    obs.add(model, trace, encoder_only=mid == INIT)
                    if z in chosen:
                        for name, value in probe(model, groups, trace, logits, gt[z]).items():
                            obs.grads[name].append(value)
                del logits
            cv.log(f'A {mid} · {case} · {len(subset)} slices · {len(chosen)} backward')
    frozen(model)
    check(all(p.grad is None for p in model.parameters()) and state_digest(model) == before,
          f'{mid} 参数或 BN 统计量改变，或梯度未清零')
    return obs.finish(mid, model)


# Part B. Same Strict definition as Stage 1. Surfaces are cropped before erosion,
# with zero padding outside each bounding box and distances in voxel coordinates.
def surface(mask, box):
    boundary = mask ^ binary_erosion(mask, structure=generate_binary_structure(3, 1))
    return cKDTree(np.argwhere(boundary) + [s.start for s in box])


class Strict:
    def __init__(self, truth):
        self.gt = truth
        self.total = int(np.count_nonzero(truth))
        self.organs = {}
        for k, box in enumerate(find_objects(truth, max_label=8), 1):
            if box is not None:
                part = truth[box] == k
                counts = np.zeros(len(truth), dtype=np.int64)
                counts[box[0]] = part.sum((1, 2))
                self.organs[k] = (counts, surface(part, box))

    def score(self, pred):
        check(pred.shape == self.gt.shape and pred.dtype == np.uint8 and pred.max() <= 8, 'Invalid prediction')
        row = dict.fromkeys(cv.DICE_COLUMNS)
        absent, hd = 0, []
        for k, box in enumerate(find_objects(pred, max_label=8), 1):
            n = np.zeros(len(pred), dtype=np.int64)
            if box is not None:
                part = pred[box] == k
                n[box[0]] = part.sum((1, 2))
            if k not in self.organs:
                absent += int(n.sum())
                continue
            counts, t = self.organs[k]
            absent += int(n[counts == 0].sum())
            if box is None:
                tp = 0
                hd.append(float(np.linalg.norm(pred.shape)))
            else:
                tp = int(np.count_nonzero(self.gt[box][part] == k))
                u = surface(part, box)
                distances = np.concatenate((t.query(u.data)[0], u.query(t.data)[0]))
                hd.append(float(np.percentile(distances, 95)))
            row[cv.DICE_COLUMNS[k - 1]] = 2 * tp / int(counts.sum() + n.sum())
        dice = mean([v for v in row.values() if v is not None])
        row.update(macro_dice=dice, macro_hd95_vox=mean(hd), slice_absent_fp_rate=absent / self.total,
                   distant_rate=p4.distant_rate(self.gt, pred))
        return row


def replay(mid, case, row, old):
    for key in ('macro_dice', *cv.DICE_COLUMNS, 'macro_hd95_vox'):
        a, b = row[key], old[key]
        if key == 'gallbladder_dice' and case == 'case0023':
            check(a is None and b is None, 'case0023 gallbladder must be blank')
        else:
            tol = .10 if key == 'macro_hd95_vox' else .0005
            check(a is not None and b is not None and abs(a - b) <= tol,
                  f'历史复现失败 {mid}/{case} {key} {a} vs {b} (tol={tol})')


def conditions(mid):
    res = () if MODELS[mid][1] == 'original' else RES
    return ('normal', *G7, *res, *SKIP)


def encode_volume(model, images):
    """Batch one. Model.forward performs the only backbone and fusion passes for this volume."""
    bank, full = [], []
    with observe(model, detailed=False) as trace:
        for z in range(len(images)):
            trace.clear()
            full.append(model(inputs(model, images, z)))
            maps = dict(zip(GRIDS, features(trace)))
            if model.input_mode == 'fusion3':
                maps.update(center_14=trace['center', 14], fusion_res_14=trace['res', 14])
            bank.append({key: x.detach().to('cpu', dtype=torch.float32) for key, x in maps.items()})
    for item in bank:
        for key, x in item.items():
            g = key if key in GRIDS else 14
            check(x.shape == (1, CHANNELS[g], g, g), f'Cache shape {key}')
            ensure_finite(x.numpy(), key)
    return bank, full


def channel_mean(bank, key):
    sums = [item[key].sum(dim=(2, 3), keepdim=True, dtype=torch.float64) for item in bank]
    return (torch.stack(sums).mean(0) / key**2).float().expand_as(bank[0][key]).contiguous()


def intervene(bank, means, z, arm):
    cur, other = bank[z], bank[(z + len(bank) // 2) % len(bank)]
    a, b = cur[7], cur[14]
    if arm == 'grid7_mean':
        a = means[7]
    elif arm == 'grid7_shift':
        a = other[7]
    elif arm == 'grid14_res_zero':
        b = cur['center_14']
    elif arm == 'grid14_res_shift':
        b = cur['center_14'] + other['fusion_res_14']
    elif arm == 'grid14_skip_zero':
        b = torch.zeros_like(b)
    elif arm == 'grid14_skip_mean':
        b = means[14]
    elif arm == 'grid14_skip_shift':
        b = other[14]
    else:
        check(arm in ('normal', 'grid7_zero'), arm)
    return (a, b, cur[28], cur[56])


def decode(model, maps):
    f3, f2, f1, f0 = (x.cuda().permute(0, 2, 3, 1) for x in maps)
    tmp = model.decoder_3(f3.view(f3.shape[0], -1, f3.shape[-1]))
    tmp = model.decoder_2(tmp, f2)
    tmp = model.decoder_1(tmp, f1)
    return model.decoder_0(tmp, f0)


def zero_branch(_, args, expanded):
    # After x1_linear, so even its bias is removed.
    return torch.zeros_like(expanded)


def decode_volume(model, bank, means, arm, reference):
    masks, diffs = [], []
    handle = model.decoder_2.x1_linear.register_forward_hook(zero_branch) if arm == 'grid7_zero' else None
    try:
        for z, ref in enumerate(reference):
            logits = decode(model, intervene(bank, means, z, arm))
            check(logits.shape == ref.shape == (1, 9, 224, 224), 'Logits shape')
            d = (logits - ref).double()
            diffs.append(torch.stack([d.abs().mean(), d.square().mean(), d.abs().amax()]))
            masks.append(logits.argmax(1).to(torch.uint8))
            if arm == 'normal':
                reference[z] = logits
    finally:
        if handle is not None:
            handle.remove()
    diff = ensure_finite(torch.stack(diffs).cpu().numpy(), f'{arm} logits')
    if arm == 'normal':
        maximum = float(diff[:, 2].max())
        check(maximum <= 1e-4, f'cached normal vs model(x) max error {maximum}')
        cv.log(f'cached normal vs model(x) · max |Δlogit| {maximum:.3g}')
        diff.fill(0)
    # Separable order-0 zoom: use the exact SciPy index map, including both endpoints.
    ix = zoom(np.arange(224), 512 / 224, order=0)
    pred = torch.cat(masks).cpu().numpy()[:, ix[:, None], ix[None, :]]
    return pred, dict(logits_l1_diff=mean(diff[:, 0]), logits_l2_diff=math.sqrt(mean(diff[:, 1])),
                      logits_max_abs_diff=float(diff[:, 2].max()))


def paired_row(mid, case, arm, metrics, base, changes):
    return dict(model_id=mid, case=case, condition=arm, **metrics, **changes,
                delta_dice_pp=(base['macro_dice'] - metrics['macro_dice']) * 100,
                delta_hd95_vox=metrics['macro_hd95_vox'] - base['macro_hd95_vox'],
                delta_distant_pp=(metrics['distant_rate'] - base['distant_rate']) * 100,
                delta_absent_pp=(metrics['slice_absent_fp_rate'] - base['slice_absent_fp_rate']) * 100)


@torch.inference_mode()
def part_b(mid, model, case, volume, old, arms):
    frozen(model)
    images, truth = volume(case)
    check(arms[0] == 'normal' and set(arms) <= set(conditions(mid)), mid)
    bank, reference = encode_volume(model, images)
    normal, diffs = decode_volume(model, bank, {}, 'normal', reference)
    scorer = Strict(truth)
    base = scorer.score(normal)
    replay(mid, case, base, old)  # no intervention runs before all ten checks pass
    diffs.update(pred_change_rate_all=0., pred_change_rate_gt_fg=0.)
    rows = [paired_row(mid, case, 'normal', base, base, diffs)]
    if len(arms) == 1:
        return rows
    means = {k: channel_mean(bank, k) for k in (7, 14)}
    foreground = truth > 0

    def evaluate(arm, pred, changes):
        changed = pred != normal
        changes.update(pred_change_rate_all=mean(changed),
                       pred_change_rate_gt_fg=float(np.count_nonzero(changed & foreground) / scorer.total))
        return paired_row(mid, case, arm, scorer.score(pred), base, changes)

    # Bound the queue to one case mask while the GPU decodes the next condition.
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = None
        for arm in arms[1:]:
            pred, changes = decode_volume(model, bank, means, arm, reference)
            if pending is not None:
                rows.append(pending.result())
            pending = pool.submit(evaluate, arm, pred, changes)
        rows.append(pending.result())
    check(tuple(r['condition'] for r in rows) == arms, 'Missing interventions')
    fingerprint(rows)
    return rows


# Part C. History is patient-weighted. Keep both the backbone and the actual decoder skip.
def summary_rows(cases):
    groups = defaultdict(list)
    for r in cases:
        groups[r['model_id'], r['condition']].append(r)
    rows = []
    for (mid, arm), group in groups.items():
        check(len(group) == len({r['case'] for r in group}) == 6, f'Incomplete {mid} {arm}')
        row = dict(model_id=mid, condition=arm, cases=6)
        for k in B_METRICS:
            row[k] = mean([r[k] for r in group if r[k] is not None])
        row.update(mean_abs_delta_dice_pp=mean([abs(r['delta_dice_pp']) for r in group]),
                   worst_logits_max_abs_diff=max(r['logits_max_abs_diff'] for r in group))
        rows.append(row)
    return rows


def overview(mid, tables, historical, interventions):
    fold, mode = MODELS[mid]
    enc, res, skips, diag, params = (tables[k] for k in A_TABLES)
    last = next(r for r in enc if r['point'] == BLOCKS[-1])
    skip = next(r for r in skips if r['grid'] == 14)
    fusion = next((r for r in res if r['grid'] == 14), None)
    row = dict(model_id=mid, fold=fold, mode=mode,
               input_policy={'original': 'single', 'repeat_trained': 'repeat'}.get(mode, 'real'))
    for k in p4.REPORT:
        row[k] = mean([r[k] for r in historical.values() if r[k] is not None])
    for k in ('max_abs', 'rms'):
        row['grid14_' + k] = fusion['fusion_out_' + k] if fusion else last[k]
        row['backbone14_' + k] = last[k]
        for source in ('grid14_', 'backbone14_'):
            row['log10_' + source + k] = math.log10(row[source + k])
    for k in ('top1_ch', 'top1_ch_energy_frac', 'top5_ch_energy_frac', 'top10_ch_energy_frac',
              'effective_channels', 'non_top5_rms', 'non_top5_max_abs',
              'top1_spatial_dominance', 'top5_slice_jaccard'):
        row[k] = last[k]
    for k in ('p50', 'p95', 'frac_lt_001', 'frac_lt_01', 'top5_rms_ratio', 'non_top5_rms_ratio',
              'layer_lka_1_res_ratio', 'layer_lka_2_res_ratio'):
        row['skip14_' + k] = skip[k]
    if fusion:
        row['res_center_rms_ratio'] = fusion['res_center_rms_ratio']
        row['fusion_res_max_abs'] = fusion['fusion_res_max_abs']
    grads = {r['name']: r['rms'] for r in diag if r['kind'] == 'gradient'}
    for name, value in grads.items():
        row['grad_rms_' + name] = value
    for r in diag:
        if r.get('grid') == 7:
            row['grid7_' + r['name']] = r['mean']
    if params:
        row.update({k: v for k, v in params[0].items() if k not in ('grid', 'model_id')})
        if params[0]['kind'] != 'equal':
            def qk(i):
                return mean([grads[f'cross_slice_fusion[{i}].{k}'] for k in ('query', 'key')])
            row['grid7_qk_grad_rms'] = qk(0)
            finer = float(np.median([qk(i) for i in (1, 2, 3)]))
            row['grid7_qk_vs_finer'] = qk(0) / finer if finer else None
            value = grads['cross_slice_fusion[0].value']
            row['grid7_qk_vs_value'] = qk(0) / value if value else None
    for arm in G7:
        result = interventions.get((mid, arm))
        row['delta7_' + arm[6:] + '_pp'] = result['delta_dice_pp'] if result else None
    return row


def correlations(rows):
    values = []
    for key in ('log10_grid14_max_abs', 'log10_grid14_rms', 'log10_backbone14_max_abs',
                'log10_backbone14_rms'):
        for metric in ('macro_dice', 'macro_hd95_vox', 'distant_rate'):
            x, y = ([r[k] for r in rows] for k in (key, metric))
            ok = np.ptp(x) > 0 and np.ptp(y) > 0
            values.append(dict(scale=key, outcome=metric, n=len(rows),
                               pearson=float(pearsonr(x, y)[0]) if ok else None,
                               spearman=float(spearmanr(x, y)[0]) if ok else None))
    return values


def entropy_evidence(row):
    keys = ('model_id', 'grid7_qk_range', 'grid7_qk_std', 'grid7_logit_range', 'grid7_logit_std',
            'grid7_entropy', 'grid7_center_weight', 'logit_scale', 'temperature', 'direction_bias_prev',
            'direction_bias_center', 'direction_bias_next', 'grid7_qk_grad_rms',
            'grid7_qk_vs_finer', 'grid7_qk_vs_value')
    ans = {k: row.get(k) for k in keys}
    ans['entropy_fraction'] = row['grid7_entropy'] / math.log(3)
    if row['kind'] == 'equal':
        ans['interpretation'] = '固定三等分，无 Q/K。'
    elif row['mode'] == 'repeat_trained':
        ans['interpretation'] = '输入重复中心片，三键相同。'
    elif row['kind'] == 'dot':
        ans['interpretation'] = 'P2 缩放点积对照。'
    else:
        high = ans['entropy_fraction'] >= .98
        small = row['grid7_qk_range'] <= .1 and row['grid7_logit_range'] <= .5
        weak = (row['grid7_qk_grad_rms'] == 0 or
                any(row[k] is not None and row[k] <= .01 for k in ('grid7_qk_vs_finer', 'grid7_qk_vs_value')))
        ans.update(high_entropy=high, small_spread=small, weak_endpoint_gradient=weak,
                   scale_at_cap=row['logit_scale'] >= math.log(10))
        geometry = ('余弦差和实际打分差均小，与有界缩放下近均匀权重相符。' if small
                    else '余弦差或实际打分差偏大，需结合方向偏置解释。')
        ans['interpretation'] = (geometry if high else '未达到高熵阈值。') + (
            '终点 Q/K 梯度也较弱。' if weak else '未观察到相对极弱的终点 Q/K 梯度。')
    return ans


def counterexample_contrasts(effects):
    """Compare models descriptively, without treating different folds as paired patients."""
    contrasts = []
    for arm in G7:
        group = [r for r in effects if r['condition'] == arm]
        if not group:
            continue
        high = [r for r in group if r['counterexample']]
        others = [r for r in group if not r['counterexample']]
        row = dict(condition=arm, n_counter=len(high), n_others=len(others))
        for metric in ('delta7_pp', 'mean_abs_delta7_pp', 'change_gt_fg'):
            a = mean([r[metric] for r in high])
            b = mean([r[metric] for r in others])
            row.update({f'counter_{metric}': a, f'others_{metric}': b, f'counter_minus_others_{metric}': a - b})
        contrasts.append(row)
    return contrasts


def decision(rows, parts, results, selected):
    corr = correlations(rows)
    scale = []
    for mid, tables in parts.items():
        points = {r['point']: r for r in tables['encoder_activations']}
        peak = [points[k]['max_abs'] for k in BLOCKS]
        last = points[BLOCKS[-1]]
        item = dict(model_id=mid, stage1_peak=points['stages[1]']['max_abs'], block_peaks=peak,
                    first_block_ge_1e5=next((i for i, v in enumerate(peak) if v >= 1e5), None),
                    extreme=last['max_abs'] >= 1e5,
                    fixed_few=last['top5_ch_energy_frac'] >= .9 and last['top5_slice_jaccard'] >= .5)
        for k in ('rms', 'max_abs', 'top1_ch', 'top1_ch_energy_frac', 'top5_ch_energy_frac',
                  'top10_ch_energy_frac', 'effective_channels', 'non_top5_rms', 'non_top5_max_abs',
                  'top1_spatial_dominance', 'top5_slice_jaccard'):
            item[k] = last[k]
        scale.append(item)
    extreme = [r for r in scale if r['extreme'] and r['model_id'] != INIT]
    original = [r['model_id'] for r in extreme if MODELS[r['model_id']][1] == 'original']
    fixed = sum(r['fixed_few'] for r in extreme)
    if not extreme:
        norm = '抽样未见超过阈值的末块峰值，保留现状。'
    elif fixed > len(extreme) / 2:
        norm = '多数极端模型集中在固定少数通道，优先评估逐通道空间 RMS 归一化。'
    else:
        norm = '固定少数通道证据不足，先看其余通道 RMS，若普遍放大则评估逐位置通道 RMS 归一化。'
    norm += ' 2D 基线也受累，关注主干与跳接。' if original else ' 2D 基线未越阈，单独核对融合残差。'
    init = next((r for r in scale if r['model_id'] == INIT), None)
    if init is None:
        init_note = '未纳入初始化参照。'
    else:
        result = ('微调前已出现极端值。' if init['extreme'] else '本次抽样未见微调前末块越阈。')
        init_note = f"Fold 0 共享初始化末块峰值 {init['max_abs']:.5g}，RMS {init['rms']:.5g}。{result}"

    effects, strength = [], {}
    for mid in SETS[selected]:
        arms = [results[mid, a] for a in G7]
        small = all(r['mean_abs_delta_dice_pp'] <= .5 and r['pred_change_rate_gt_fg'] <= .01 for r in arms)
        large = any(r['mean_abs_delta_dice_pp'] >= 1 or r['pred_change_rate_gt_fg'] >= .02 for r in arms[1:])
        strength[mid] = 'weak' if small else 'sensitive' if large else 'mixed'
        for r in arms:
            effects.append(dict(model_id=mid, counterexample=mid in COUNTER, condition=r['condition'],
                                delta7_pp=r['delta_dice_pp'], mean_abs_delta7_pp=r['mean_abs_delta_dice_pp'],
                                change_gt_fg=r['pred_change_rate_gt_fg'], strength=strength[mid]))
    harm = [r for r in corr if r['scale'].startswith('log10_grid14_') and r['spearman'] is not None
            and r['spearman'] * (-1 if r['outcome'] == 'macro_dice' else 1) >= .5]
    adverse = len(harm) >= 3
    suppressed = all(strength.get(mid) == 'weak' for mid in COUNTER)
    sensitive = all(strength.get(mid) == 'sensitive' for mid in COUNTER)
    if suppressed and strength.get(DECISIVE[0]) == 'sensitive' and original and adverse:
        route = 'ROUTE_A_MULTISCALE_NORM'
        reason = '两个高分折的 Grid 7 效应均弱，Fold 0 对照敏感，2D 也有极端峰值且尺度相关方向不利。'
    elif sensitive and not adverse:
        route = 'ROUTE_B_KEEP_25D_STABILITY_DROP'
        reason = '两个高分折对同病例替换均敏感，未达到不利相关判据，保留 2.5D 稳定化与 drop 方向。'
    else:
        route = 'ROUTE_C_HYBRID'
        reason = ('跳过整卷干预，缺少 Δ7，仅作待定占位。' if not effects else
                  '证据未同时满足 A 或 B，分开审查尺度、跳接与融合稳定性。')
    return dict(route=route, provisional=not effects, reason=reason, intervention_set=selected,
                concentration=dict(models=scale, extreme_count=len(extreme), fixed_few_count=fixed,
                                   original_affected=original, shared_init=init_note, recommendation=norm),
                grid7_effects=effects, grid7_contrasts=counterexample_contrasts(effects),
                correlations=corr, adverse_count=len(harm),
                grid7_attention=[entropy_evidence(r) for r in rows if 'kind' in r],
                criteria=[
                    '探索性分流。末块 |x| 峰值 ≥ 1e5 算极端。Top5 能量 ≥ 90% 且平均 Jaccard ≥ 0.5 算固定少数。',
                    '弱效应要求三项 Δ7 的逐例绝对值均值均 ≤ 0.5 pp 且前景改变均 ≤ 1%。敏感要求均值或错位替换至少一项 ≥ 1 pp 或改变 ≥ 2%。',
                    '实际跳接两种尺度 × 三个结局中至少 3 项 Spearman 对 Dice ≤ −0.5 或对 HD95/远处误报 ≥ 0.5 算不利。',
                    'A 要求两高分折均弱、P2 fusion3 Fold 0 敏感、至少一个 original 极端且相关不利。B 要求两折均敏感且未达不利判据。其余 C。',
                    '高熵为 H/ln3 ≥ 0.98。小差异为平均余弦极差 ≤ 0.1 且打分极差 ≤ 0.5。弱梯度为 Q/K 平均 RMS 为零或不超过其余尺度中位数或同层 V 的 1%。'],
                notes=[GRAD_NOTE, '10 模型共用患者且折别混杂，相关性仅作描述。干预测得冻结通路依赖，不能证明激活放大导致掉分。',
                       'ΔDice 为 normal 减干预，HD95 与误报为干预减 normal。正值都表示变差。Dice 和误报变化用 pp。',
                       'logits L1 和 L2 为全部元素的平均绝对差和均方根差。按病例等权汇总。通道索引与 Block 编号从 0 开始。'])


def figures(folder, parts, rows, effects, selected):
    plt = cv.plt
    folder.mkdir(exist_ok=True)
    palette = dict(zip(parts, (*plt.get_cmap('tab10').colors, '#333333')))

    def save(fig, name):
        try:
            cv.write_atomic(folder / name, lambda p: fig.savefig(p, format='png', dpi=165,
                                                                bbox_inches='tight'))
        finally:
            plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout='constrained')
    for mid, tables in parts.items():
        blocks = [r for r in tables['encoder_activations'] if r['point'] in BLOCKS]
        for ax, key in zip(axes, ('max_abs', 'rms')):
            ax.plot(range(5), [r[key] for r in blocks], 'o--' if mid == INIT else 'o-',
                    color=palette[mid], label=mid, lw=1.5, ms=4)
            ax.set(yscale='log', xticks=range(5), xlabel='Stage 2 block', ylabel=key)
            ax.grid(alpha=.15)
    axes[1].legend(loc='center left', bbox_to_anchor=(1, .5), frameon=False, fontsize=9)
    fig.suptitle('Center-slice activations before fusion')
    save(fig, 'fig1_stage2_block_growth.png')

    end = [next(r for r in t['encoder_activations'] if r['point'] == BLOCKS[-1]) for t in parts.values()]
    y = np.arange(len(end))
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.8), layout='constrained', sharey=True)
    for i, k in enumerate((1, 5, 10)):
        a.barh(y + (i-1)*.24, [r[f'top{k}_ch_energy_frac'] * 100 for r in end], .23,
               color=('#1b5665', '#2b9e93', '#efad4e')[i], label=f'Top {k}')
    a.set(yticks=y, yticklabels=list(parts), xlabel='Cumulative energy (%)', xlim=(0, 102))
    a.invert_yaxis()
    a.legend(loc='lower left', bbox_to_anchor=(0, 1), ncol=3, frameon=False)
    for key, marker in (('rms', 'o'), ('non_top5_rms', 'x')):
        b.scatter([r[key] for r in end], y, marker=marker, label=key)
    b.set(xscale='log', xlabel='Grid 14 RMS before fusion')
    b.grid(axis='x', alpha=.2)
    b.legend(loc='lower left', bbox_to_anchor=(0, 1), ncol=2, frameon=False)
    save(fig, 'fig2_channel_concentration.png')

    fig, axes = plt.subplots(2, 2, figsize=(13, 7), layout='constrained')
    for row in rows:
        mid = row['model_id']
        for pair, (metric, label) in zip(axes, (('macro_dice', 'Dice (%)'), ('macro_hd95_vox', 'HD95 (vox)'))):
            for ax, scale in zip(pair, ('max_abs', 'rms')):
                x, value = row['log10_grid14_' + scale], row[metric] * (100 if metric == 'macro_dice' else 1)
                ax.scatter(x, value, s=52, color=palette[mid], label=mid, marker='D' if mid in COUNTER else 'o')
                ax.set(xlabel='log10 Grid 14 skip ' + scale, ylabel=label)
                ax.grid(alpha=.14)
    axes[0, 1].legend(loc='center left', bbox_to_anchor=(1, .4), fontsize=9, frameon=False)
    fig.suptitle('Sampled skip scale and historical epoch-16 performance')
    save(fig, 'fig3_scale_vs_performance.png')

    ids = SETS[selected]
    if ids:
        fig, axes = plt.subplots(1, 2, sharey=True, figsize=(15, 2.6 + .56*len(ids)), layout='constrained')
        for ax, (key, title) in zip(axes, [('delta_dice_pp', 'Dice loss (pp)'),
                                          ('pred_change_rate_gt_fg', 'Prediction changed on GT foreground (%)')]):
            arr = np.array([[effects[mid, arm][key] for arm in (*G7, *SKIP)] for mid in ids])
            signed = key == 'delta_dice_pp'
            if not signed:
                arr *= 100
            lim = max(float(np.abs(arr).max()), 1.e-5)
            ax.imshow(arr, aspect='auto', cmap='RdBu_r' if signed else 'Blues',
                      vmin=-lim if signed else 0, vmax=lim)
            ax.set(yticks=range(len(ids)), yticklabels=ids, xticks=range(6),
                   xticklabels=['7 zero', '7 mean', '7 shift', '14 zero', '14 mean', '14 shift'], title=title)
            for (i, j), value in np.ndenumerate(arr):
                ax.text(j, i, f'{value:.2f}', ha='center', va='center', fontsize=9,
                        color='white' if abs(value) > .58*lim else '#182535')
    else:
        fig, ax = plt.subplots(figsize=(9, 1.5))
        ax.axis('off')
        ax.text(.5, .5, 'Part B skipped. No causal effects estimated.', ha='center')
    save(fig, 'fig4_causal_interventions.png')


def write_table(path, rows, first=('model_id',)):
    columns = dict.fromkeys(first)
    for row in rows:
        columns.update(dict.fromkeys(row))
    if rows:
        cv.write_csv(path, [columns | r for r in rows])
    else:
        cv.write_atomic(path, lambda p: p.write_text(','.join(columns) + '\n', encoding='utf-8'))


def publish(out, samples, parts, reference, cases, args):
    selected = args.intervention_set
    history_rows = {mid: {c: dict(r) for c, r in by_case.items()} for mid, by_case in reference.items()}
    for r in cases:
        old = history_rows[r['model_id']][r['case']]
        if r['condition'] == 'normal' and old['distant_rate'] is None:
            old['distant_rate'] = r['distant_rate']
    # Replay-only cases provide missing P2 distant FP, never extra models for the causal comparison.
    cases = [r for r in cases if r['model_id'] in SETS[selected]]
    summary = summary_rows(cases)
    results = {(r['model_id'], r['condition']): r for r in summary}
    check(set(results) == {(mid, arm) for mid in SETS[selected] for arm in conditions(mid)}, 'B coverage')
    rows = [overview(mid, parts[mid], history_rows[mid], results) for mid in MODELS]
    report = decision(rows, parts, results, selected)
    for row in rows:
        row['distant_source'] = ('P4 epoch 16' if row['model_id'].startswith('p4') else
                                 'Stage 1 verified' if next(iter(reference[row['model_id']].values()))[
                                     'distant_rate'] is not None else 'P2 normal replay')
    (out / 'complete.json').unlink(missing_ok=True)
    cv.write_csv(out / 'sampled_slices.csv', samples)
    for name in A_TABLES:
        write_table(out / f'{name}.csv', [r for t in parts.values() for r in t[name]])
    write_table(out / 'interventions_cases.csv', cases, ('model_id', 'case', 'condition', *B_METRICS))
    write_table(out / 'interventions_summary.csv', summary,
                ('model_id', 'condition', 'cases', *B_METRICS, 'mean_abs_delta_dice_pp', 'worst_logits_max_abs_diff'))
    write_table(out / 'model_overview_10models.csv', rows)
    cv.write_json(out / 'decision_gate1.json', report)
    figures(out / 'figures', parts, rows, results, selected)
    files = {str(path.relative_to(out)): cv.digest(path) for path in sorted(out.rglob('*'))
             if path.is_file() and path.name != 'complete.json' and not path.name.endswith('.tmp')}
    cv.write_json(out / 'complete.json', dict(files=files, intervention_set=selected,
                                             include_shared_init=args.include_shared_init,
                                             script_sha256=cv.digest(Path(__file__)), route=report['route']))
    cv.log(f"{report['route']} · {report['reason']}\n{GRAD_NOTE}\n{out}")


def smoke_test(paths, reference, groups, volume, f):
    case = min(reference[SMOKE[0]], key=lambda c: len(groups[c]))
    samples = sample(0, case, volume(case)[1])
    check(not set(conditions(SMOKE[0])).intersection(RES), 'original must skip residual arms')
    # Even the seven models not forwarded must accept their complete state dict strictly.
    for mid in (*[m for m in MODELS if m not in SMOKE], *SMOKE):
        model = load_model(mid, paths[mid], f)
        cv.log(f'{mid} strict=True OK')
        if mid in SMOKE:
            tables = part_a(mid, model, [case], samples, volume, smoke=True)
            check({r['point'] for r in tables['encoder_activations']} == set(POINTS), 'Block coverage')
            rows = part_b(mid, model, case, volume, reference[mid][case], conditions(mid))
            check((set(RES) <= {r['condition'] for r in rows}) == (mid != SMOKE[0]), 'Residual coverage')
            cv.log(f'{mid} · {case} · {len(rows)} arms · historical replay and state digest OK')
        del model
    cv.log('SMOKE_TEST 通过，未写入正式结果。')


class Progress:
    def __init__(self, name, total):
        self.name, self.total = name, total
        self.start = time.monotonic()
        self.elapsed, self.done, self.new = 0., 0, 0

    def finish(self, label, started, cached):
        duration = time.monotonic() - started
        self.done += 1
        if not cached:
            self.new += 1
            self.elapsed += duration
        eta = f'{(self.total - self.done) * self.elapsed / self.new / 60:.1f} min' if self.new else '—'
        cv.log(f'{self.name} {self.done}/{self.total} · {label} · {"cached" if cached else "done"} '
               f'· {duration:.1f}s · 累计 {(time.monotonic()-self.start)/60:.1f} min · ETA {eta}')


def recover(out, name, key, args, compute, accepts=lambda _: True):
    path = out / 'records' / f'{name}.json'
    if path.is_file():
        try:
            payload = read_record(path, key)
            if accepts(payload):
                return payload, True
        except (KeyError, ValueError, TypeError, OSError) as exc:
            if args.summary_only:
                raise
            cv.log(f'{name} 断点校验失败，将重算 · {exc}')
    check(not args.summary_only, f'SUMMARY_ONLY 缺少匹配的断点 {name}，请使用相应表单完成推理')
    (out / 'complete.json').unlink(missing_ok=True)
    payload = compute()
    check(accepts(payload), f'Unexpected payload {name}')
    save_record(path, key, payload)
    return payload, False


def run_parts(out, args, config, paths=None, volume=None, f=None):
    identity = fingerprint(config)
    history_rows = config['history']
    by_fold = [list(history_rows[f'p2_f{i}_original']) for i in cv.FOLDS]

    def sampling():
        return [r for fold, cases in enumerate(by_fold) for case in cases
                for r in sample(fold, case, volume(case)[1])]

    samples, _ = recover(out, 'sampling', identity, args, sampling)
    check(len(samples) == 18 * 24, 'Expected 432 samples')
    for fold, cases in enumerate(by_fold):
        for case in cases:
            indices = {r['slice_idx'] for r in samples if r['case'] == case and r['fold'] == fold}
            check(len(indices) == 24, case)
    if not args.summary_only:
        cv.write_csv(out / 'sampled_slices.csv', samples)
    parts, cases = {}, []
    mids = list(MODELS) + ([INIT] if args.include_shared_init else [])
    progress = Progress('A', len(mids))
    for mid in mids:
        start = time.monotonic()
        fold = MODELS[mid][0] if mid != INIT else 0
        key = [identity, mid, fingerprint(samples)]
        data, cached = recover(out, 'A_' + mid, key, args,
                               lambda: part_a(mid, load_model(mid, paths[mid], f), by_fold[fold], samples, volume))
        parts[mid] = data
        progress.finish(mid, start, cached)

    jobs = {}
    for mid, old in history_rows.items():
        if mid in SETS[args.intervention_set]:
            jobs[mid] = conditions(mid)
        elif any(r['distant_rate'] is None for r in old.values()):
            jobs[mid] = ('normal',)
            cv.log(f'{mid} 缺少 Stage 1 远处误报，仅复现 normal 补齐该列。')
    progress = Progress('B', 6 * len(jobs))
    for mid, arms in jobs.items():
        model = None
        for case, old in history_rows[mid].items():
            start = time.monotonic()

            def compute():
                nonlocal model
                if model is None:
                    model = load_model(mid, paths[mid], f)
                return part_b(mid, model, case, volume, old, arms)

            def matches(rows):
                return (tuple(r['condition'] for r in rows) in (arms, conditions(mid))
                        and all(r['model_id'] == mid and r['case'] == case for r in rows))

            data, cached = recover(out, f'B_{mid}_{case}', [identity, mid, case], args, compute, matches)
            replay(mid, case, data[0], old)
            cases.extend(data)
            progress.finish(f'{mid}/{case}', start, cached)
        del model
    publish(out, samples, parts, history_rows, cases, args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--code', type=Path)
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--intervention-set', choices=SETS, default='decisive_6')
    parser.add_argument('--include-shared-init', action=argparse.BooleanOptionalAction, default=True)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--smoke-test', action='store_true')
    action.add_argument('--summary-only', action='store_true')
    args = parser.parse_args()
    runs = args.runs.expanduser().resolve()
    out = runs / OUTPUT
    check(not {P2_DIR, P4_DIR, OUTPUT}.intersection(runs.parts) and not out.is_symlink()
          and all((runs / name).resolve() != out for name in (P2_DIR, P4_DIR)), '独立输出目录')
    check(cv.digest(Path(cv.__file__)) == p4.P2_CONFIG['trainer_sha256']
          and cv.digest(Path(p4.__file__)) == P4_SHA, 'Protocol module SHA-256')
    script = cv.digest(Path(__file__))
    config_path = out / 'run_config.json'
    start = time.monotonic()
    with cv.runtime_lock(out), tempfile.TemporaryDirectory(prefix='p4_diag_') as tmp:
        if not args.smoke_test and out.exists():
            check(not any(p.is_symlink() for p in out.rglob('*')), 'Symlink in output directory')
        if args.summary_only:
            config = read_record(config_path, script)
            run_parts(out, args, config)
        else:
            check(args.code and args.data, '需要 --code 与 --data')
            data, code = args.data.resolve(), args.code.resolve()
            check(not {P2_DIR, P4_DIR, OUTPUT}.intersection(data.parts), '使用独立本地验证缓存')
            reference, paths = history(runs)
            groups, volume, f = prepare(data, code)
            check({c for r in reference.values() for c in r} == set(groups), 'OOF cases')
            hashes = stage_weights(paths, Path(tmp))
            paths[INIT] = data / 'shared_init.pth'
            if args.smoke_test:
                smoke_test(paths, reference, groups, volume, f)
            else:
                config = dict(script=script, seed=SEED, protocol=PROTOCOL, manifest=MANIFEST,
                              shared_init=cv.INIT_SHA256, weights=hashes, history=reference,
                              p2_history_digest=p4.HISTORY_DIGEST, p4_sha256=P4_SHA)
                out.mkdir(exist_ok=True)
                if config_path.exists():
                    check(read_record(config_path, script) == config, '诊断来源发生变化，拒绝混用旧断点')
                else:
                    check(not any(out.iterdir()), '非空目录缺少 run_config.json')
                    save_record(config_path, script, config)
                (out / 'records').mkdir(exist_ok=True)
                run_parts(out, args, config, paths, volume, f)
    cv.log(f'总耗时 {(time.monotonic() - start) / 60:.1f} min')


if __name__ == '__main__':
    main()
