"""CPU tests, no downloads, patient data, or pretrained weights."""
import ast
import copy
import json
import math
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import nbformat
import numpy as np
import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'official/2D')]
import run_colab_p4_fusion_ablation as p4
from networks.MaxViT_deform_LKA import MaxViT_deformableLKAFormer as Net, CrossSliceFeatureFusion

cv = p4.cv
torch.set_num_threads(3)


def test_full_network(tmp_path):
    torch.manual_seed(2026)
    x = torch.randn(1, 3, 224, 224)
    y = torch.randint(0, 9, (1, 224, 224))
    base = Net(input_mode='original', backbone_pretrain=False).eval()
    print('original', sum(p.numel() for p in base.parameters()))
    with torch.no_grad():
        original = base(x[:, 1:2])
        # Same B=3 encoder call as fusion3, while decoding only its center slice.
        hook = base.backbone.register_forward_hook(lambda m, args, ys: [y[1:2] for y in ys])
        matched = base(x.view(3, 1, 224, 224))
        hook.remove()
    torch.save(base.state_dict(), tmp_path / 'shared_init.pth')
    del base
    for mode, delta in zip(('fusion3', *p4.MODES), (0, -196608, 0, 16, 16)):
        torch.manual_seed(2026)
        net = Net(input_mode='fusion3', backbone_pretrain=False)
        if mode != 'fusion3':
            net = p4.adapt(net, mode, 0)
        missing, extra = net.load_state_dict(torch.load(tmp_path / 'shared_init.pth', weights_only=True), strict=False)
        assert not extra and missing and all(k.startswith('cross_slice_fusion.') for k in missing)
        total = sum(p.numel() for p in net.parameters())
        assert total == 103405841 + delta
        assert all(torch.count_nonzero(m.proj.weight) == 0 for m in net.cross_slice_fusion)
        with torch.no_grad():
            logits = net.eval()(x)
        if mode == 'fusion3':
            ref = logits
        error = (ref - logits).abs().max().item()
        assert error < 1e-6
        assert (logits - matched).abs().max() < 1e-6
        net.train()
        for layer in net.modules():
            if isinstance(layer, nn.modules.batchnorm._BatchNorm):
                layer.eval()
        loss, _ = cv.training_loss(net(x), y, 'present_div8')
        assert torch.isfinite(loss)
        loss.backward()
        missing_grad = []
        for name, p in net.named_parameters():
            if p.requires_grad:
                if p.grad is None:
                    missing_grad.append(name)
                else:
                    assert torch.isfinite(p.grad).all(), name
        if mode == 'fusion3':
            assert sum(p.numel() for n, p in net.named_parameters() if n in missing_grad) == 23059508
            inactive = set(missing_grad)
        else:
            assert {n for n, p in net.named_parameters() if not p.requires_grad} == inactive
            assert not missing_grad
        assert all(m.proj.weight.grad.abs().sum() > 0 for m in net.cross_slice_fusion)
        print(mode, 'total', total, 'delta', delta, 'max_abs_vs_fusion3', error,
              'max_abs_vs_original', float((logits - original).abs().max()),
              'loss', loss.item(), 'finite gradients', sum(p.numel() for p in net.parameters() if p.grad is not None))
        del net, layer, p, logits, loss


def test_weights_and_scale():
    x = torch.randn(2, 3, 24, 7, 7)
    src = CrossSliceFeatureFusion(24)
    nn.init.eye_(src.proj.weight.data[:, :, 0, 0])
    equal = p4.Fusion(src, False)
    torch.testing.assert_close(equal(x), x[:, 1] + src.value(x.mean(1)))
    stable = p4.Fusion(src, True)
    assert stable.temperature_scale().item() == 2
    assert torch.count_nonzero(stable.direction_bias) == 0
    with torch.no_grad():
        stable.logit_scale.fill_(1000.)
    assert stable.temperature_scale().item() == pytest.approx(10.)
    a = stable.attention(x)
    torch.testing.assert_close(a, stable.attention(x * 1e5), atol=3e-6, rtol=1e-5)
    with torch.no_grad():
        stable.direction_bias[0] += 1
    assert (stable.attention(x)[:, 0] > a[:, 0]).all()
    stable(x).square().mean().backward()
    assert stable.logit_scale.grad == 0 and stable.direction_bias.grad.abs().sum() > 0


def test_policy():
    x = torch.arange(3).view(1, 3, 1, 1).repeat(12000, 1, 1, 1)
    model = nn.Identity()
    policy = p4.SlicePolicy('fusion3_stable_drop', 1)
    model.register_forward_pre_hook(policy)
    initial = policy.rng.getstate()
    assert torch.equal(model.eval()(x), x) and policy.rng.getstate() == initial
    states = random.getstate(), np.random.get_state(), torch.get_rng_state()
    batch = model.train()(x)
    assert states[0] == random.getstate() and torch.equal(states[2], torch.get_rng_state())
    np.testing.assert_equal(states[1], np.random.get_state())
    unique, counts = batch.flatten(1).unique(dim=0, return_counts=True)
    assert unique.tolist() == [[0, 1, 1], [0, 1, 2], [1, 1, 1], [1, 1, 2]]
    np.testing.assert_allclose(counts.numpy() / len(x), [1/12, .75, 1/12, 1/12], atol=.01)
    after = policy.rng.getstate()
    replay = p4.SlicePolicy('fusion3_stable_drop', 1)
    assert torch.equal(replay(model, (x,))[0], batch)
    replay.rng.setstate(after)
    assert torch.equal(replay(model, (x,))[0], model(x))
    assert torch.equal(model.eval()(x), x)
    repeat = nn.Identity()
    repeat.register_forward_pre_hook(p4.SlicePolicy('repeat_trained', 0))
    assert torch.equal(repeat.train()(x), torch.ones_like(x))
    assert torch.equal(repeat.eval()(x), torch.ones_like(x))


def test_matches_stage1():
    nb = nbformat.read(ROOT / 'notebooks/LKA_Colab_P4_stage1_ceiling.ipynb', 4)
    metrics = next(c.source for c in nb.cells if c.id == 'metrics')
    scope = {'program': '', 'np': np, 'check': p4.check}
    exec(metrics, scope)
    exec(scope['program'], scope)
    rng = np.random.default_rng(4)
    gt = rng.integers(0, 4, (6, 63, 67), dtype=np.uint8)
    maps = {s: rng.random((len(gt), 3, s, s)) for s in p4.GRIDS}
    maps = {s: a / a.sum(1, keepdims=True) for s, a in maps.items()}
    gate = {s: np.concatenate([a[:, :1], a], 1) for s, a in maps.items()}
    ref = scope['gate_stats'](gt, scope['regions'](gt), gate, 'fake', 0)
    actual = p4.attention_stats(gt, maps)
    assert len(actual) == 20
    for a in actual:
        b, = [r for r in ref if (r['group'], r['grid']) == (a['group'], a['grid'])]
        for k in a.keys() - {'group'}:
            assert a[k] == pytest.approx(b[k], abs=1e-12)
    gt = np.zeros((12, 4, 4), np.uint8)
    gt[5:7, 0, 0] = 1
    pred = gt.copy()
    pred[[0, 1, 10, 11], 0, 0] = 1
    pred[0, 0, 1] = 2
    assert p4.distant_rate(gt, pred) == 1


def test_notebook(tmp_path):
    book = nbformat.read(ROOT / 'notebooks/LKA_Colab_P4_fusion_ablation.ipynb', 4)
    nbformat.validate(book)
    for c in book.cells:
        if c.cell_type == 'code':
            ast.parse(c.source, feature_version=(3, 10))
    scope = dict(WORK=tmp_path, checksum=lambda raw: p4.hashlib.sha256(raw).hexdigest(),
                 install_bytes=lambda path, raw: path.write_bytes(raw))
    exec(next(c.source for c in book.cells if c.id == 'worker'), scope)
    assert scope['TRAINER'].read_bytes() == Path(p4.__file__).read_bytes()
    assert cv.digest(Path(cv.__file__)) == p4.P2_CONFIG['trainer_sha256']
    assert cv.digest(ROOT / 'official/2D/networks/MaxViT_deform_LKA.py') == p4.BACKBONE


def test_thresholds():
    def rows(dice):
        return [dict(case=str(i).zfill(2), fold=i//6, macro_dice=dice, macro_hd95_vox=10.,
                     slice_absent_fp_rate=.1, distant_rate=.03,
                     **dict.fromkeys(cv.DICE_COLUMNS, .75)) for i in range(18)]
    data = dict(original=rows(.65), fusion3=rows(.7), equal3=rows(.75), fusion3_stable=rows(.76))
    data['fusion3_stable'].reverse()
    for i, r in enumerate(data['fusion3_stable']):
        r.update(macro_dice=.76 if i < 11 else .75 - .02/7,
                 macro_hd95_vox=11., left_kidney_dice=.745, right_kidney_dice=.745)
    pairs, summary, organs, contrasts = p4.paired_tables(data)
    result = summary[-1]
    assert result['reference'] == 'equal3' and result['passes']
    assert result['delta_pp'] == pytest.approx(.5)
    assert result['wins'] == 11 and result['positive_folds'] == 2
    assert result['loo_min_pp'] == pytest.approx(8/17)
    assert len(pairs) == 18 and len(organs) == 32 and contrasts
    for key, diff in [('macro_dice', -.0001), ('left_kidney_dice', -.001),
                      ('right_kidney_dice', -.001), ('macro_hd95_vox', .001)]:
        variant = copy.deepcopy(data)
        variant['fusion3_stable'][0][key] += diff
        assert not p4.paired_tables(variant)[1][-1]['passes']
    data['fusion3_stable'][0]['case'] = 'wrong'
    with pytest.raises(ValueError):
        p4.paired_tables(data)


class MiniNet(nn.Module):
    """Exercise the P2 loader and training loop with four actual fusion grids."""
    def __init__(self):
        super().__init__()
        self.input_mode = 'fusion3'
        self.cross_slice_fusion = nn.ModuleList(CrossSliceFeatureFusion(2) for _ in p4.GRIDS)
        self.head = nn.Conv2d(2, 9, 1)

    def forward(self, x):
        b = len(x)
        outputs = []
        for grid, layer in zip(p4.GRIDS, self.cross_slice_fusion):
            feat = torch.nn.functional.interpolate(x, size=(grid, grid))
            fused = layer(torch.stack((feat, feat.square()), 2))
            outputs.append(torch.nn.functional.interpolate(fused, size=x.shape[-2:]))
        return self.head(sum(outputs))


def test_training_and_resume(tmp_path, monkeypatch):
    torch.manual_seed(123)
    torch.save(MiniNet().head.state_dict(prefix='head.'), tmp_path / 'shared_init.pth')
    mode = 'fusion3_stable_drop'
    spec = dict(fold=0, val_cases=['toy'], shuffle_seed=2026, centers=['a', 'b'])
    gt = np.arange(3 * 6 * 6, dtype=np.uint8).reshape(3, 6, 6) % 9
    images = torch.randn(3, 3, 6, 6)
    dataset = [dict(image=x, label=torch.tensor(y)[None]) for x, y in zip(images, gt)]
    monkeypatch.setattr(cv, 'validation_volume', lambda *args: (images, gt))
    monkeypatch.setattr(torch.cuda, 'get_rng_state', lambda: torch.zeros(1))
    monkeypatch.setattr(torch.cuda, 'set_rng_state', lambda _: None)
    rng = SimpleNamespace(state={})
    ia = SimpleNamespace(seed=lambda _: None, random=SimpleNamespace(get_global_rng=lambda: rng))

    def dice(table):
        return 2 * np.diag(table) / (table.sum(0) + table.sum(1))

    def predict(model, x, shape, m):
        assert m == 'fusion3' and not model.training
        with torch.no_grad():
            return model(x).argmax(1).numpy()

    s = SimpleNamespace(torch=torch, ia=ia, iaa=SimpleNamespace(Affine=lambda **_: SimpleNamespace(random_state=rng)),
                        train_data=lambda mode, aug: dataset, dice=dice,
                        scores=lambda table: dict(zip(cv.ORGANS, dice(table)[1:])),
                        counts=lambda a, b: np.bincount((9*a+b).ravel(), minlength=81).reshape(9, 9))
    f = SimpleNamespace(load_model=lambda m: MiniNet(), predict=predict, hd95=lambda a, b: 2.)
    config = dict(p4.P2_CONFIG)
    args = (config, spec, mode, tmp_path, {'toy': []}, {'a': 0, 'b': 1}, s, f)
    full, split = tmp_path/'full', tmp_path/'split'
    p4.train_unit(full, *args)
    original = cv.train_epoch

    def interrupt(*a, **kwargs):
        if a[3].endswith('epoch 8'):
            raise RuntimeError('synthetic disconnect')
        return original(*a, **kwargs)

    monkeypatch.setattr(cv, 'train_epoch', interrupt)
    with pytest.raises(RuntimeError, match='synthetic disconnect'):
        p4.train_unit(split, *args)
    assert not cv.is_complete(split)
    monkeypatch.setattr(cv, 'train_epoch', original)
    p4.train_unit(split, *args)
    assert cv.is_complete(split) and not (split/'resume.pth').exists()
    p4.train_unit(split, *args)
    for name in ('history.json', 'diagnostics_epoch16.json', 'toy.npz'):
        assert cv.digest(full/name) == cv.digest(split/name)
    weights = [torch.load(d/'last_epoch16_model.pth', weights_only=True) for d in (split, full)]
    torch.testing.assert_close(*weights, atol=0, rtol=0)
    with np.load(split/'toy.npz') as masks:
        assert set(masks.files) == {'real', 'repeat'}
        assert all(x.dtype == np.uint8 and x.shape == gt.shape for x in masks.values())
    diag = cv.read_json(split/'diagnostics_epoch16.json')
    assert diag['primary'] == 'real' and len(diag['patients'][0]['attention']['real']) == 20
    (split/'toy.npz').write_bytes(b'bad')
    with pytest.raises(ValueError, match='Corrupt result'):
        p4.train_unit(split, *args)


def test_six_mode_report(tmp_path, monkeypatch):
    # Use miniature endpoint files and synthetic attention, no weights or patient data.
    source, out = tmp_path/'p2', tmp_path/'p4'
    source.mkdir()
    out.mkdir()
    spec = {'folds': [dict(fold=i, val_cases=[f'toy{j:02d}' for j in range(i*6, (i+1)*6)])
                      for i in range(3)]}
    cv.write_json(source/'run_config.json', p4.P2_CONFIG)
    expected = {}
    for m, score in zip(cv.MODES, (.7, .71)):
        serial = []
        for fold in spec['folds']:
            d = source / f"fold_{fold['fold']}" / m
            d.mkdir(parents=True)
            cv.write_json(d/'UNIT_CONFIG.json', cv.unit_config(fold, m, p4.PROTOCOL, p4.P2_CONFIG))
            (d/'STATUS.txt').write_text('COMPLETE')
            rows = []
            for c in fold['val_cases']:
                r = dict(mode=m, case=c, epoch=16, fold=fold['fold'], **dict.fromkeys(p4.METRICS, score))
                rows.append(r)
                serial.append([c, fold['fold'], *[f'{score:.10f}' for _ in p4.METRICS]])
            cv.write_csv(cv.evaluation_path(d, 16), rows)
        expected[m] = p4.hashlib.sha256(json.dumps(serial).encode()).hexdigest()
    monkeypatch.setattr(p4, 'HISTORY_DIGEST', expected)
    baseline = p4.historical(source, spec)
    stage = tmp_path/'p4_stage1_ceiling_v1'
    stage.mkdir()
    path = stage/'patients.csv'
    cv.write_csv(path, [dict(case=r['case'], fold=r['fold'], original_dice=.7, original_hd=.7,
                             original_absent_fp_rate=.7, original_distant_rate=.08, real_dice=.71,
                             real_hd=.71, real_absent_fp_rate=.71, real_distant_rate=.09)
                        for r in baseline['original']])
    monkeypatch.setattr(p4, 'STAGE1_PATIENTS', cv.digest(path))

    def fake_unit(directory, unit, fold, mode):
        scores, people = [], []
        for case in fold['val_cases']:
            row = dict(case=case, fold=fold['fold'], mode=mode, **dict.fromkeys(p4.REPORT, .73))
            scores.append(row)
            stats = [dict(group='agree1', grid=7, entropy_mean=1., matched_minus_unmatched=.1,
                          fusion_max_abs=2.)]
            people.append(dict(case=case, scores=dict(real=row, repeat=row),
                               attention=dict(real=stats, repeat=stats),
                               real_minus_repeat=dict.fromkeys(p4.REPORT, 0.)))
        return scores, people

    monkeypatch.setattr(cv, 'is_complete', lambda _: True)
    monkeypatch.setattr(p4, 'completed', fake_unit)
    p4.summarize(out, source, spec, {}, baseline)
    assert len(cv.read_csv(out/'paired_18cases.csv')) == 18
    assert len(cv.read_csv(out/'organs.csv')) == 48
    assert len(cv.read_csv(out/'real_vs_repeat.csv')) == 72
    assert len(cv.read_csv(out/'summary.csv')) == 6
    assert cv.read_json(out/'decision.json')['reference'] == 'equal3'
    assert cv.read_json(out/'decision.json')['complete']
    # Execute both result cells if the local environment includes Colab's display dependencies.
    pytest.importorskip('pandas')
    pytest.importorskip('IPython')
    scope = dict(OUT=out, unit=tmp_path, json=json)
    book = nbformat.read(ROOT / 'notebooks/LKA_Colab_P4_fusion_ablation.ipynb', 4)
    for c in book.cells:
        if c.id in ('diagnose', 'report'):
            exec(c.source, scope)


@pytest.mark.parametrize('fold,mode', [('0', 'equal3'), ('all', 'repeat_trained'),
                                      ('1', 'all'), ('all', 'all')])
def test_colab_batch(tmp_path, fold, mode):
    book = nbformat.read(ROOT / 'notebooks/LKA_Colab_P4_fusion_ablation.ipynb', 4)
    cells = {c.id: c.source for c in book.cells}
    for key in ('FOLD', 'MODE'):
        assert '"all"' in next(line for line in cells['drive'].splitlines() if line.startswith(key + ' ='))
    calls = []
    scope = dict(OUT=tmp_path, CODE=tmp_path, DATA=tmp_path, DRIVE=tmp_path, TRAINER='p4.py',
                 python='python', SMOKE=True, SUMMARY_ONLY=False, FOLD=fold, MODE=mode,
                 run=lambda *args: calls.append(args))
    for name, marker in [('equal3', 'STATUS.txt'), ('repeat_trained', 'resume.pth')]:
        folder = tmp_path / 'fold_0' / name
        folder.mkdir(parents=True)
        (folder / marker).touch()
    exec(cells['train'], scope)
    jobs = [(str(i), m) for i in cv.FOLDS for m in p4.MODES
            if fold in ('all', str(i)) and mode in ('all', m)]
    assert [(a[a.index('--fold')+1], a[a.index('--mode')+1]) for a in calls if '--smoke' not in a] == jobs
    assert [(a[-4], a[-2]) for a in calls if '--smoke' in a] == [
        job for job in jobs if job not in [('0', 'equal3'), ('0', 'repeat_trained')]]
    calls.clear()
    scope['SUMMARY_ONLY'] = True
    exec(cells['train'], scope)
    assert len(calls) == 1 and calls[0][-1] == '--summary-only'
