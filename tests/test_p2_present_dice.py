"""CPU regression tests. Optionally point P2_REFERENCE_STAGE2 at the unmodified ZIP's run_stage2.py."""

import ast
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import nbformat
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import run_colab_3fold_cv as cv
import p2_fold0_diagnostics as diag

BOOK = ROOT / 'notebooks/LKA_Colab_P2_present_dice.ipynb'
CONFIG = dict(loss='present_div8', grad_accum_steps=1, grad_clip=None, trainer_sha256='fixture')


def legacy_reference(logits, target):
    # Same operations as the archived run_stage2.loss_fn, for standalone CPU CI.
    probs = logits.softmax(1)
    onehot = F.one_hot(target, 9).permute(0, 3, 1, 2).float()
    inter = (probs * onehot).sum((0, 2, 3))
    denom = (probs + onehot).sum((0, 2, 3))
    return .4 * F.cross_entropy(logits, target) + .6 * (1 - ((2 * inter + 1e-5) / (denom + 1e-5))[1:].mean())


def stage2_loss():
    if 'P2_REFERENCE_STAGE2' not in os.environ:
        return legacy_reference
    path = Path(os.environ['P2_REFERENCE_STAGE2'])
    func = next(n for n in ast.parse(path.read_text()).body if getattr(n, 'name', None) == 'loss_fn')
    namespace = {'F': F}
    exec(compile(ast.Module(body=[func], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace['loss_fn']


class LossTests(unittest.TestCase):
    def test_values_and_gradients(self):
        reference = stage2_loss()
        for labels in ([0, 3, 0, 3, 3, 0, 0, 0, 0], list(range(9)), [0] * 9):
            target = torch.tensor(labels).reshape(1, 3, 3)
            logits = torch.linspace(-2, 2, 81).reshape(1, 9, 3, 3).clone().requires_grad_()
            p = logits.softmax(1)
            present = sorted(set(labels) - {0})
            ce = F.cross_entropy(logits, target)
            old = reference(logits, target)
            for mode in cv.LOSSES:
                with self.subTest(labels=labels, mode=mode):
                    actual, metrics = cv.training_loss(logits, target, mode)
                    if mode == 'legacy':
                        expected = old
                    else:
                        terms = []
                        for c in present:
                            mask = target == c
                            terms.append(1 - (2 * (p[:, c] * mask).sum() + 1e-5)
                                         / ((p[:, c] + mask).sum() + 1e-5))
                        expected = .4 * ce + .6 * sum(terms) / (8 if mode == 'present_div8' else max(1, len(terms)))
                    torch.testing.assert_close(actual, expected, atol=1e-7, rtol=0)
                    torch.testing.assert_close(torch.autograd.grad(actual, logits)[0],
                                               torch.autograd.grad(expected, logits, retain_graph=True)[0],
                                               atol=1e-7, rtol=0)
                    self.assertLess(abs(metrics[3].item() - old.item()), 1e-7)
                    self.assertFalse(metrics.requires_grad)
                    if mode != 'legacy':
                        # Take the partial derivative at the probabilities, before softmax's channel coupling.
                        probs = p.detach().requires_grad_()
                        with patch.object(torch.Tensor, 'softmax', return_value=probs):
                            total, _ = cv.training_loss(logits, target, mode)
                        grad = torch.autograd.grad(total, probs)[0]
                        absent = sorted(set(range(1, 9)) - set(present))
                        self.assertEqual(grad[:, absent].count_nonzero().item(), 0)
                        if present:
                            self.assertGreater(grad[:, present].abs().sum().item(), 0)

    def test_absent_band_includes_both_endpoints(self):
        p = torch.tensor([.9, .09, 1e-6, 1e-4, 1e-8, 0., .01, .001, 1e-5]).reshape(1, 9, 1, 1)
        with patch.object(torch.Tensor, 'softmax', return_value=p):
            _, report = cv.training_loss(torch.zeros_like(p), torch.ones(1, 1, 1, dtype=torch.long), 'present_div8')
        self.assertEqual(report[4:].tolist(), [7, 3, 2])

    def test_optimizer_steps_rng_norms_and_partial_window(self):
        torch.manual_seed(11)
        batches = [dict(image=torch.randn(1, 2, 3, 3), label=torch.randint(9, (1, 1, 3, 3))) for _ in range(5)]
        for accum, clip in [(1, None), (3, .1)]:
            model = torch.nn.Sequential(torch.nn.BatchNorm2d(2), torch.nn.Dropout(.2), torch.nn.Conv2d(2, 9, 1))
            baseline = copy.deepcopy(model)
            opt, ref = [torch.optim.AdamW(m.parameters(), lr=3e-4) for m in (model, baseline)]
            state = torch.get_rng_state()
            with patch.object(torch.nn.utils, 'clip_grad_norm_', wraps=torch.nn.utils.clip_grad_norm_) as measure:
                metrics = cv.train_epoch(model, opt, batches, 'test', dict(loss='legacy', grad_accum_steps=accum,
                                                                          grad_clip=clip))
            self.assertEqual(measure.call_count, (len(batches) + accum - 1) // accum)
            rng_after = torch.get_rng_state()
            torch.set_rng_state(state)
            norms, old_losses = [], []
            baseline.train()
            baseline[0].eval()
            for start in range(0, len(batches), accum):
                ref.zero_grad(set_to_none=True)
                window = batches[start:start + accum]
                for batch in window:
                    old = legacy_reference(baseline(batch['image']), batch['label'][:, 0])
                    old_losses.append(float(old.detach()))
                    (old / len(window)).backward()
                norm = torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in baseline.parameters()]))
                norms.append(norm.item())
                if clip:
                    torch.nn.utils.clip_grad_norm_(baseline.parameters(), clip)
                ref.step()
            self.assertTrue(torch.equal(rng_after, torch.get_rng_state()))
            for name, weights in baseline.state_dict().items():
                torch.testing.assert_close(model.state_dict()[name], weights, rtol=0, atol=0)
            self.assertAlmostEqual(metrics['train_loss'], np.mean(old_losses))
            self.assertEqual(metrics['train_loss'], metrics['train_legacy_loss'])
            for key, expected in zip(('grad_norm_mean', 'grad_norm_median', 'grad_norm_p99', 'max_grad_norm',
                                      'grad_spike_ratio'), (np.mean(norms), np.median(norms),
                                      np.percentile(norms, 99), max(norms), max(norms) / np.median(norms))):
                self.assertAlmostEqual(metrics[key], expected)

    def test_validation_fp_counts_one_prediction(self):
        truth = np.array([[[1, 0, 0]], [[2, 2, 0]]])
        pred = np.array([[[1, 2, 3]], [[2, 1, 3]]])
        def counts(gt, labels):
            return np.bincount((9 * gt + labels).ravel(), minlength=81).reshape(9, 9)
        wrapper = SimpleNamespace(counts=counts, scores=lambda t: dict.fromkeys(cv.ORGANS, .5),
                                  dice=lambda t: np.ones(9) * .5)
        predict = Mock(return_value=pred)
        _, rows = cv.evaluate(torch.nn.Identity(), 'original', 2, {'fold': 0}, {'case': (None, truth)},
                              wrapper, SimpleNamespace(predict=predict), best=1.)
        predict.assert_called_once()
        self.assertEqual(rows[0]['volume_absent_fp_vox'], 2)
        self.assertAlmostEqual(rows[0]['slice_absent_fp_rate'], 4 / 3)
        self.assertNotIn('slice_absent_fp_rate', cv.METRICS)


class ProvenanceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_bundle_only_trainer_is_unlocked(self):
        data, code = self.root / 'data', self.root / 'code'
        (data / 'train_npz').mkdir(parents=True)
        listing = Path('official/2D/lists/lists_Synapse/train.txt')
        (code / listing).parent.mkdir(parents=True)
        (code / listing).write_bytes((ROOT / listing).read_bytes())
        names = (code / listing).read_text().splitlines()
        for name in names:
            (data / 'train_npz' / f'{name}.npz').touch()
        trainer = code / 'run_colab_3fold_cv.py'
        for path in [trainer] + [code / x for x in cv.WRAPPERS]:
            path.write_text(path.name)
        init = data / 'shared_init.pth'
        init.write_bytes(b'fixture')
        manifest = dict(schema_version=1, source_commit=cv.COMMIT, training_files=2211,
                        shared_init_sha256=cv.digest(init), patients=sorted({n.split('_')[0] for n in names}),
                        train_list_sha256=cv.digest(code / listing),
                        file_sizes={f'train_npz/{n}.npz': 0 for n in names},
                        code_sha256={n: cv.digest(code / n) for n in (*cv.WRAPPERS, trainer.name)})
        cv.write_json(data / 'p2_bundle_manifest.json', manifest)
        trainer.write_text('updated independently')
        with patch.object(cv, 'INIT_BYTES', 7), patch.object(cv, 'INIT_SHA256', cv.digest(init)):
            self.assertEqual(cv.verify_bundle(data, code)[0], names)
            for name in cv.WRAPPERS:
                (code / name).write_text('tampered')
                with self.assertRaisesRegex(ValueError, name):
                    cv.verify_bundle(data, code)
                (code / name).write_text(name)
            (data / 'train_npz' / f'{names[-1]}.npz').write_bytes(b'wrong')
            with self.assertRaisesRegex(ValueError, names[-1]):
                cv.verify_bundle(data, code)

    def test_output_identity_before_bundle_or_complete_skip(self):
        out = self.root / 'new'
        argv = ['trainer', '--out', str(out), '--code', 'unused', '--data', 'unused']
        with patch.object(sys, 'argv', argv), patch.object(cv, 'verify_bundle', side_effect=LookupError):
            with self.assertRaises(LookupError):
                cv.main()
        initial = (out / 'run_config.json').read_bytes()
        self.assertEqual(json.loads(initial), {**CONFIG, 'trainer_sha256': cv.digest(Path(cv.__file__))})
        for changes in (['--loss', 'legacy'], ['--grad-accum-steps', '4'], ['--grad-clip', '2']):
            with patch.object(sys, 'argv', argv + changes), self.assertRaisesRegex(ValueError, 'run_config'):
                cv.main()
        self.assertEqual((out / 'run_config.json').read_bytes(), initial)
        old = self.root / 'p2_3fold_cv_2026'
        with self.assertRaisesRegex(ValueError, '旧实验'):
            cv.configure_output(old, CONFIG)
        self.assertFalse(old.exists())
        with self.assertRaisesRegex(ValueError, '非空'):
            cv.configure_output(self.root, CONFIG)
        with self.assertRaisesRegex(ValueError, 'UNIT_CONFIG'):
            cv.read_completed(out, {}, 'original', CONFIG)
        spec = {'fold': 0}
        unit = out / 'fold_0/original'
        expected = cv.unit_config(spec, 'original', 'protocol', CONFIG)
        cv.bind_config(unit, 'UNIT_CONFIG.json', expected)
        torch.save({'unit': {**expected, 'loss': 'legacy'}}, unit / 'resume.pth')
        with self.assertRaisesRegex(ValueError, 'resume.pth'):
            cv.train_unit(unit, None, {}, spec, 'original', {}, '', 'protocol', CONFIG,
                          SimpleNamespace(torch=torch), None)
        self.assertTrue((unit / 'resume.pth').is_file())

    def test_protocol_order_and_fields(self):
        protocol = dict(missing_organs={'a': []}, folds=[dict(fold=i, train_cases=['a', 'b'], val_cases=['c'],
                        centers=['a_slice001', 'b_slice000'], shuffle_seed=2026 + i) for i in range(3)])
        reference = self.root / 'baseline.json'
        cv.write_json(reference, protocol)
        cv.verify_protocol(protocol, reference)
        for key, value in [('train_cases', ['b', 'a']), ('val_cases', ['b']), ('centers', ['b_slice000', 'a_slice001']),
                           ('shuffle_seed', 2026), ('missing_organs', {})]:
            old = copy.deepcopy(protocol)
            target = old if key == 'missing_organs' else old['folds'][2]
            target[key] = value
            cv.write_json(reference, old)
            with self.assertRaisesRegex(ValueError, key):
                cv.verify_protocol(protocol, reference)

    def test_interrupted_epoch_publication_resume_and_complete_reuse(self):
        spec = dict(fold=0, val_cases=['case'])
        directory = self.root / 'fold_0/original'
        batch = dict(image=torch.ones(1, 1, 3, 3), label=torch.arange(9).reshape(1, 1, 3, 3))

        def components(*args, **kwargs):
            model = torch.nn.Conv2d(1, 9, 1)
            opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=16, eta_min=1e-5)
            return model, None, None, [batch], opt, sched

        truth = np.arange(9).reshape(1, 3, 3)
        s = SimpleNamespace(torch=torch, counts=lambda gt, pred: np.diag(np.ones(9, dtype=int)),
                            scores=lambda t: dict.fromkeys(cv.ORGANS, 1.), dice=lambda t: np.ones(9))
        f = SimpleNamespace(predict=lambda *args: truth, hd95=lambda *args: 0.)
        args = (directory, self.root, {'case': []}, spec, 'original', {}, 'bundle', 'protocol', CONFIG, s, f)
        publish = cv.publish_history

        def interrupt(directory, history, best_epoch, **kwargs):
            if len(history) == 3:
                raise InterruptedError
            publish(directory, history, best_epoch, **kwargs)

        with (patch.object(cv, 'training_components', side_effect=components) as init,
              patch.object(cv, 'validation_volume', return_value=(None, truth)),
              patch.object(cv, 'rng_state', return_value={}), patch.object(cv, 'restore_rng') as restore,
              patch.object(cv, 'log')):
            with patch.object(cv, 'publish_history', side_effect=interrupt), self.assertRaises(InterruptedError):
                cv.train_unit(*args)
            checkpoint = torch.load(directory / 'resume.pth', weights_only=True)
            self.assertEqual(checkpoint['epoch'], 3)
            self.assertEqual(checkpoint['unit'], cv.read_json(directory / 'UNIT_CONFIG.json'))
            cv.train_unit(*args)
            restore.assert_called_once()
            self.assertTrue(cv.is_complete(directory))
            self.assertFalse((directory / 'resume.pth').exists())
            self.assertEqual(len(cv.read_json(directory / 'history.json')), 16)
            self.assertEqual(cv.read_csv(directory / 'best_validation.csv')[0]['volume_absent_fp_vox'], '0')
            cv.train_unit(*args)
            self.assertEqual(init.call_count, 2)


class NotebookTests(unittest.TestCase):
    def test_schema_and_code_cells(self):
        nb = nbformat.read(BOOK, as_version=4)
        nbformat.validate(nb)
        for cell in nb.cells:
            if cell.cell_type == 'code':
                ast.parse(cell.source)
        form = {}
        exec(nb.cells[1].source, form)
        self.assertEqual((form['GIT_REF'], form['FOLD'], form['MODE'], form['LOSS'], form['GRAD_ACCUM_STEPS'],
                          form['GRAD_CLIP']), ('codex/p2-present-dice', '0', 'all', 'present_div8', 1, 0.))
        self.assertNotEqual(form['BASELINE_SUBDIR'], form['OUT_SUBDIR'])

    def test_fetch_branch_and_commit(self):
        fetch = next(c.source for c in nbformat.read(BOOK, 4).cells if c.id == 'checkout-trainer')
        import hashlib
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            remote = root / 'source'
            subprocess.run(['git', 'init', '-q', '-b', 'codex/p2-present-dice', str(remote)], check=True)
            (remote / 'scripts').mkdir()
            for name in ('run_colab_3fold_cv.py', 'p2_fold0_diagnostics.py'):
                (remote / 'scripts' / name).write_text(name)
                subprocess.run(['git', '-C', str(remote), 'add', f'scripts/{name}'], check=True)
            subprocess.run(['git', '-C', str(remote), '-c', 'user.name=fixture', '-c', 'user.email=qa@example.org',
                            'commit', '-qm', 'fixture'], check=True)
            sha = subprocess.check_output(['git', '-C', str(remote), 'rev-parse', 'HEAD'], text=True).strip()
            env = dict(ROOT=root, GIT_REPO=str(remote), subprocess=subprocess, hashlib=hashlib)
            for ref in ['codex/p2-present-dice', sha]:
                exec(fetch, dict(env, GIT_REF=ref))
                actual = subprocess.check_output(['git', '-C', str(root / 'lka_repo'), 'rev-parse', 'HEAD'], text=True)
                self.assertEqual(actual.strip(), sha)

    def write_units(self, root, fold=0, cases=diag.CASES):
        for mode in diag.MODES:
            directory = root / f'fold_{fold}' / mode
            directory.mkdir(parents=True)
            history = []
            for e in range(1, 17):
                dice = .69 + min(12, e) * .002
                rows = [dict(case=c, fold=fold, epoch=e, mode=mode, macro_dice=dice, macro_hd95_vox=20,
                             organ_as_background=.18, slice_absent_fp_rate=.04) for c in cases]
                history.append(dict(epoch=e, train_legacy_loss=.33, train_ce_loss=.25, train_dice_loss=.15,
                                    train_loss=.19, absent_singularity_frac=.01, grad_spike_ratio=3, grad_norm_p99=1.5,
                                    val_dice=dice if e % 2 == 0 else None, validation=rows if e % 2 == 0 else []))
            cv.write_json(directory / 'history.json', history)
            cv.write_csv(directory / 'best_validation.csv', history[11]['validation'])
            (directory / 'STATUS.txt').write_text('COMPLETE')

    def test_all_fold_displays_follow_protocol(self):
        from IPython.display import Image, Markdown
        import pandas as pd

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = [list(diag.CASES), [f'case{i:04}' for i in range(101, 107)],
                     [f'case{i:04}' for i in range(201, 207)]]
            specs = [dict(fold=i, val_cases=patients) for i, patients in enumerate(cases)]
            for spec in specs:
                self.write_units(root, spec['fold'], spec['val_cases'])
            cv.write_json(root / 'cv_folds_protocol.json', {'folds': specs})
            cv.write_json(root / 'run_config.json', CONFIG)
            cv.write_json(root / 'cv_statistical_tests.json', {})
            with patch('IPython.display.display') as display, patch('builtins.print') as output:
                diag.show_folds(root, root / 'missing-baseline')
            shown = [call.args[0] for call in display.call_args_list]
            self.assertEqual([list(obj.index) for obj in shown if isinstance(obj, pd.DataFrame)
                              and obj.index.name == 'case'], cases)
            self.assertEqual(len([obj for obj in shown if isinstance(obj, Markdown)]), 3)
            self.assertEqual([Path(obj.filename).name for obj in shown if isinstance(obj, Image)],
                             [f'fold{i}_diagnostic_comparison.png' for i in range(3)])
            self.assertEqual([call.args for call in output.call_args_list if call.args[0] == 'Fold 0 判读'],
                             [('Fold 0 判读', 'A')])
            bad_spec = dict(fold=2, val_cases=cases[1])
            with self.assertRaisesRegex(ValueError, '六例病人'):
                diag.read_unit(root, 'original', bad_spec)

    def test_tables_plot_and_decisions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.write_units(root)
            new = {m: diag.read_unit(root, m) for m in diag.MODES}
            units = {(source, m): new[m] if source == 'new' else None for source in ('old', 'new') for m in diag.MODES}
            summary, pairs = diag.tables(units)
            self.assertEqual([r['best_epoch'] for r in summary if r['run'] == 'new'], [12, 12])
            self.assertEqual(len(pairs), 12)
            self.assertAlmostEqual(summary[-1]['ep16_slice_absent_fp_rate_pct'], 4)
            diag.draw_comparison(units, root / 'comparison.png')
            self.assertEqual((root / 'comparison.png').read_bytes()[:8], b'\x89PNG\r\n\x1a\n')
            self.assertEqual(diag.classify(new, CONFIG)[0], 'A')
            self.assertEqual(diag.classify(new, {**CONFIG, 'loss': 'legacy'})[0], '复测')
            self.assertEqual(diag.classify({**new, 'original': None}, CONFIG)[0], '待完成')
            for metrics, expected in [
                ({6: dict(val_dice=.61), 5: dict(grad_spike_ratio=11)}, 'B'),
                ({6: dict(val_dice=.61)}, '待复核'),
                ({6: dict(val_dice=.61, train_legacy_loss=.25, grad_spike_ratio=11)}, '待复核'),
                ({6: dict(val_dice=.61, grad_spike_ratio=11), 16: dict(val_dice=.59)}, 'D'),
            ]:
                fork = copy.deepcopy(new)
                for e, update in metrics.items():
                    fork['fusion3']['history'][e - 1].update(update)
                self.assertEqual(diag.classify(fork, CONFIG)[0], expected)
            for r in new['fusion3']['cases'][:4]:
                r['macro_dice'] = float(r['macro_dice']) - .03
            self.assertEqual(diag.classify(new, CONFIG)[0], 'C')
            path = root / 'fold_0/original/best_validation.csv'
            path.unlink()
            fallback = diag.read_unit(root, 'original')
            self.assertFalse(fallback['complete'])
            self.assertEqual(fallback['best_source'], 'history.json')


if __name__ == '__main__':
    unittest.main()
