"""P3 官方 12 例独立测试集预注册终验全套本地 CPU 单元测试。"""

import ast
from collections import Counter
import copy
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import random
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import zipfile

import h5py
from medpy.metric import binary
import nbformat
import numpy as np
import pandas as pd
from scipy import stats
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))

import run_colab_3fold_cv as cv
import run_colab_p3_test12 as p3

NOTEBOOK = ROOT / 'notebooks/LKA_Colab_P3_official_test12.ipynb'
GUIDE = ROOT / 'docs/P3_OFFICIAL_TEST12_EXPERIMENT_GUIDE.md'
SCRIPT = ROOT / 'scripts/run_colab_p3_test12.py'


def strict_hd95(gt, pred):
    return float(binary.hd95(pred, gt)) if np.any(pred) else float(np.linalg.norm(gt.shape))


def upstream_calculate_metric_percase():
    """直接从锁定的 official/2D/utils.py 解析 calculate_metric_percase，避免导入 CUDA 依赖栈。"""
    source = ROOT / 'official/2D/utils.py'
    tree = ast.parse(source.read_text(encoding='utf-8'))
    fn_node = next(node for node in tree.body if getattr(node, 'name', '') == 'calculate_metric_percase')
    namespace = {'metric': SimpleNamespace(binary=binary)}
    exec(compile(ast.Module(body=[fn_node], type_ignores=[]), str(source), 'exec'), namespace)
    return namespace['calculate_metric_percase']


class FakeAugmenter:
    def __init__(self, rotate, translate_percent, seed):
        self.rotate = rotate
        self.translate_percent = translate_percent
        self.rng = np.random.RandomState(seed)
        self.random_state = SimpleNamespace(state=self.rng.get_state())

    def draw_angle(self):
        self.rng.set_state(self.random_state.state)
        val = float(self.rng.uniform(self.rotate[0], self.rotate[1]))
        self.random_state.state = self.rng.get_state()
        return val


class SyntheticTrainDataset(torch.utils.data.Dataset):
    def __init__(self, data_dir, names, mode, augmentation):
        self.data_dir = data_dir
        self.names = names
        self.mode = mode
        self.augmentation = augmentation

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        name = self.names[idx]
        angle = self.augmentation.draw_angle()
        with np.load(self.data_dir / 'train_npz' / f'{name}.npz', allow_pickle=False) as item:
            img = torch.from_numpy(item['image'].astype(np.float32))
            lbl = torch.from_numpy(item['label'].astype(np.int64))
        channels = 3 if self.mode == 'fusion3' else 1
        x = img.unsqueeze(0).repeat(channels, 1, 1) + 0.001 * angle
        return {'image': x, 'label': lbl.unsqueeze(0), 'name': name, 'angle': angle}


class TinySegModel(torch.nn.Module):
    def __init__(self, mode):
        super().__init__()
        in_ch = 3 if mode == 'fusion3' else 1
        self.bn = torch.nn.BatchNorm2d(4)
        self.stem = torch.nn.Conv2d(1, 4, kernel_size=1)
        if mode == 'fusion3':
            self.cross_slice_fusion = torch.nn.Conv2d(in_ch, 1, kernel_size=1)
        self.head = torch.nn.Conv2d(4, 9, kernel_size=1)

    def forward(self, x):
        if hasattr(self, 'cross_slice_fusion'):
            x = self.cross_slice_fusion(x)
        return self.head(self.bn(self.stem(x)))


def build_fake_runtime(data_dir, code_dir, train_names):
    """提供可在纯 CPU 上完整跑通冒烟、16 轮训练、RNG 快照与 3D 推理的轻量运行时桩。"""
    global_rng = SimpleNamespace(state=('ia_global', 2026))

    def ia_seed(seed):
        global_rng.state = ('ia_global', int(seed))

    def load_slice(name):
        with np.load(data_dir / 'train_npz' / f'{name}.npz', allow_pickle=False) as source:
            raw_img = source['image'].astype(np.float32)
            raw_lbl = source['label'].astype(np.uint8)
        img = np.zeros((512, 512), dtype=np.float32)
        lbl = np.zeros((512, 512), dtype=np.uint8)
        img[:raw_img.shape[0], :raw_img.shape[1]] = raw_img
        lbl[:raw_lbl.shape[0], :raw_lbl.shape[1]] = raw_lbl
        return img, lbl

    def prepared(volume):
        # 将任意 (Z, H, W) 转为协议规定的 (Z, 224, 224) float32 连续数组。
        z = volume.shape[0]
        out = np.zeros((z, 224, 224), dtype=np.float32)
        h = min(224, volume.shape[1])
        w = min(224, volume.shape[2])
        out[:, :h, :w] = volume[:, :h, :w]
        return out

    def predict(model, images, out_hw, mode):
        model.eval()
        z = len(images)
        preds = np.zeros((z, out_hw[0], out_hw[1]), dtype=np.int64)
        ph = min(8, images.shape[1], out_hw[0])
        pw = min(8, images.shape[2], out_hw[1])
        in_ch = 3 if mode == 'fusion3' else 1
        with torch.no_grad():
            for idx in range(z):
                patch = torch.from_numpy(np.array(images[idx, :ph, :pw], dtype=np.float32, copy=True))
                x = patch.unsqueeze(0).unsqueeze(0).repeat(1, in_ch, 1, 1)
                logits = model(x)
                preds[idx, :ph, :pw] = torch.argmax(logits.softmax(dim=1), dim=1).squeeze(0).numpy()
        return preds

    s = SimpleNamespace(
        torch=torch,
        NAMES=('background', *cv.ORGANS),
        LISTS=code_dir / p3.LIST_DIR,
        NPZ=data_dir / 'train_npz',
        ia=SimpleNamespace(seed=ia_seed, random=SimpleNamespace(get_global_rng=lambda: global_rng)),
        iaa=SimpleNamespace(Affine=FakeAugmenter),
        train_data=lambda mode, aug: SyntheticTrainDataset(data_dir, train_names, mode, aug),
        load_slice=load_slice,
    )
    f = SimpleNamespace(
        load_model=TinySegModel,
        prepared=prepared,
        predict=predict,
        hd95=strict_hd95,
    )
    return s, f


class MockBundleMixin:
    def create_mock_bundle(self, root, *, slice_hw=(4, 4)):
        data = root / 'data'
        code = root / 'code'
        lists = code / p3.LIST_DIR
        lists.mkdir(parents=True)
        for fname in ('train.txt', 'test_vol.txt'):
            (lists / fname).write_bytes((ROOT / p3.LIST_DIR / fname).read_bytes())
        train_names = (lists / 'train.txt').read_text(encoding='utf-8').splitlines()

        train_dir = data / 'train_npz'
        train_dir.mkdir(parents=True)
        grid = (np.arange(slice_hw[0] * slice_hw[1], dtype=np.uint8).reshape(slice_hw) % 9)
        template = root / 'template_slice.npz'
        np.savez_compressed(template, image=grid.astype(np.float32) / 8.0, label=grid)
        for name in train_names:
            os.link(template, train_dir / f'{name}.npz')

        sizes = {f'train_npz/{name}.npz': template.stat().st_size for name in train_names}
        template_sha = cv.digest(template)
        hashes = {f'train_npz/{name}.npz': template_sha for name in train_names}

        test_dir = data / 'test_vol_h5'
        test_dir.mkdir()
        for idx, case in enumerate(p3.TEST_CASES):
            h5_path = test_dir / f'{case}.npy.h5'
            vol_label = np.stack([grid, np.roll(grid, idx + 1, axis=0)]).astype(np.uint8)
            if idx == 0:
                # 模拟测试病例整例缺失 gallbladder (class 2)，以检验双口径缺失器官追踪。
                vol_label[vol_label == 2] = 0
            vol_image = vol_label.astype(np.float32) / 8.0
            with h5py.File(h5_path, 'w') as h5:
                h5.create_dataset('image', data=vol_image)
                h5.create_dataset('label', data=vol_label)
            member = f'test_vol_h5/{case}.npy.h5'
            sizes[member] = h5_path.stat().st_size
            hashes[member] = cv.digest(h5_path)

        # 生成与 TinySegModel('original') 完全匹配的 shared_init.pth。
        torch.manual_seed(p3.SEED)
        base_model = TinySegModel('original')
        init_path = data / 'shared_init.pth'
        torch.save(base_model.state_dict(), init_path)
        sizes['shared_init.pth'] = init_path.stat().st_size
        hashes['shared_init.pth'] = cv.digest(init_path)

        code_hashes = {}
        for wrapper in cv.WRAPPERS:
            w_path = code / wrapper
            w_path.write_text(f'# locked {wrapper}\n', encoding='utf-8')
            code_hashes[wrapper] = cv.digest(w_path)
        old_trainer = code / 'run_colab_3fold_cv.py'
        old_trainer.write_text('# archived p2 trainer\n', encoding='utf-8')
        code_hashes['run_colab_3fold_cv.py'] = '0' * 64  # 验证新脚本跳过旧 trainer 哈希限制

        manifest = {
            'schema_version': 1,
            'source_commit': cv.COMMIT,
            'training_files': 2211,
            'test_h5_files': 12,
            'patients': list(p3.TRAIN_CASES),
            'shared_init_sha256': hashes['shared_init.pth'],
            'train_list_sha256': cv.digest(lists / 'train.txt'),
            'code_sha256': code_hashes,
            'file_sizes': sizes,
            'file_sha256': hashes,
        }
        cv.write_json(data / p3.MANIFEST_NAME, manifest)
        return data, code, train_names, manifest


class BundleAndIsolationTests(unittest.TestCase, MockBundleMixin):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data, self.code, self.train_names, self.manifest = self.create_mock_bundle(self.root)
        init_size = self.manifest['file_sizes']['shared_init.pth']
        init_sha = self.manifest['file_sha256']['shared_init.pth']
        patcher = patch.multiple(cv, INIT_BYTES=init_size, INIT_SHA256=init_sha)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_verify_bundle_checks_all_12_test_h5_sizes_hashes_and_disjoint_cases(self):
        names, groups, manifest, test_cases = p3.verify_bundle(self.data, self.code)
        self.assertEqual(len(names), 2211)
        self.assertEqual(set(groups), set(p3.TRAIN_CASES))
        self.assertEqual(test_cases, list(p3.TEST_CASES))
        self.assertEqual(set(groups).intersection(test_cases), set())

        # 逐个测试全部 12 个 test_vol_h5/*.npy.h5 的字节截断（大小异常）与单比特翻转（SHA256 异常）。
        for case in p3.TEST_CASES:
            h5_path = self.data / 'test_vol_h5' / f'{case}.npy.h5'
            raw = h5_path.read_bytes()
            with self.subTest(case=case):
                h5_path.write_bytes(raw[:-1])
                with self.assertRaisesRegex(ValueError, f'大小.*{case}'):
                    p3.verify_bundle(self.data, self.code)
                h5_path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 0x01]))
                with self.assertRaisesRegex(ValueError, f'SHA256.*{case}'):
                    p3.verify_bundle(self.data, self.code)
                h5_path.write_bytes(raw)

        # 额外未知 H5 文件必须被拦截。
        extra = self.data / 'test_vol_h5/case9999.npy.h5'
        extra.write_bytes(b'rogue')
        with self.assertRaisesRegex(ValueError, '12'):
            p3.verify_bundle(self.data, self.code)
        extra.unlink()

        # 训练集与测试集病人 ID 重叠、重复或数量不对必须被拦截。
        test_list_path = self.code / p3.LIST_DIR / 'test_vol.txt'
        original_text = test_list_path.read_text(encoding='utf-8')
        for bad_cases, pattern in (
            ([*p3.TEST_CASES[:-1], p3.TRAIN_CASES[0]], '交集'),
            ([*p3.TEST_CASES[:-1], p3.TEST_CASES[0]], '12'),
            (list(p3.TEST_CASES[:-1]), '12'),
            ([*p3.TEST_CASES[:-1], 'case9999'], '12'),
        ):
            test_list_path.write_text('\n'.join(bad_cases) + '\n', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, pattern):
                p3.verify_bundle(self.data, self.code)
        test_list_path.write_text(original_text, encoding='utf-8')

    def test_protocol_locks_576_sorted_centers_and_paired_seed_alignment(self):
        _, groups, manifest, test_cases = p3.verify_bundle(self.data, self.code, include_test_h5=False)
        protocol = p3.make_protocol(self.data, groups, manifest, test_cases=test_cases)
        self.assertEqual(protocol['steps_per_epoch'], 576)
        self.assertEqual(protocol['optimizer_steps_per_arm'], 9216)
        self.assertEqual(len(protocol['centers']), 576)
        self.assertEqual(protocol['centers'], sorted(set(protocol['centers'])))
        self.assertEqual(
            Counter(name.split('_')[0] for name in protocol['centers']),
            dict.fromkeys(p3.TRAIN_CASES, 32),
        )

        # 验证全部 4 个单元在每步看到完全相同的切片序列与仿射变换参数。
        s, f = build_fake_runtime(self.data, self.code, self.train_names)
        index = {name: i for i, name in enumerate(self.train_names)}
        sequences = {}
        init_models = {}
        for arm_name, (mode, _) in zip(p3.ARM_NAMES, p3.ARMS):
            model, _, _, loader, _, _ = p3.training_components(
                s, f, mode, protocol, index, init=self.data / 'shared_init.pth',
            )
            init_models[arm_name] = {k: v.clone() for k, v in model.state_dict().items()}
            it = iter(loader)
            batches = [next(it) for _ in range(10)]
            sequences[arm_name] = [(b['name'][0], round(float(b['angle'][0]), 8)) for b in batches]

        self.assertEqual(sequences['original__legacy'], sequences['original__present_div8'])
        self.assertEqual(sequences['original__legacy'], sequences['fusion3__legacy'])
        self.assertEqual(sequences['original__legacy'], sequences['fusion3__present_div8'])
        for key in init_models['original__legacy']:
            self.assertTrue(torch.equal(init_models['original__legacy'][key], init_models['original__present_div8'][key]))
        for key in init_models['fusion3__legacy']:
            self.assertTrue(torch.equal(init_models['fusion3__legacy'][key], init_models['fusion3__present_div8'][key]))

    def test_smoke_and_epochs_1_to_16_never_touch_test_vol_h5(self):
        """将 test_vol_h5 设为 000 权限不可读并监控 h5py.File，验证冒烟与 16 轮训练完全不访问测试集。"""
        out = self.root / 'runs/p3_official_test12_2026'
        test_h5_dir = self.data / 'test_vol_h5'
        s, f = build_fake_runtime(self.data, self.code, self.train_names)

        # 为了快速跑完真实 16 轮控制流，将每个病例保留 2 张中心切片（共 36 步/轮），其余路径完全真实。
        real_make_protocol = p3.make_protocol

        def fast_protocol(data, groups, manifest, test_cases=p3.TEST_CASES):
            proto = real_make_protocol(data, groups, manifest, test_cases=test_cases)
            short_centers = sorted(name for case in p3.TRAIN_CASES for name in proto['centers'] if name.startswith(case))
            picked = []
            for case in p3.TRAIN_CASES:
                picked.extend([n for n in short_centers if n.startswith(case)][:2])
            proto['centers'] = picked
            proto['steps_per_epoch'] = len(picked)
            proto['optimizer_steps_per_arm'] = len(picked) * p3.EPOCHS
            return proto

        h5_opens = []
        real_h5_file = h5py.File

        def tracked_h5_file(file_obj, mode='r', *args, **kwargs):
            if mode == 'r':
                h5_opens.append((str(file_obj), (out / 'fusion3__present_div8' / p3.FINAL_WEIGHTS).is_file()))
            return real_h5_file(file_obj, mode, *args, **kwargs)

        test_h5_dir.chmod(0o000)
        try:
            with (
                patch.object(p3, 'load_runtime', return_value=(s, f)),
                patch.object(p3, 'make_protocol', side_effect=fast_protocol),
                patch.object(h5py, 'File', side_effect=tracked_h5_file),
            ):
                # 1. 冒烟测试：即使 test_vol_h5 权限为 000 不可访问，也必须 100% 通过！
                p3.main(['--data', str(self.data), '--code', str(self.code), '--out', str(out), '--smoke'])
                self.assertEqual(h5_opens, [])
                self.assertFalse((self.data / 'test_resized').exists())
                # 冒烟应仅在最短训练病例（case0031 之前按切片数最少的训练病人）上建立 val_resized 缓存。
                shortest_case = min(
                    sorted(set(n.split('_')[0] for n in self.train_names)),
                    key=lambda c: sum(1 for n in self.train_names if n.startswith(c)),
                )
                self.assertTrue((self.data / 'val_resized' / f'{shortest_case}_images.npy').is_file())

                # 2. 正式运行第 1–16 轮训练：训练期完全不碰 test_vol_h5，直到 final_epoch16_model.pth 落盘后首次进入 evaluate_final 才因 000 权限报错！
                with self.assertRaises((PermissionError, ValueError)):
                    p3.main([
                        '--data', str(self.data), '--code', str(self.code),
                        '--out', str(out), '--arm', 'fusion3__present_div8',
                    ])
                unit_dir = out / 'fusion3__present_div8'
                self.assertTrue((unit_dir / p3.FINAL_WEIGHTS).is_file())
                self.assertTrue((unit_dir / p3.FINAL_SEAL).is_file())
                self.assertEqual(len(cv.read_json(unit_dir / 'history.json')), 16)
                self.assertEqual(h5_opens, [])

            # 3. 恢复 test_vol_h5 只读权限后重跑：无需重训，直接用已落盘的 final_epoch16_model.pth 对 12 例执行唯一一次推理！
            test_h5_dir.chmod(0o555)
            with (
                patch.object(p3, 'load_runtime', return_value=(s, f)),
                patch.object(p3, 'make_protocol', side_effect=fast_protocol),
                patch.object(h5py, 'File', side_effect=tracked_h5_file),
            ):
                p3.main([
                    '--data', str(self.data), '--code', str(self.code),
                    '--out', str(out), '--arm', 'fusion3__present_div8',
                ])
        finally:
            test_h5_dir.chmod(0o755)

        # 验证所有 12 次 H5 读取均发生在 final_epoch16_model.pth 落盘之后，且每例仅读取 1 次。
        self.assertEqual(len(h5_opens), 12)
        self.assertTrue(all(after_final for _, after_final in h5_opens))
        self.assertTrue(cv.is_complete(unit_dir))
        self.assertFalse((unit_dir / 'resume.pth').exists())
        for case in p3.TEST_CASES:
            pred_npz = unit_dir / 'predictions' / f'{case}_pred.npz'
            self.assertTrue(pred_npz.is_file())
            with np.load(pred_npz, allow_pickle=False) as saved:
                self.assertEqual(saved['prediction'].dtype, np.uint8)
                self.assertEqual(saved['prediction'].shape, (2, 4, 4))

    def test_checkpoint_resume_evaluation_resume_and_tamper_protection(self):
        out = self.root / 'runs/p3_resume_qa'
        s, f = build_fake_runtime(self.data, self.code, self.train_names)
        real_make_protocol = p3.make_protocol

        def fast_protocol(data, groups, manifest, test_cases=p3.TEST_CASES):
            proto = real_make_protocol(data, groups, manifest, test_cases=test_cases)
            picked = [n for c in p3.TRAIN_CASES for n in proto['centers'] if n.startswith(c)][:36]
            proto['centers'] = sorted(picked)
            proto['steps_per_epoch'] = len(picked)
            proto['optimizer_steps_per_arm'] = len(picked) * p3.EPOCHS
            return proto

        # 模拟在第 5 轮提交后断连，恢复后与连续跑完 16 轮对比确定性一致性。
        real_train_epoch = cv.train_epoch
        calls = {'count': 0}

        def interrupt_after_ep5(*args, **kwargs):
            calls['count'] += 1
            if calls['count'] == 6:
                raise InterruptedError('simulated Colab disconnect at epoch 6')
            return real_train_epoch(*args, **kwargs)

        with (
            patch.object(p3, 'load_runtime', return_value=(s, f)),
            patch.object(p3, 'make_protocol', side_effect=fast_protocol),
        ):
            with patch.object(cv, 'train_epoch', side_effect=interrupt_after_ep5):
                with self.assertRaises(InterruptedError):
                    p3.main(['--data', str(self.data), '--code', str(self.code), '--out', str(out), '--arm', 'original__legacy'])

            unit_dir = out / 'original__legacy'
            self.assertTrue((unit_dir / 'resume.pth').is_file())
            self.assertEqual(len(cv.read_json(unit_dir / 'history.json')), 5)

            # 篡改 p3_protocol.json 必须被立即拦截。
            proto_path = out / 'p3_protocol.json'
            orig_proto = cv.read_json(proto_path)
            cv.write_json(proto_path, {**orig_proto, 'epochs': 20})
            with self.assertRaisesRegex(ValueError, 'p3_protocol.json'):
                p3.main(['--data', str(self.data), '--code', str(self.code), '--out', str(out), '--arm', 'original__legacy'])
            cv.write_json(proto_path, orig_proto)

            # 模拟在终权重提交后、评估到第 4 例测试病人时再次断连，验证恢复后已推理的 3 例不重复跑 GPU 推理。
            predict_calls = []
            real_predict = f.predict

            def interrupt_mid_eval(model, images, out_hw, mode):
                predict_calls.append(len(predict_calls) + 1)
                if len(predict_calls) == 4:
                    raise InterruptedError('simulated disconnect during test evaluation')
                return real_predict(model, images, out_hw, mode)

            with patch.object(f, 'predict', side_effect=interrupt_mid_eval):
                with self.assertRaises(InterruptedError):
                    p3.main(['--data', str(self.data), '--code', str(self.code), '--out', str(out), '--arm', 'original__legacy'])

            self.assertTrue((unit_dir / p3.FINAL_WEIGHTS).is_file())
            self.assertEqual(len(list((unit_dir / 'predictions').glob('*_pred.npz'))), 3)

            resumed_predict_calls = []

            def count_remaining_eval(model, images, out_hw, mode):
                resumed_predict_calls.append(1)
                return real_predict(model, images, out_hw, mode)

            with patch.object(f, 'predict', side_effect=count_remaining_eval):
                p3.main(['--data', str(self.data), '--code', str(self.code), '--out', str(out), '--arm', 'original__legacy'])
            self.assertEqual(len(resumed_predict_calls), 9)
            self.assertTrue(cv.is_complete(unit_dir))

        # 输出路径保护测试：严禁指向或包含 P2 目录。
        for bad_out in (
            self.root / 'runs/p2_3fold_cv_2026',
            self.root / 'runs/p2_3fold_present_dice_2026/sub',
            self.data,
            self.code / 'nested',
        ):
            with self.assertRaises(ValueError):
                p3.configure_output(bad_out, self.data, self.code)


class DualMetricAndFactorialTests(unittest.TestCase):
    def test_dual_metrics_across_all_boundary_cases(self):
        """验证正常器官、整例缺失（gt=0,pred>0 与 gt=0,pred=0）、整例漏检（gt>0,pred=0）的双口径严格行为。"""
        upstream = upstream_calculate_metric_percase()
        # 形状 (2, 1, 4)，对角线长度 sqrt(2^2 + 1^2 + 4^2) = sqrt(21)
        # class 1 (aorta): gt>0, pred>0（正常器官：2 gt, 2 pred, 1 TP -> Dice = 0.5）
        # class 2 (gallbladder): gt>0, pred=0（整例漏检：Strict Dice=0, HD95=sqrt(21); Official=(0, 0)）
        # class 3 (left_kidney): gt=0, pred>0（整例缺失但有误报：Strict=(None, None), FP=1; Official=(1.0, 0.0)）
        # class 4 (right_kidney): gt>0, pred>0（正常器官：2 gt, 2 pred, 1 TP -> Dice=0.5, recall=0.5）
        # class 5..8: gt=0, pred=0（整例缺失且未误报：Strict=(None, None); Official=(0.0, 0.0)）
        gt = np.array([[[1, 1, 0, 0]], [[2, 4, 4, 0]]], dtype=np.uint8)
        pred = np.array([[[1, 0, 3, 4]], [[0, 4, 1, 0]]], dtype=np.uint8)
        row = p3.case_metrics(pred, gt, SimpleNamespace(hd95=strict_hd95))

        self.assertAlmostEqual(row['aorta_dice'], 0.5)
        self.assertAlmostEqual(row['gallbladder_dice'], 0.0)
        self.assertAlmostEqual(row['gallbladder_hd95_vox'], np.sqrt(21.0))
        self.assertIsNone(row['left_kidney_dice'])
        self.assertIsNone(row['left_kidney_hd95_vox'])
        self.assertEqual(row['official_left_kidney_dice'], 1.0)
        self.assertEqual(row['official_left_kidney_hd95_vox'], 0.0)
        self.assertIsNone(row['liver_dice'])
        self.assertEqual(row['official_liver_dice'], 0.0)
        self.assertEqual(row['official_liver_hd95_vox'], 0.0)

        # 逐类与 official/2D/utils.py::calculate_metric_percase 完全对齐。
        for cls_idx, organ in enumerate(cv.ORGANS, 1):
            exp_dc, exp_hd = upstream((pred == cls_idx).copy(), (gt == cls_idx).copy())
            self.assertAlmostEqual(row[f'official_{organ}_dice'], exp_dc)
            self.assertAlmostEqual(row[f'official_{organ}_hd95_vox'], exp_hd)

        # Strict 宏平均仅对 3 个真值存在类 (1, 2, 4) 求平均：(0.5 + 0.0 + 0.5) / 3 = 1/3
        self.assertAlmostEqual(row['macro_dice'], 1.0 / 3.0)
        expected_strict_hds = [
            strict_hd95(gt == 1, pred == 1),
            np.sqrt(21.0),
            strict_hd95(gt == 4, pred == 4),
        ]
        self.assertAlmostEqual(row['macro_hd95_vox'], float(np.mean(expected_strict_hds)))

        # Official 宏平均对全部 8 类直接平均：(0.5 + 0 + 1.0 + 0.5 + 0 + 0 + 0 + 0) / 8 = 0.25
        self.assertAlmostEqual(row['official_macro_dice'], 2.0 / 8.0)
        self.assertAlmostEqual(
            row['official_macro_hd95_vox'],
            (expected_strict_hds[0] + expected_strict_hds[2]) / 8.0,
        )

        # 错误分解与假阳性监控核对。
        self.assertAlmostEqual(row['right_kidney_recall'], 0.5)
        self.assertAlmostEqual(row['organ_as_background'], 2.0 / 5.0)
        self.assertAlmostEqual(row['organ_as_other'], 1.0 / 5.0)
        self.assertEqual(row['volume_absent_fp_vox'], 1)
        self.assertAlmostEqual(row['slice_absent_fp_rate'], 3.0 / 5.0)
        self.assertEqual(row['absent_organs'], 'left_kidney|liver|pancreas|spleen|stomach')

    def test_2x2_four_contrasts_interaction_and_all_five_summary_files(self):
        completed = {}
        for arm_idx, arm in enumerate(p3.ARM_NAMES):
            rows = []
            for case_idx, case in enumerate(p3.TEST_CASES):
                # 精确二进制分数构造可解析验证的 2×2 主效应与交互效应。
                shifts = (0, case_idx - 5, 8 + case_idx, 12 + 3 * case_idx)
                val = (120 + shifts[arm_idx]) / 256.0
                missing = ['gallbladder'] if case_idx < 2 else []
                row = {
                    'case': case,
                    'arm': arm,
                    'epoch': 16,
                    'absent_organs': '|'.join(missing),
                    'macro_dice': val,
                    'macro_hd95_vox': 64.0 - 32.0 * val,
                    'official_macro_dice': val - 0.03125,
                    'official_macro_hd95_vox': 48.0 - 16.0 * val,
                    'right_kidney_recall': val,
                    'organ_as_background': 0.5 - val / 2.0,
                    'organ_as_other': 0.25 - val / 8.0,
                    'volume_absent_fp_vox': arm_idx,
                    'slice_absent_fp_rate': 1.0 - val,
                }
                for organ in cv.ORGANS:
                    is_missing = organ in missing
                    row[f'{organ}_dice'] = None if is_missing else val
                    row[f'{organ}_hd95_vox'] = None if is_missing else (12.0 - 4.0 * val)
                    row[f'official_{organ}_dice'] = 0.0 if is_missing else val
                    row[f'official_{organ}_hd95_vox'] = 0.0 if is_missing else (12.0 - 4.0 * val)
                rows.append(row)
            random.Random(100 + arm_idx).shuffle(rows)
            history = [
                {'epoch': ep, 'lr': 3e-4, 'next_lr': 1e-5, **{k: (arm_idx + ep) / 64.0 for k in p3.DIAGNOSTICS}}
                for ep in range(1, 17)
            ]
            completed[arm] = (rows, history)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            # 未满 4 个单元时不提前写出汇总文件。
            self.assertFalse(p3.summarize(out, {k: completed[k] for k in p3.ARM_NAMES[:3]}))
            self.assertEqual(list(out.iterdir()), [])

            self.assertTrue(p3.summarize(out, completed))
            for fname in (
                'p3_12cases_all_arms.csv',
                'p3_arm_summary.csv',
                'p3_organ_summary.csv',
                'p3_statistical_tests.json',
                'p3_summary_plots.png',
            ):
                self.assertTrue((out / fname).is_file(), fname)
            self.assertEqual((out / 'p3_summary_plots.png').read_bytes()[:8], b'\x89PNG\r\n\x1a\n')

            tests = cv.read_json(out / 'p3_statistical_tests.json')
            self.assertEqual(
                tests['cases_with_missing_organs'],
                {p3.TEST_CASES[0]: ['gallbladder'], p3.TEST_CASES[1]: ['gallbladder']},
            )
            j = np.arange(12)
            expected_contrasts = (
                ('primary_arch_present', 'difference', 4 + 2 * j),
                ('loss_effect_on_fusion3', 'difference', 17 + 2 * j),
                ('loss_effect_on_original', 'difference', 8 + j),
                ('arch_under_legacy_and_interaction', 'architecture_under_legacy', j - 5),
                ('arch_under_legacy_and_interaction', 'interaction', 9 + j),
            )
            for group, subkey, raw_num in expected_contrasts:
                block = tests['groups'][group][subkey]
                for metric, factor in (
                    ('macro_dice', 1.0),
                    ('macro_hd95_vox', -32.0),
                    ('official_macro_dice', 1.0),
                    ('official_macro_hd95_vox', -16.0),
                    ('slice_absent_fp_rate', -1.0),
                ):
                    deltas = factor * raw_num / 256.0
                    res = block[metric]
                    self.assertEqual(res['n'], 12)
                    self.assertAlmostEqual(res['mean'], float(np.mean(deltas)))
                    self.assertAlmostEqual(res['sd'], float(np.std(deltas, ddof=1)))
                    self.assertAlmostEqual(res['median'], float(np.median(deltas)))
                    self.assertEqual(
                        (res['wins'], res['ties'], res['losses']),
                        (int(np.sum(raw_num > 0)), int(np.sum(raw_num == 0)), int(np.sum(raw_num < 0))),
                    )
                    self.assertAlmostEqual(res['paired_t_pvalue'], float(stats.ttest_1samp(deltas, 0.0).pvalue))
                    self.assertAlmostEqual(res['wilcoxon_pvalue'], float(stats.wilcoxon(deltas).pvalue))
                self.assertEqual(block['gallbladder_dice']['n'], 10)


class NotebookAndSyntaxTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nb = nbformat.read(NOTEBOOK, as_version=4)
        cls.cells = {cell['id']: cell['source'] for cell in cls.nb.cells if cell['cell_type'] == 'code'}

    def load_functions(self, cell_id, **ctx):
        body = [node for node in ast.parse(self.cells[cell_id]).body if isinstance(node, ast.FunctionDef)]
        exec(compile(ast.Module(body=body, type_ignores=[]), str(NOTEBOOK), 'exec'), ctx)
        return ctx

    def test_python_ast_notebook_schema_and_guide_exists(self):
        ast.parse(SCRIPT.read_text(encoding='utf-8'), filename=str(SCRIPT))
        nbformat.validate(self.nb)
        self.assertTrue(GUIDE.is_file())
        guide_text = GUIDE.read_text(encoding='utf-8')
        for keyword in ('2 × 2', '576', 'final_epoch16_model.pth', 'test_vol_h5', 'Strict', 'Official', 'primary_arch_present'):
            self.assertIn(keyword, guide_text)

        ids = [cell['id'] for cell in self.nb.cells]
        self.assertEqual(len(ids), len(set(ids)))
        for cell in self.nb.cells:
            if cell['cell_type'] == 'code':
                ast.parse(cell['source'], filename=f"{NOTEBOOK}:{cell['id']}")
                self.assertEqual(cell['outputs'], [])
                self.assertIsNone(cell['execution_count'])

        params = {}
        exec(self.cells['parameters'], params)
        self.assertEqual(
            {k: v for k, v in params.items() if k.isupper()},
            {
                'DRIVE_FOLDER': '/content/drive/MyDrive/LKA-Colab',
                'OUT_SUBDIR': 'runs/p3_official_test12_2026',
                'GIT_REPO': 'https://github.com/hqhqhq2/deformableLKA.git',
                'GIT_REF': 'codex/p3-official-test12',
                'ARM': 'all',
            },
        )
        self.assertIn('torch==2.4.1+cu121', self.cells['environment'])
        self.assertIn('torchvision==0.19.1+cu121', self.cells['environment'])
        self.assertIn("'--managed-python'", self.cells['environment'])

    def test_notebook_output_path_protection_archive_unpack_and_results_panel(self):
        output_path = self.load_functions('drive-and-progress', Path=Path)['output_path']
        with tempfile.TemporaryDirectory() as tmp:
            drive = Path(tmp)
            self.assertEqual(
                output_path(drive, 'runs/p3_official_test12_2026'),
                (drive / 'runs/p3_official_test12_2026').resolve(),
            )
            forbidden = ['.', '../escape', 'runs', str(drive / 'abs')]
            for p2_name in ('p2_3fold_cv_2026', 'p2_3fold_present_dice_2026'):
                (drive / 'runs' / p2_name).mkdir(parents=True)
                forbidden.extend([f'runs/{p2_name}', f'runs/{p2_name}/child'])
            for bad in forbidden:
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    output_path(drive, bad)

        # 验证 ZIP 解压与 SHA256 严格核验及本地缓存复用。
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            drive = root / 'drive'
            cache = root / 'cache'
            drive.mkdir()
            cache.mkdir()
            unpack = self.load_functions(
                'archives',
                Path=Path, PurePosixPath=PurePosixPath, hashlib=hashlib,
                json=json, shutil=shutil, tempfile=tempfile, zipfile=zipfile,
                ROOT=root, DRIVE=drive, CACHE=cache,
            )['unpack']

            payloads = {
                'shared_init.pth': b'init-bytes',
                'train_npz/case0005_slice000.npz': b'slice-bytes',
                'test_vol_h5/case0001.npy.h5': b'h5-bytes',
            }
            manifest = {
                'file_sizes': {k: len(v) for k, v in payloads.items()},
                'file_sha256': {k: hashlib.sha256(v).hexdigest() for k, v in payloads.items()},
            }
            with zipfile.ZipFile(drive / 'valid_data.zip', 'w') as zf:
                for k, v in payloads.items():
                    zf.writestr(k, v)
                zf.writestr('p2_bundle_manifest.json', json.dumps(manifest))

            unpacked = unpack('valid_data.zip', 'lka_p2_data', 'p2_bundle_manifest.json', data_bundle=True)
            self.assertEqual((unpacked / 'test_vol_h5/case0001.npy.h5').read_bytes(), b'h5-bytes')
            # 第二次调用应直接命中本地缓存而不重新打开 ZIP。
            with patch.object(zipfile, 'ZipFile', side_effect=AssertionError('should hit cache')):
                self.assertEqual(
                    unpack('valid_data.zip', 'lka_p2_data', 'p2_bundle_manifest.json', data_bundle=True),
                    unpacked,
                )

            bad_manifest = copy.deepcopy(manifest)
            bad_manifest['file_sha256']['test_vol_h5/case0001.npy.h5'] = '0' * 64
            with zipfile.ZipFile(drive / 'corrupt_data.zip', 'w') as zf:
                for k, v in payloads.items():
                    zf.writestr(k, v)
                zf.writestr('p2_bundle_manifest.json', json.dumps(bad_manifest))
            with self.assertRaisesRegex(ValueError, 'SHA256'):
                unpack('corrupt_data.zip', 'lka_p2_data_bad', 'p2_bundle_manifest.json', data_bundle=True)

        # 验证实验启动顺序（先 --smoke，失败即中止；成功后执行 --arm）与结果面板渲染。
        run_mock = Mock()
        exp_ctx = {
            'python': 'python', 'TRAINER': 'trainer.py', 'CODE': 'code', 'DATA': 'data', 'OUT': 'out',
            'ARM': 'all', 'run': run_mock, 'display': Mock(), 'update_display': Mock(), 'progress_table': Mock(),
        }
        exec(self.cells['experiment'], exp_ctx)
        self.assertEqual(run_mock.call_args_list[0].args[-1], '--smoke')
        self.assertEqual(run_mock.call_args_list[1].args[-2:], ('--arm', 'all'))

        shown = []
        progress_fn = self.load_functions(
            'drive-and-progress', json=json, pd=pd, ARMS=p3.ARM_NAMES, MACROS=p3.MACRO_METRICS,
        )['progress_table']
        show_fn = self.load_functions(
            'results',
            json=json, pd=pd, display=shown.append, Markdown=str, Image=lambda filename: filename,
            OUT=None, MACROS=p3.MACRO_METRICS, progress_table=progress_fn,
        )['show_results']

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            all_rows = []
            for idx, arm in enumerate(p3.ARM_NAMES):
                u_dir = out / arm
                u_dir.mkdir()
                (u_dir / 'history.json').write_text(
                    json.dumps([{'epoch': 16, 'train_loss': 0.2, 'absent_singularity_frac': 0.0}]),
                    encoding='utf-8',
                )
                c_rows = [{'arm': arm, 'case': c, **{m: 0.5 + 0.05 * idx for m in p3.MACRO_METRICS}} for c in p3.TEST_CASES]
                all_rows.extend(c_rows)
                pd.DataFrame(c_rows).to_csv(u_dir / 'test12_evaluation.csv', index=False)
                (u_dir / 'STATUS.txt').write_text('COMPLETE\n', encoding='utf-8')
                if idx == 0:
                    show_fn(out)
                    self.assertIn('1/4', shown[0])
                    self.assertAlmostEqual(float(shown[1].loc[arm, 'macro_dice']), 0.5)

            shown.clear()
            pd.DataFrame(all_rows).to_csv(out / 'p3_12cases_all_arms.csv', index=False)
            stats_cols = {f'{m}_{s}': 0.7 for m in p3.MACRO_METRICS for s in ('mean', 'sd', 'median')}
            pd.DataFrame([{'arm': a, 'ep16_absent_singularity_frac': 0.0, **stats_cols} for a in p3.ARM_NAMES]).to_csv(
                out / 'p3_arm_summary.csv', index=False,
            )
            pd.DataFrame([{'organ': 'aorta', 'arm': a, 'n': 12, 'dice_mean': 0.8} for a in p3.ARM_NAMES]).to_csv(
                out / 'p3_organ_summary.csv', index=False,
            )
            (out / 'p3_summary_plots.png').write_bytes(b'\x89PNG\r\n\x1a\n')
            groups = {
                g: {'formula': g, 'difference': {'macro_dice': {'n': 12, 'mean': 0.02, 'paired_t_pvalue': 0.01}}}
                for g in ('primary_arch_present', 'loss_effect_on_fusion3', 'loss_effect_on_original')
            }
            groups['arch_under_legacy_and_interaction'] = {
                'formula': '2x2',
                'architecture_under_legacy': {'macro_dice': {'n': 12, 'mean': 0.005, 'paired_t_pvalue': 0.4}},
                'interaction': {'macro_dice': {'n': 12, 'mean': 0.015, 'paired_t_pvalue': 0.03}},
            }
            (out / 'p3_statistical_tests.json').write_text(
                json.dumps({'missing_organs_by_case': {c: [] for c in p3.TEST_CASES}, 'groups': groups}),
                encoding='utf-8',
            )
            show_fn(out)
            self.assertTrue(any(isinstance(x, str) and x == str(out / 'p3_summary_plots.png') for x in shown))
            dataframes = [item for item in shown if isinstance(item, pd.DataFrame)]
            self.assertTrue(any(df.shape == (12, 16) for df in dataframes))
            self.assertTrue(any(('interaction', 'macro_dice') in df.index for df in dataframes))

    def test_smoke_rejects_mutated_batchnorm_buffers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mixin = MockBundleMixin()
            data, code, train_names, manifest = mixin.create_mock_bundle(root)
            s, f = build_fake_runtime(data, code, train_names)
            init_size = manifest['file_sizes']['shared_init.pth']
            init_sha = manifest['file_sha256']['shared_init.pth']
            with patch.multiple(cv, INIT_BYTES=init_size, INIT_SHA256=init_sha):
                _, groups, _, test_cases = p3.verify_bundle(data, code, include_test_h5=False)
                proto = p3.make_protocol(data, groups, manifest, test_cases=test_cases)
                index = {name: i for i, name in enumerate(train_names)}

                def corrupt_bn(model, *args, **kwargs):
                    for m in model.modules():
                        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                            m.running_mean.add_(1.0)
                    return {k: 0.1 for k in p3.DIAGNOSTICS}

                with patch.object(cv, 'train_epoch', side_effect=corrupt_bn):
                    with self.assertRaisesRegex(RuntimeError, 'BatchNorm'):
                        p3.smoke_test(data, groups, proto, index, 'bundle_sha', s, f)


if __name__ == '__main__':
    unittest.main()
