#!/usr/bin/env python3
"""从 macOS 外置盘构建 P2 的 Colab 数据包和锁定版本的代码包。"""

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import zipfile

SOURCE = Path('/Volumes/t7/Documents/datasets/D-LKA-Net-2D')
REPO = Path(__file__).resolve().parents[1]
COMMIT = '943ee9048ea297faae7458da2cbed74f59bfc37b'
CORE = 'official/2D'
LISTS = f'{CORE}/lists/lists_Synapse'
INIT_SHA256 = 'ba90d56d4d1825c49c3586d4edcc44d05600db8e4a8239bb3b520663398d715c'
INIT_BYTES = 407_102_290
NPZ_BYTES = 2_097_658  # 固定版本的 Synapse 原始 512×512 float32 图像与标签。
WRAPPERS = ('run_stage2.py', 'followup.py', 'train_colab.py', 'requirements-colab.txt')
TRAINER = 'run_colab_3fold_cv.py'
CHUNK = 8 << 20


def hidden(name):
    return name.startswith('._') or name in {'.DS_Store', '__pycache__', '.git'}


def digest(path):
    with path.open('rb') as source:
        sha = hashlib.sha256()
        for chunk in iter(lambda: source.read(CHUNK), b''):
            sha.update(chunk)
    return sha.hexdigest()


def verified_code(code):
    # 直接验证外置盘文件的原始 Git blob，拒绝其它分支和额外核心文件。
    tree = subprocess.check_output(['git', '-C', str(REPO), 'ls-tree', '-rz', COMMIT, CORE])
    expected = {}
    for entry in tree.split(b'\0'):
        if entry:
            header, raw_path = entry.split(b'\t', 1)
            _, kind, blob = header.split()
            if kind != b'blob':
                raise ValueError(f'核心代码包含未知 Git 对象：{raw_path!r}')
            expected[os.fsdecode(raw_path)] = blob.decode('ascii')
    if not expected:
        raise ValueError(f'本地仓库缺少锁定的核心代码树：{COMMIT}')

    files = {}
    for root, dirs, names in os.walk(code):
        dirs[:] = sorted(name for name in dirs if not hidden(name))
        for name in sorted(names):
            if hidden(name) or name.endswith(('.pyc', '.pyo')):
                continue
            path = Path(root) / name
            member = path.relative_to(code).as_posix()
            if member == TRAINER:
                continue
            if path.is_symlink() or not path.is_file():
                raise ValueError(f'代码包含非普通文件：{path}')
            files[member] = path

    missing = (set(expected) | set(WRAPPERS)) - files.keys()
    extra = {name for name in files if name.startswith(CORE + '/')} - expected.keys()
    if missing or extra:
        raise ValueError(f'基准代码目录不匹配。缺少 {sorted(missing)}，额外 {sorted(extra)}')
    for name, blob in expected.items():
        payload = files[name].read_bytes()
        actual = hashlib.sha1(f'blob {len(payload)}\0'.encode() + payload).hexdigest()
        if actual != blob:
            raise ValueError(f'{files[name]} 与 {COMMIT[:7]} 的字节不同')
    files[TRAINER] = Path(__file__).with_name(TRAINER)
    print(f'已核对 {len(expected)} 个核心代码文件，基准 {COMMIT[:7]}。', flush=True)
    return files


def verified_data(source, code, init, include_test):
    names = (code / LISTS / 'train.txt').read_text(encoding='utf-8').splitlines()
    if len(names) != 2211 or len(set(names)) != 2211:
        raise ValueError('train.txt 必须列出 2,211 个互不重复的切片。')
    cases = defaultdict(list)
    training = {}
    for name in names:
        match = re.fullmatch(r'(case\d{4})_slice(\d{3})', name)
        if match is None:
            raise ValueError(f'无效的切片名：{name!r}')
        case, z = match.groups()
        cases[case].append(int(z))
        member = f'train_npz/{name}.npz'
        path = source / 'Synapse' / member
        if path.stat().st_size != NPZ_BYTES:
            raise ValueError(f'切片文件大小不符合原始 Synapse 格式：{path}')
        with zipfile.ZipFile(path) as npz:
            if sorted(npz.namelist()) != ['image.npy', 'label.npy'] or any(
                entry.file_size != (512 * 512 * 4 + 128) for entry in npz.infolist()
            ):
                raise ValueError(f'切片缺少预期的图像或标签：{path}')
        training[member] = path
    if len(cases) != 18 or any(sorted(zs) != list(range(len(zs))) for zs in cases.values()):
        raise ValueError('需要 18 例病人，每例的切片编号须从 0 连续递增。')

    tests = {}
    if include_test:
        paths = sorted(path for path in (source / 'Synapse/test_vol_h5').glob('*.npy.h5')
                       if not hidden(path.name) and path.is_file())
        expected = {f'{case}.npy.h5' for case in
                    (code / LISTS / 'test_vol.txt').read_text(encoding='utf-8').splitlines()}
        if len(paths) != 12 or {path.name for path in paths} != expected:
            raise ValueError('官方测试集必须与 test_vol.txt 对应，包含 12 个 H5 文件。')
        for path in paths:
            with path.open('rb') as stream:
                if stream.read(8) != b'\x89HDF\r\n\x1a\n':
                    raise ValueError(f'文件缺少 HDF5 签名：{path}')
            tests[f'test_vol_h5/{path.name}'] = path
    if init.stat().st_size != INIT_BYTES:
        raise ValueError(f'初始化权重文件大小不符：{init}')
    return cases, training, tests


def pack(path, files, manifest=None):
    # 同一目录的临时文件保证替换是原子的。所有大文件分块读取。
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f'.{path.name}.',
                                     suffix='.part', delete=False) as file:
        temp = Path(file.name)
    try:
        with zipfile.ZipFile(temp, 'w', allowZip64=True, compression=zipfile.ZIP_DEFLATED) as archive:
            checksums, sizes = {}, {}
            for i, (member, source) in enumerate(files.items(), 1):
                info = zipfile.ZipInfo.from_file(source, member)
                info.compress_type = (zipfile.ZIP_STORED if Path(member).suffix in {'.npz', '.pth', '.h5'}
                                      else zipfile.ZIP_DEFLATED)
                sha = hashlib.sha256()
                with source.open('rb') as stream, archive.open(
                    info, 'w', force_zip64=info.file_size >= zipfile.ZIP64_LIMIT
                ) as target:
                    for chunk in iter(lambda: stream.read(CHUNK), b''):
                        target.write(chunk)
                        sha.update(chunk)
                checksums[member] = sha.hexdigest()
                sizes[member] = archive.getinfo(member).file_size
                if manifest is not None and member == 'shared_init.pth' and sha.hexdigest() != INIT_SHA256:
                    raise ValueError('shared_init.pth 的 SHA256 与锁定的权重不一致。')
                if i == 1 or i % 100 == 0 or i == len(files):
                    print(f'{path.name}  {i}/{len(files)}  {member}', flush=True)
            if manifest is not None:
                archive.writestr('p2_bundle_manifest.json', json.dumps(
                    {**manifest, 'file_sizes': sizes, 'file_sha256': checksums},
                    ensure_ascii=False, indent=2, sort_keys=True) + '\n')
        with temp.open('r+b') as stream:
            os.fsync(stream.fileno())
        sha = digest(temp)
        size = temp.stat().st_size
        temp.replace(path)
        print(f'{path}\n  {size:,} 字节  SHA256 {sha}', flush=True)
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE, help='外置盘上的数据根目录')
    parser.add_argument('--code', type=Path, help='锁定版本的 Colab 基础代码目录')
    parser.add_argument('--init', type=Path, help='统一初始化权重路径')
    parser.add_argument('--include-test', action=argparse.BooleanOptionalAction, default=True,
                        help='打包 12 例官方测试集（默认开启）')
    parser.add_argument('--out-dir', type=Path, help='本地 ZIP 输出目录')
    args = parser.parse_args()
    source = args.source.expanduser().resolve()
    code = (args.code or source / 'stage2_lr_fusion3_2026_20261125/code').expanduser().resolve()
    init = (args.init or source / 'stage2_seed2026_20261124/shared_init.pth').expanduser().resolve()
    out = (args.out_dir or source / 'colab_p2_upload').expanduser().resolve()
    files = verified_code(code)
    cases, training, tests = verified_data(source, code, init, args.include_test)
    out.mkdir(parents=True, exist_ok=True)
    data = {'shared_init.pth': init, **training, **tests}
    required = sum(path.stat().st_size for path in (*data.values(), *files.values())) + (16 << 20)
    if shutil.disk_usage(out).free < required:
        raise OSError(f'{out} 可用空间不足，打包需要至少 {required:,} 字节。')
    manifest = {
        'schema_version': 1, 'source_commit': COMMIT,
        'training_files': len(training), 'test_h5_files': len(tests),
        'patients': sorted(cases), 'shared_init_sha256': INIT_SHA256,
        'train_list_sha256': digest(code / LISTS / 'train.txt'),
        'code_sha256': {name: digest(files[name]) for name in (*WRAPPERS, TRAINER)},
    }
    pack(out / 'lka_p2_full_data.zip', data, manifest)
    pack(out / 'lka_p2_code.zip', files)


if __name__ == '__main__':
    main()
