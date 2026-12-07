# P2 · Fold 0 在场器官 Soft Dice 实验手册

第一次运行只选 Fold 0，训练 `original` 和 `fusion3` 各 16 轮。用同一组验证病人回答两个问题：取消缺席器官的 Dice 项后，末期前景漏分是否改善？中途跳水是否仍伴随梯度尖峰？Fold 0 六例用于机制验证，模型间的比较延伸到三折 18 例后再汇总。

## 1. 实验对照

| 条件 | 旧 P2 | 本次 Fold 0 |
|---|---|---|
| 训练总损失 | `0.4 × CE + 0.6 × 八器官平均 Dice 损失` | `0.4 × CE + 0.6 × 在场器官 Dice 损失之和 / 8` |
| 类别和输入 | 0 为背景，1–8 为器官。original 单切片，fusion3 相邻切片融合 | 相同 |
| 模型与初始化 | `MaxViT_deformableLKAFormer`，底层代码 `943ee90`，统一 `shared_init.pth` | 相同，沿用 ZIP 内模块与权重 |
| 患者及采样 | 18 例三折，每折 12 例训练、6 例验证。每训练病例 32 张中心切片，共 384 张 | 相同，按顺序核对三折协议 |
| 随机性与增强 | SEED 2026，折内洗牌种子 2026 + fold，基准仿射增强与加载顺序 | 相同 |
| 优化 | batch size 1，所有 BatchNorm 在训练中设为 eval；AdamW，初始 LR 3e-4，CosineAnnealingLR 的 T_max 16、eta_min 1e-5 | 相同，默认每切片更新一次，每轮更新一次 LR |
| 验证与选择权重 | 偶数轮整例推理，以六例 macro Dice 均值选择最佳轮，平局取较早轮。Ep 8、12、14、16 及刷新最佳时算 HD95 | 相同，另记录缺席类误报、损失分量及裁剪前梯度范数 |
| 输出 | `runs/p2_3fold_cv_2026` | `runs/p2_3fold_present_dice_2026` |

旧 Fold 0 的 original 从 Ep 10 的 71.28% 跌至 Ep 16 的 59.17%，fusion3 最佳停在 Ep 4，HD95 为 44.17 体素。在一张没有器官 c 的切片上，旧公式的该类 Dice 是 `ε / (S_c + ε)`。当该类预测概率和趋于零，这一项最多能使总损失减少 0.075。实验检验这种奖励与雪崩的关系。

默认 `present_div8` 保留每个在场器官 0.075 的权重，全背景切片只贡献 `0.4 × CE`。`present_mean` 改除以在场器官数 k，k=1 时单器官 Dice 权重是默认值的 8 倍，适合另开目录做消融。`legacy` 复现旧公式。三种模式的 CE 都覆盖全部九类。缺席类对自身概率的直接 Dice 梯度为零指两种 present 模式；softmax 通道耦合及 CE 仍可更新对应 logit。

## 2. 核对 Google Drive

打开「我的云端硬盘 → LKA-Colab」，确认以下路径和文件可以读取。两个 ZIP 直接复用，无需重新打包或上传。

```text
LKA-Colab/
  lka_p2_full_data.zip                    约 6.8 GB
  lka_p2_code.zip
  runs/
    p2_3fold_cv_2026/
      cv_folds_protocol.json
      fold_0/original/{history.json,best_validation.csv}
      fold_0/fusion3/{history.json,best_validation.csv}
    p2_3fold_present_dice_2026/           首次运行时自动创建
```

旧协议用于启动时逐项比对，旧 Fold 0 结果供最后的表格和曲线读取。旧协议缺失会有提示，此时只能确认新实验满足包内协议。要验收“与旧运行划分和中心切片逐项相同”，应先找回旧协议并重新运行冒烟校验。旧病例 CSV 缺失时诊断从旧历史取最佳轮六例并标明来源，老版本未记录的指标显示为「—」。

## 3. 在 Colab 开跑

1. [在 Colab 打开实验笔记本](https://colab.research.google.com/github/hqhqhq2/deformableLKA/blob/codex/p2-present-dice/notebooks/LKA_Colab_P2_present_dice.ipynb)，也可在 Colab「文件 → 上传笔记本」选择本地的 `LKA_Colab_P2_present_dice.ipynb`。在「运行时 → 更改运行时类型」选 GPU。
2. 核对表单，选择「运行时 → 全部运行」，授权挂载 Drive。首次严格单变量使用以下值。

   ```python
   DRIVE_FOLDER = "/content/drive/MyDrive/LKA-Colab"
   BASELINE_SUBDIR = "runs/p2_3fold_cv_2026"
   OUT_SUBDIR = "runs/p2_3fold_present_dice_2026"
   GIT_REPO = "https://github.com/hqhqhq2/deformableLKA.git"
   GIT_REF = "codex/p2-present-dice"
   FOLD = "0"
   MODE = "all"
   LOSS = "present_div8"
   GRAD_ACCUM_STEPS = 1
   GRAD_CLIP = 0.0
   ```

3. 查看运行日志。笔记本检查 GPU 和空间，从 Drive 分块复制 ZIP，在本地解压，首次解压校验数据清单 SHA256。同一运行时会复用已有缓存。Git 单元把所选分支或完整 commit SHA 拉到 `/content/lka_repo`，输出精确 commit 和训练脚本 SHA256。**保存这两个值**，断连后或补折时可将 `GIT_REF` 填为该 commit。训练使用独立的 Python 3.10 环境、torch 2.4.1+cu121、torchvision 0.19.1+cu121 和 Agg 后端。
4. 两个进程顺序执行。冒烟用所选折，`MODE="all"` 时用 fusion3，做 4 步训练、一例完整体验证、HD95、BN 冻结和 PNG 自检。通过后新进程从统一初始化开始正式训练两个模型。看到「已逐项核对三折协议」可确认新旧 `missing_organs`、各折训练/验证名单、中心切片顺序及洗牌种子均匹配。
5. 两个单元均出现 `STATUS.txt = COMPLETE` 后，读底部诊断单元。先看两个模型的 Ep 16 与最佳差值、前景漏为背景和切片误报率，再看中途最大跌幅、最佳 HD95 和六例配对。诊断单元依次展示已有结果的 Fold 0、1、2，按各折协议列出六例病人，并将四联图分别保存为 `fold0_diagnostic_comparison.png`、`fold1_diagnostic_comparison.png`、`fold2_diagnostic_comparison.png`。A/B/C/D 判读使用 Fold 0 的两个完整单元。训练结束后，只运行最后两格即可重新展示。新运行时会挂载 Drive，使用自定义目录时先运行参数表单。

表单中 `GRAD_CLIP=0.0` 会省略训练脚本的 `--grad-clip`。在已执行环境准备单元的 Colab 中，以下是首次实验等价的训练入口，通常直接使用笔记本即可。

```python
base = [python, "-u", str(TRAINER), "--code", str(CODE), "--data", str(DATA),
        "--out", str(OUT), "--fold", "0", "--mode", "all",
        "--loss", "present_div8", "--grad-accum-steps", "1"]
if (BASELINE / "cv_folds_protocol.json").is_file():
    base += ["--verify-protocol-against", str(BASELINE / "cv_folds_protocol.json")]
run(*base, "--smoke")
run(*base)
```

## 4. 读图、验收与下一步

| 诊断量 | 如何读取 |
|---|---|
| `train_loss`、`train_ce_loss`、`train_dice_loss` | 每轮未缩放的各步均值，后两项未乘 0.4/0.6，可以重构实际优化目标。跨模式比较机制时用下行的影子损失。 |
| `train_legacy_loss` | 在当前模型、当前切片上套用旧公式得到的总损失，不参与额外反传。与旧历史的 `train_loss` 叠图，看 Ep 11–16 是否重现下台阶。 |
| `absent_singularity_frac`、`absent_collapsed_frac` | 分母为整轮所有“步、缺席前景类”对数。分子分别为概率和落在闭区间 [1e-6, 1e-4]、小于 1e-6 的对数。没有缺席类时记 0。 |
| `grad_norm_mean/median/p99`、`max_grad_norm`、`grad_spike_ratio` | 在每次 AdamW 更新前测量总梯度 L2 范数。峰/中位数的分母下限为 1e-12。启用累积后，统计单位仍是优化器更新。 |
| `organ_as_background` | 病例 GT 前景被预测为背景的比例。图表对六例等权平均。图中参考带为 15%–20%，判读容许上界为 21%。 |
| `volume_absent_fp_vox` | 整例 GT 缺席的前景类别被预测出的体素总数。在每轮验证 CSV 与最佳 CSV 逐例读取。Fold 0 六例均有八器官，此项应为 0。 |
| `slice_absent_fp_rate` | 逐切片累加 GT 缺席类别的预测体素数，除以该病例全部 GT 前景体素。可大于 100%。观察 Ep 16、病例间差异与逐轮走势，检查跨切片误报是否增加。旧历史无此项，定量新旧差异可用独立目录的 legacy 复跑。 |

**自动判读口径。** 百分点差记为 pp。验证只在偶数轮进行，“Ep 6 后跌幅”包括 Ep 4→6，比较相邻两次验证。末期验收要求两个模型的 Ep 16 距最佳均不超过 2.0 pp，Ep 12/14/16 三次背景漏分率均在 15%–21%，且影子损失未突降。为使“突降”可复算，取从 Ep 10 到 16、由先前峰值向后续低点的最大回撤 ≥0.05 为触发线。旧记录的末期降幅约 0.08–0.12。0.05 是本次预设的操作阈值。

| 输出 | 判据 | 在表单中的下一步 |
|---|---|---|
| D · 末期仍崩 | 任一模型末轮落后最佳 >2 pp，且出现以下至少一项：Ep 10–16 验证 Dice 峰谷回撤 ≥5 pp、影子损失回撤 ≥0.05、或末三次背景漏分率达到 27%。 | 保留输出，先做下方 D 的 LR/BN/切片核查。 |
| B · 末期已稳，中途跳水 | 两模型均通过末期验收。某次相邻验证跌幅 ≥5 pp，在两次验证之间（含目标轮）出现 `grad_spike_ratio > 10`，且同期影子损失回撤 <0.05。 | `FOLD="0", MODE="all", LOSS="present_div8", GRAD_ACCUM_STEPS=1`。全新 `OUT_SUBDIR="runs/p2_present_dice_clip_fold0_2026"`，把判读打印的 p99 原值填入 `GRAD_CLIP`，重新全部运行。 |
| A · 训练稳定且达到目标 | 无上述跳水，original 最佳 ≥70%（目标约 70%–71%），fusion3 最佳在 Ep 10–16 且最佳 HD95 <25 体素。六例配对均值差 fusion3 − original 大于 −1.5 pp。 | 只改 `FOLD="all"`，重跑表单及后续单元，也可依次改为 `"1"` 和 `"2"`。保持首次的 OUT_SUBDIR、commit、两个模型和优化参数。 |
| C · 训练稳定，差异集中在病例 | 达到相同稳定及收敛要求，fusion3 平均落后 ≥1.5 pp 且至少 4/6 例落后。 | 与 A 同样在原目录补齐两折。打开两个模型的 `fold_0/<mode>/best_validation.csv`，对照 case0021、case0006 的各器官 Dice、HD95、漏为背景和误分为其他器官的比例。 |
| 待完成 / 待复核 / 复测 | 缺少完整的新结果、数值介于阈值之间、跳水缺少联合证据，或当前参数是消融/备用配置。 | 先按逐例表、原始历史和四联图查对应证据。六例的 1.5 pp 是描述性差距，统计检验在完成 18 例后查看。 |

**场景 B 的复测顺序。** 若有多次触发，代码选验证跌幅最大的区间，区间或跌幅相同时优先选峰/中位数最大的轮。两个模型采用同一观测阈值，使第一项变动只有裁剪。若裁剪后仍有跳水，另选 `OUT_SUBDIR="runs/p2_present_dice_clip_accum4_fold0_2026"`，保留刚才的阈值并设置 `GRAD_ACCUM_STEPS=4`，相对于裁剪组只改变累积步数。此时每个完整 epoch 的 384 张切片对应 96 次更新，LR 仍按 epoch 调度。新目录能防止旧断点或 COMPLETE 权重被当成新设置的结果。

**场景 D 的核查顺序。** 先在笔记本末尾运行下列只读代码，核对异常轮的 LR 与原调度、损失、梯度和逐例漏分，再查看冒烟日志中 BN 检查是否通过。对集中异常的病例，检查验证 CSV 中的器官列、切片标签与预测。训练中心切片的清单在 `cv_folds_protocol.json` 的 `folds[0].centers`；epoch 汇总只能定位可疑轮次，追查单张训练切片需要单独的诊断运行。

```python
import math
for mode in ("original", "fusion3"):
    history = json.loads((OUT / "fold_0" / mode / "history.json").read_text())
    for r in history[9:]:
        e = r["epoch"]
        expected = 1e-5 + (3e-4 - 1e-5) * (1 + math.cos(math.pi * (e - 1) / 16)) / 2
        print(mode, e, "lr", r["lr"], "expected", expected, "CE", r["train_ce_loss"],
              "shadow", r["train_legacy_loss"], "spike", r["grad_spike_ratio"])
        for case in r["validation"]:
            print(case["case"], case["macro_dice"], case["organ_as_background"], case["slice_absent_fp_rate"])
```

如需同 GPU 对照，记录 `nvidia-smi` 的型号，在同一运行时设置 `OUT_SUBDIR="runs/p2_legacy_same_gpu_fold0_2026", FOLD="0", MODE="all", LOSS="legacy", GRAD_ACCUM_STEPS=1, GRAD_CLIP=0.0`，固定同一 GIT_REF，重新全部运行。D 表示移除奖励不足以解释或消除当前雪崩，单折不能证明唯一病因。

**A/C 的最终验收。** 原目录中的 Fold 0 完成单元经配置、病例记录和权重检查后会被跳过。六个单元完成时脚本生成 `cv_18cases_paired.csv`、`cv_fold_summary.csv`、`cv_organ_summary.csv`、`cv_statistical_tests.json` 与 `cv_summary_plots.png`。核对首表为 18 个不同病例，查看笔记本最后的配对 t 检验、Wilcoxon 检验和逐例配对图。每折在同一组六例上选择与评价最佳 epoch，解释统计量时应考虑这一选择过程。

## 5. 断连恢复与排查

| 现象 | 操作 |
|---|---|
| 运行时断开，某个模型尚未 COMPLETE | 连接 GPU，使用原 GIT_REF（优先精确 SHA）、表单参数及 Drive 目录，重新全部运行。冒烟独立执行，正式训练从最近提交的 epoch 恢复模型、AdamW、LR 调度、随机状态和历史；未提交的一轮会重跑。 |
| `run_config.json`、`UNIT_CONFIG.json` 或 `resume.pth` 的 unit 不匹配 | 比较 `loss`、`grad_accum_steps`、`grad_clip` 和 `trainer_sha256`。单元身份还包括折、模型及协议文件 SHA256。恢复原组合才能续跑，参数变化需用新 OUT。保留原有配置与断点。 |
| 输出指向旧目录，或目录非空且缺少配置文件 | 核实 BASELINE_SUBDIR 指向旧结果，OUT_SUBDIR 指向独立新目录。保留原目录以便比较。 |
| 协议不一致 | 按报错的折号和字段逐项核对。centers 的顺序也必须完全一致。检查 Drive 路径、数据包和用于比较的旧协议；找回匹配的数据、脚本版本或参考协议后重跑。 |
| wrapper、train.txt、切片大小、初始化权重校验失败 | 核对同一套 P2 ZIP。新训练入口由 Git 提供，四个 wrapper 仍来自代码 ZIP。可重新连接新运行时，从 Drive 原包再次解压，避免沿用损坏的本地缓存。 |
| “当前运行时已在处理”或疑似锁冲突 | 等待原进程结束，或在原 Colab 停止仍在训练的单元，再在一个运行时续跑。锁在同一运行时内有效，避免两台运行时并写同一 Drive 输出。 |
| GPU、磁盘或依赖安装报错 | 重新选择 GPU，确认 Drive 挂载和两个 ZIP 可读。查看本地及 Drive 的可用空间，预留 ZIP 临时副本、解压数据、验证缓存及训练断点空间；重新运行环境单元，确认 CUDA 检查成功。 |
| Git fetch 失败或脚本哈希变化 | 核对网络、仓库 URL 和分支/完整 commit SHA。已有运行优先填写首次记录的 commit，核对打印的 trainer SHA256 与 run_config.json。 |
