# P3 · Synapse 官方 12 例独立测试集预注册终验协议与操作手册

本文档为 **P3 阶段（官方 12 例独立测试集 `test_vol_h5` 预注册终验）** 的锁死协议声明、Colab 操作手册与统计解读规范。对应主脚本为 `scripts/run_colab_p3_test12.py`，配套 Colab 笔记本为 `notebooks/LKA_Colab_P3_official_test12.ipynb`，Git 分支为 `codex/p3-official-test12`（严格基于 `codex/p2-present-dice` 提交 `09bdca3`，核心代码 `official/2D/` 锁定于权威基准 `943ee90`）。

---

## 1. P3 预注册方法学声明

### 1.1 为什么必须进入 P3 独立测试集终验并采用 `2 × 2` 全因子设计？

在 P2 阶段（18 例训练病人的 3 折交叉验证，`runs/p2_3fold_present_dice_2026`）中，我们定位了旧 Soft Dice 损失（`legacy`）在缺席器官通道上的梯度奇点机制（$\text{Dice}_c = \frac{\epsilon}{S_c + \epsilon}$，当 $S_c \to 0$ 时获得虚假满额奖励，诱发末期前景坍缩），并用 `present_div8`（在场器官 Soft Dice 之和固定除以 8）在 3 折 18 例上消除了末期崩盘（奇点触发率降至 `0%`，第 16 轮平均 Dice 提升约 `+4.7 pp`，同轮下 `fusion3` 较 `original` 提升 `+1.09 pp`）。

然而，从严格统计推断角度，P2 的 18 例病人在观察到 Fold 0 崩盘现象后承担了**开发集（Development Set）**职责。为彻底消除“看开发集改损失函数”与“用验证集挑最佳轮次”带来的双重乐观偏差，P3 在从未参与任何调参、特征筛选或轮次选择的 **Synapse 官方 12 例独立测试集（`test_vol_h5`）** 上执行一次性预注册盲评，并采用 **`2 × 2` 全因子配对设计**：

| 训练单元（`--arm`） | 输入架构因子 | 损失函数因子 | 科学对照作用 |
|---|---|---|---|
| `original__legacy` | 单切片 2D（`original`） | 旧八类平均 Dice（`legacy`） | 原始基线对照 |
| `fusion3__legacy` | 相邻三切片融合（`fusion3`） | 旧八类平均 Dice（`legacy`） | 检验旧损失下架构收益是否被末期坍缩掩盖 |
| `original__present_div8` | 单切片 2D（`original`） | 在场器官 Dice / 8（`present_div8`） | 检验损失修复在单切片基线上的独立泛化收益 |
| `fusion3__present_div8` | 相邻三切片融合（`fusion3`） | 在场器官 Dice / 8（`present_div8`） | 核心目标模型（架构融合 + 损失修复） |

该 `2 × 2` 设计使我们能够在同一组 12 例独立测试病人上同时解耦：
1. **架构净效应**（在健康损失 `present_div8` 下 `fusion3` 相对 `original` 的提升）；
2. **损失修复独立泛化效应**（在 `fusion3` 与 `original` 上 `present_div8` 相对 `legacy` 的各自提升）；
3. **架构 × 损失交互效应**（验证旧损失 `legacy` 的缺席类奇点是否在独立测试集上同样压制或掩盖了 `fusion3` 的跨切片融合收益）。

### 1.2 为什么严格锁死 576 张中心切片、成对种子与固定第 16 轮终点？

1. **零自由度超参数与 576 张中心切片锁定**：
   - 在全部 **18 例官方训练病人**（`case0005` 至 `case0040` 中 18 例，与 12 例测试集交集严格为空）上，按病例独立运行与 P2 完全相同的 `select_centers` 规则（每例 16 张均匀切片 + 按器官优先序补齐最大/中位面积切片 + 均匀补满 32 张），合计 **`18 × 32 = 576` 张中心切片/轮**，16 轮共 **`9,216` 个优化步/单元**。
   - 排序后的 576 张切片名单连同 `SEED = 2026`、`EPOCHS = 16`、`AdamW(lr=3e-4)`、`CosineAnnealingLR(T_max=16, eta_min=1e-5)`、全程 `_BatchNorm.eval()`、`grad_accum_steps = 1`、`grad_clip = None` 一次性写入 `out/p3_protocol.json`。脚本不提供任何修改学习率、轮次、裁剪或采样规则的命令行开关，重启时强制逐字段比对协议文件与 SHA256。
2. **严格成对随机种子对齐**：
   - 每个单元构建模型与加载 `shared_init.pth` 前统一重置 `SEED = 2026`；模型构建完成后**再次重置 `SEED = 2026`** 以初始化 `iaa.Affine(rotate=(-10, 10), translate_percent=(-0.04, 0.04), seed=2026)` 与 `DataLoader(..., shuffle=True, generator=Generator().manual_seed(2026))`。
   - 这保证了 4 个单元在第 1–16 轮的每一步看到**完全相同的切片排列与仿射变换参数**，消除了随机采样噪声对 `2 × 2` 因子差值的干扰。
3. **固定第 16 轮终点（严禁挑轮次）**：
   - 若在测试集上每隔若干轮评估并挑选峰值轮次（Oracle Best-Epoch Selection），本质上是将测试集降格为验证集，会引入显著的正向选择偏差（尤其对末期震荡或坍缩的 `legacy` 组不公平地掩盖其末期退化，或人为夸大某组峰值）。
   - P2 已经充分证明 `present_div8` 在余弦退火终点（Epoch 16）稳定收敛无崩盘，因此 P3 预先锁定每个单元训练结束时的 **`final_epoch16_model.pth`** 为唯一评测权重。

### 1.3 训练期与冒烟期对 `test_vol_h5` 的物理隔离机制

在 `scripts/run_colab_p3_test12.py` 中，测试集隔离通过代码路径硬约束实现：
- **启动校验与协议生成阶段**：仅调用 `verify_bundle(..., include_test_h5=False)`，只核对 `p2_bundle_manifest.json` 元数据、`test_vol.txt` 与 18 例训练集零交集、以及 2,211 张训练 `.npz` 和 `shared_init.pth`，**绝不打开、列举或读取 `data/test_vol_h5` 目录**。
- **`--smoke` 冒烟自检阶段**：使用 `fusion3__present_div8` 跑 4 个训练步（断言所有 `_BatchNorm` 处于 `eval()` 且缓冲区统计量零变化），并自动选取 **18 例训练集中切片数最少的一例训练病人**（由 `train_npz` 组装 3D 体）验证完整体推理、双口径指标计算与 `Agg` PNG 绘图，**零接触 `test_vol_h5`**。
- **正式训练第 1–16 轮（`train_to_final`）**：不做任何中途 3D 体评估，每轮仅原子提交 `resume.pth` 与 `history.json`（含零成本训练奇点与梯度范数诊断）。
- **唯一最终盲评（`evaluate_final`）**：仅当第 16 轮完成且 `final_epoch16_model.pth` 与签名印章 `final_epoch16_commit.json` 落盘校验通过后，才首次调用 `verify_test_h5` 严格核验 12 个 `test_vol_h5/{case}.npy.h5` 的字节大小与 SHA256，并对每例测试卷执行**唯一一次** `f.predict`，将 `uint8` 三维预测掩膜压缩保存为 `predictions/{case}_pred.npz`。

### 1.4 Strict 主评测口径与 Official 论文兼容口径的定义及差异来源

针对每个测试病例同一次推理生成的 3D 预测掩膜 `pred` 与真实标签 `truth`（尺寸均为原生 $Z \times 512 \times 512$，体素间距按上游 2D 评测惯例取单位体素 `1`），脚本同时计算两套指标：

| 评测场景（器官类别 $c \in \{1,\dots,8\}$） | **Strict 主口径**（与 P2 完全一致） | **Official 兼容口径**（严格复刻 `official/2D/utils.py::calculate_metric_percase`） |
|---|---|---|
| $GT_c > 0$ 且 $Pred_c > 0$（正常检出） | $\text{Dice} = \frac{2|Pred_c \cap GT_c|}{|Pred_c| + |GT_c|}$，$\text{HD95} = \text{medpy.hd95}(Pred_c, GT_c)$ | 同左：$(\text{dc}(Pred_c, GT_c),\ \text{hd95}(Pred_c, GT_c))$ |
| $GT_c > 0$ 且 $Pred_c = 0$（整例漏检） | $\text{Dice} = 0.0$，$\text{HD95} = \sqrt{Z^2 + H^2 + W^2}$（整例 3D 对角线惩罚） | $\text{Dice} = 0.0$，$\text{HD95} = 0.0$（**漏检零距离幻觉**） |
| $GT_c = 0$ 且 $Pred_c = 0$（整例真值缺失且未误报） | 单器官记 `None`（**不计入该病例宏平均分母**） | $\text{Dice} = 0.0$，$\text{HD95} = 0.0$（**无器官却按 0 分拉低 8 类均值**） |
| $GT_c = 0$ 且 $Pred_c > 0$（整例真值缺失但发生假阳性误报） | 单器官记 `None`（误报体素单独计入 `volume_absent_fp_vox`） | $\text{Dice} = 1.0$，$\text{HD95} = 0.0$（**误报反而得满分 1.0**） |

> **关键方法学说明**：Synapse 测试集中若存在整例解剖缺失器官（如部分切除或先天/扫描范围缺失胆囊 `gallbladder` 等），Official 口径会出现反直觉现象——完全不误报（$Pred_c=0$）得 `Dice = 0`，而产生 1 个假阳性体素（$Pred_c>0$）反而得 `Dice = 1.0`；同时当模型发生整例漏检（$GT_c>0, Pred_c=0$）时，Official 口径赋予 `HD95 = 0.0` 的虚假最优边界距离。因此：
> - **Strict 口径**作为本研究的**主分析终点（Primary Endpoint）**，真实反映存在器官的分割精度与漏检边界惩罚，并通过 `volume_absent_fp_vox` 与 `slice_absent_fp_rate` 独立监控假阳性；
> - **Official 口径**作为**文献横向可比终点（Compatibility Endpoint）**完整并列汇报，且 `p3_statistical_tests.json` 中的 `missing_organs_by_case` 字段如实记录全部 12 例测试病人的整例缺失器官名单。

---

## 2. Colab 一键执行与分段断连恢复操作步骤

### 2.1 核对 Google Drive 现有文件（零重传）

确认 Google Drive 的 `/content/drive/MyDrive/LKA-Colab` 目录下存在 P2 已上传的两个数据包（**无需重新打包或上传任何文件**）：

```text
LKA-Colab/
  lka_p2_full_data.zip                  # 含 2,211 张 train_npz、shared_init.pth 及 12 例 test_vol_h5
  lka_p2_code.zip                       # 含 official/2D (943ee90) 与 4 个锁定辅助模块
  runs/
    p2_3fold_cv_2026/                   # 旧 P2 目录（代码硬保护，禁止覆盖）
    p2_3fold_present_dice_2026/         # 新 P2 目录（代码硬保护，禁止覆盖）
    p3_official_test12_2026/            # 本次 P3 独立输出目录（首次运行自动创建）
```

### 2.2 一键全量运行步骤（预估总耗时：约 1.5–2.5 小时）

由于 P3 在训练第 1–16 轮期间**完全取消了中途 3D 体推理与中途 HD95 计算**，每单元仅在训练结束后执行一次 12 例推理，单单元耗时显著低于 P2，4 个单元顺序跑完通常仅需 **1.5–2.5 小时**（视 Colab 分配 T4 / L4 / A100 而定）。

1. 在 Colab 打开 `notebooks/LKA_Colab_P3_official_test12.ipynb`（可通过 GitHub 分支 `codex/p3-official-test12` 直接打开或上传本地 `.ipynb`），点击「**运行时 → 更改运行时类型**」选择 **GPU**。
2. 确认参数表单 Cell 为默认锁定配置：
   ```python
   DRIVE_FOLDER = "/content/drive/MyDrive/LKA-Colab"
   OUT_SUBDIR = "runs/p3_official_test12_2026"
   GIT_REPO = "https://github.com/hqhqhq2/deformableLKA.git"
   GIT_REF = "codex/p3-official-test12"
   ARM = "all"
   ```
3. 点击「**运行时 → 全部运行**」并授权挂载 Google Drive。
4. 在「从 GitHub 拉取 P3 主脚本」Cell 的输出中，**复制并保存打印的 `Git commit SHA` 与 `run_colab_p3_test12.py SHA256`**。
5. 脚本自动先执行 `--smoke`（4 步 BN 冻结检查 + 最短训练病例 3D 双口径与 Agg 绘图自检），通过后按顺序训练并评估 4 个单元，每 30 秒自动刷新进度面板。
6. 全部 `4/4` 单元显示 `COMPLETE` 后，最底部的展示 Cell 自动渲染 `p3_summary_plots.png` 四联图、双口径总表、4 组配对检验表、8 器官对比表及 12 例逐例对照表。

### 2.3 分段运行与 Colab 断连恢复指南

- **主动分两次/四次运行**：若担心免费版 Colab 会话时长受限，可在表单中依次将 `ARM` 设为 `"original__legacy"`、`"fusion3__legacy"`、`"original__present_div8"`、`"fusion3__present_div8"` 分段运行。无论按何顺序分段完成，**当第 4 个单元达到 `COMPLETE` 时，脚本都会自动校验前 3 个已完成单元并生成全套五项汇总文件**。
- **训练中途断连恢复**：
  1. 重新连接 Colab GPU 运行时；
  2. 保持 `OUT_SUBDIR = "runs/p3_official_test12_2026"` 不变，推荐将 `GIT_REF` 填为首次记录的精确 `Git commit SHA`；
  3. 直接点击「全部运行」：
     - 已标为 `COMPLETE` 的单元经校验 `UNIT_CONFIG.json`、`final_epoch16_commit.json`、12 个压缩预测掩膜与 CSV 后**自动秒级跳过**；
     - 未完成训练的单元从最近原子提交的 `resume.pth` 精确恢复模型权重、AdamW 动量、余弦退火调度器及 Python / NumPy / PyTorch / CUDA / DataLoader / imgaug 全部随机数状态；
     - 若断连恰好发生在第 16 轮终权重落盘后的 12 例推理中途，脚本识别 `final_epoch16_commit.json` 后直接跳过训练，复用已落盘病例的 `{case}_pred.npz` 并仅补跑剩余未评估病例。
- **仅查看已有结果（无需 GPU）**：打开笔记本后直接运行参数表单与最后一个结果面板 Cell（或依次运行前两格与最后一格），即可从 Google Drive 读取并展示全部图表。

### 2.4 输出目录文件结构清单

```text
runs/p3_official_test12_2026/
  run_config.json                       # 实验身份、脚本 SHA256 与数据包清单 SHA256
  p3_protocol.json                      # 锁定的零自由度超参数、18/12 病例名单与 576 张中心切片
  original__legacy/
    UNIT_CONFIG.json
    history.json                        # 16 轮损失分量、影子损失、奇点率与梯度范数诊断
    final_epoch16_model.pth             # 唯一用于测试集评估的锁定第 16 轮权重
    final_epoch16_commit.json           # 终权重与历史记录的 SHA256 提交印章
    predictions/caseXXXX_pred.npz       # 12 例压缩 uint8 3D 预测掩膜（可供后续可视化复核）
    test12_evaluation.csv               # 12 例 Strict + Official 双口径逐例明细
    STATUS.txt                          # COMPLETE
  fusion3__legacy/ ...
  original__present_div8/ ...
  fusion3__present_div8/ ...
  p3_12cases_all_arms.csv               # 4 单元 × 12 例全指标对照表
  p3_arm_summary.csv                    # 4 单元双口径 Mean ± SD / Median 及 Ep16 奇点汇总
  p3_organ_summary.csv                  # 8 器官 × 4 单元双口径 n / Mean ± SD / Median
  p3_statistical_tests.json             # 4 组预注册配对 t 检验、Wilcoxon、胜平负与缺失器官说明
  p3_summary_plots.png                  # 四联发表级汇总图
```

---

## 3. 四组预注册统计检验的解读框架与论文汇报建议

`p3_statistical_tests.json` 以**测试病人（$N = 12$）**为独立配对统计单元，同时给出双侧配对 $t$ 检验 $p$ 值、双侧 Wilcoxon 符号秩检验 $p$ 值、病人内差值的 `Mean ± SD`、`Median` 及 `wins / ties / losses` 例数（由于 $N=12$ 样本量适中且 HD95 常呈偏态分布，论文中建议**同时报告 `Mean ± SD`、`Median` 与配对 $t$ / Wilcoxon 双检验 $p$ 值**）。

### 3.1 四组预注册检验的科学含义

1. **`primary_arch_present`（核心架构主检验：`fusion3__present_div8 − original__present_div8`）**
   - **回答问题**：在消除缺席类 Dice 梯度奇点后的健康训练条件下，相邻三切片跨层注意力/融合模块（`fusion3`）相比单切片 2D 基线（`original`）在独立测试集上是否带来泛化提升？以及提升集中在哪些器官（如右肾、胰腺、胆囊等跨层边界连续性敏感器官）与哪类错误（`organ_as_background` 漏检减少或 `organ_as_other` 类间混淆减少）？
2. **`loss_effect_on_fusion3`（新损失在 `fusion3` 上的独立泛化收益：`fusion3__present_div8 − fusion3__legacy`）**
   - **回答问题**：在完全相同的 `fusion3` 网络与训练序列下，仅将损失从 `legacy` 替换为 `present_div8`，能否在独立测试集上复现 P2 所发现的防坍缩大幅增益？配合 `p3_summary_plots.png` 图 3 的 `absent_singularity_frac` 曲线，构成“机制诊断（奇点率归零）→ 样本外测试集泛化增益”的完整因果证据链。
3. **`loss_effect_on_original`（新损失在 `original` 上的独立泛化收益：`original__present_div8 − original__legacy`）**
   - **回答问题**：`present_div8` 的修复收益并非针对 `fusion3` 定制的特设技巧（ad-hoc trick），而是对标准 2D 单切片分割基线同样普遍成立的基础损失函数改进。
4. **`arch_under_legacy_and_interaction`（旧损失下的架构对比 `fusion3__legacy − original__legacy` 及 `2 × 2` 交互项）**
   - **交互项定义**：
     $$\Delta_{\text{interaction}} = (\text{fusion3}_{\text{present}} - \text{original}_{\text{present}}) - (\text{fusion3}_{\text{legacy}} - \text{original}_{\text{legacy}})$$
   - **回答问题**：评估旧损失 `legacy` 的末期坍缩噪声是否掩盖甚至扭曲了跨切片融合架构的真实表现。若 $\Delta_{\text{interaction}} > 0$（对 Dice）或旧损失下架构差值方差显著更大，则直接证明：**在医学多器官 2D/2.5D 分割基准测试中，先修复缺席类别 Dice 奇点是公允评估架构改进的必要前提**。

### 3.2 不同实验结果情形下的客观严谨论文汇报写法建议

预注册终验的核心价值在于**无论 $p$ 值是否跨过 $0.05$，结果都具有完全可信的无偏证据效力**。论文撰写时请遵循以下分级客观表述原则：

- **关于损失修复效应（`loss_effect_on_fusion3` 与 `loss_effect_on_original`）**：
  - 结合训练期 `absent_singularity_frac`（`legacy` 显著非零且伴随末期影子损失阶梯式下跌，而 `present_div8` 全程为 `0%`）与独立测试集固定 Epoch 16 的双口径提升，明确汇报：移除缺席类别在批大小 1 下的虚假满额 Dice 奖励，在不引入任何额外超参数或推理开销的前提下，在独立测试集上稳定消除了末期前景漏分（对比 `organ_as_background` 降幅）。
- **关于跨切片融合架构效应（`primary_arch_present`）的三种可能情形**：
  1. **情形 I：测试集均值提升且统计显著（$p < 0.05$）**
     - 汇报：“在预注册的 12 例独立测试集固定第 16 轮盲评中，`fusion3__present_div8` 相比 `original__present_div8` 取得了 `+X.XX ± Y.YY pp` 的 Strict Macro Dice 净提升（中位差 `+M.MM pp`，12 例中胜出 `W/12` 例，配对 $t$ 检验 $p = \dots$，Wilcoxon $p = \dots$），与 P2 三折交叉验证（`+1.09 pp`）方向及量级一致，证实轻量跨切片融合能够有效改善三维层间一致性。”
  2. **情形 II：测试集点估计正向（与 P2 `+1.09 pp` 方向一致，胜例占优），但因 $N=12$ 检验效能有限导致 $p \ge 0.05$**
     - **严禁事后调参或改挑最佳轮次**！应如实汇报点估计、效应量一致性与统计功效边界：“在严格锁死第 16 轮权重的 12 例独立测试集上，`fusion3__present_div8` 相对 `original__present_div8` 保持正向平均增益 `+X.XX ± Y.YY pp`（胜出 `W/12` 例），效应方向及幅度与 18 例三折交叉验证（`+1.09 pp`）吻合；受限于官方测试集固定样本量（$N=12$）的统计检验效能，该 ~1 pp 量级的架构增益未达双侧 $\alpha=0.05$ 显著性阈值（$p = \dots$），而损失函数修复 `present_div8` 则贡献了主导航向的显著泛化收益（`+A.AA pp`, $p = \dots$）。”这种区分**主次贡献量级**的诚实写法在顶会/期刊审稿中极具说服力。
  3. **情形 III：测试集架构差值接近零或仅在特定器官提升**
     - 如实汇报整体无显著差异，同时依托已保存的 `p3_organ_summary.csv` 与 `predictions/{case}_pred.npz` 按解剖特征做探索性误差剖析（明确区分“预注册主结论”与“事后按器官探索性分析”），指出在切片采样（每例 32 张中心切片）与 2D 主干约束下，损失奇点消除是性能跃升的主因，而三切片局部融合的收益受限于层厚/器官跨层形变幅度。
- **关于双口径并列汇报规范**：
  - 正文主表统一以 **Strict 口径**（仅对真值存在器官求均值、整例漏检施以体素对角线 HD95 惩罚）为准，并在表注或附录并列给出 **Official 口径**（`calculate_metric_percase` 八类平均），同时引用 `missing_organs_by_case` 明确指出存在整例缺失器官的测试病例编号及两种口径产生固定数值偏移的数学原因，确保与上游 D-LKA / TransUNet 文献完全透明可比。
