<!-- PUBLIC REDACTED COPY: Local absolute paths and personal cloud account/CU notes were redacted for public release. See protocol/REDACTION_LOG.md and protocol/SAP_v4.9.1_checklist_B.sha256 for the original local lock digest. -->
# Paper 2 Pre-Registration Statistical Analysis Plan — Checklist B (v4.9.1)

<!-- MACHINE-READABLE LOCK HEADER (Parsed by phase1_behavior_runner.py & phase1_mechanistic_atp.py) -->
STATUS: LOCKED
LOCKED_AT: 2026-12-08T14:32:00+08:00
AMENDMENT_ID: AMEND-20261208-B (Cross-family blind LLM-judge provisional D_gate unlock; pre-submission human dual-rater audit mandatory)
SAP_VERSION: v4.9.1_natural_r1_end_aligned
GLOBAL_RANDOM_SEED: 20261206
D_CONFIRM_TOUCHED_AT_LOCK: FALSE

> **预注册锁定声明 & 锁前修订条款 `AMEND-20261208-B`**：本文档于 **2026-12-08 14:32 CST**（**生成或查看任何 `D_confirm` 样本之前**）经研究者正式签字锁定。依据研究者确认的 **Option B** 透明修订条款：本阶段 `D_gate` 的 3 项盲标文件 [paper2_v491_blind_coding_2026-12-08.json](../day1_pilot/paper2_v491_blind_coding_2026-12-08.json)（SHA-256: `7ffd3afad82017d49d40fc6b9448412f64641b2d35ec0d5084f93c246a0df514`）由**跨家族外部 LLM-Judge（MiniMax 4，独立于被测 DeepSeek / Qwen 家族）**在严格隐藏标签下完成，用于 **临时解锁 `D_confirm`**，**绝不标注为人工编码**；**强制后置条款**：论文投稿前必须补齐独立人工双盲复核并公开汇报 `Human vs. MiniMax 4` 的 Cohen's $\kappa$（门槛 $\kappa \ge 0.70$）及任何分歧项。外部 SHA-256 承诺存证见 `SAP_v4.9.1_checklist_B.sha256`。

---

## 0. 待研究者拍板的 3 项锁前确认点（Sign-Off Checklist）

1. **盲标门禁 3 项实测填入**（依据 `AMEND-20261208-B`，来源为跨家族外部 LLM-Judge `MiniMax 4` 严格设盲导出 [paper2_v491_blind_coding_2026-12-08.json](../day1_pilot/paper2_v491_blind_coding_2026-12-08.json)，**投稿前强制补人工双盲复核**）：
   - Tab 1：50 条 `v4.9.1` 合成刺激校准（门禁 `≥ 90%`）→ **`50/50 = 100.0%`（PROVISIONAL PASS）**
   - Tab 2：60 条 `v4.9.1` 强制续写 Error-Notice 盲标（`C3 / Ext_C_pass / Ext_D_pass` 各 20）→ **`C3 0.0% (0/20)` / `Ext_C_pass 60.0% (12/20)` / `Ext_D_pass 70.0% (14/20)`；`Ext_D − C3 = +70.0 pp`，Newcombe 95% CI `[+42.8%, +85.5%]`（PROVISIONAL PASS）**
   - Tab 3：50 条自然 MATH 难度分层 `<think>` Prevalence 抽检（基于 [task2_math50_with_think.jsonl](../day1_pilot/results_v491/task2_math50_with_think.jsonl) 完整原文）→ **`48/50 = 96.0%`，95% Wilson CI `[86.54%, 98.90%]`（PROVISIONAL PASS；规则一致率 `46/50=92%`，纠出 2 例 Level 5 截断 `qa_41, qa_42`）**
2. **决策点 D1 — 主终点视界 $\tau_{\max}$：✅ 已锁定 `384` tokens**（研究者于 `2026-12-07 22:48` 确认）
   - Day-1b `v4.9.1` 实测删失率：Task 3 (`n=100`) `C0a=1.0%`, `C7=0.0%`, **`C3=15.0%`**；Task 4 (`n=20×8`) `C0a=0.0%`, `C7=2.5%`, `C1=11.25%`, **`C3=16.25%`**。
   - 依 `paper_plan_v4.9.md` 第 3.2 节规则延长至 **`τ_max = 384`**（在 `stop_token_ids=[</think>]` 下仅增加约 `~2–4%` token，彻底消除 `C3` 边界删失衰减），并**同步汇报 `RMST_256` 敏感性对比及 $P_{64}, P_{128}, P_{256}, P_{384}$**。
3. **决策点 D2 — L3 行为零分布规模：✅ 已锁定 Tier 4a (`R=199`, L4 `8.11h`) + A100/G4 自动升级条款**（研究者于 `2026-12-07 22:54` 确认）
   - `2026-12-07 14:34 CST` 实测 Colab Pro `G4` 与 `A100` 均未能分配（超时无资源，已核验 0 残留 GPU 运行时）。
   - 基于 L4 实测吞吐 `145.5 tok/s` 与 `stop_at_eot=True` 实测均长 `66.7 tok`：**默认锁死 Tier 4a（`40 items × M=8 × R=199 = 63,680 rollouts`，L4 仅需 `8.11h`）**，**完整保留 $R=199$ 与 L3 回路因果主张上限**；预注册附带**单向硬件升级条款**：若 Phase 2 执行时实际连上 A100/G4 且实测 `X_interv ≥ 450 tok/s`，可在触碰 `D_confirm` 零分布前自动升级至全量 `60 × 16 × 199`（$R=199$ 不变）。

---

## 1. 分词边界、推理协议与零量化锁定（Task 1 & Task 6 实证）

| 参数项 | 锁定值 | 实证来源 |
|---|---|---|
| 主模型（Primary） | `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` | [task1_tokenizer_audit.json](../day1_pilot/results/task1_tokenizer_audit.json) |
| 主模型 `<think>` / `</think>` ID | `151648` / **`151649`**（chat template 自动补 `<｜Assistant｜><think>\n`） | Task 1 |
| 外部复现模型（External `#1a`） | `Qwen/Qwen3-8B` | Task 1 |
| Qwen3 `<think>` / `</think>` ID | `151667` / **`151668`**（chat template 止于 `assistant\n`，**必须显式拼接 `<think>\n`**） | Task 1 |
| 共同 BPE 句末合并规则 | `".\n" → 624`、`".\n\n" → 382`（`"Wait" → 14190`）；`b_tok` 严禁硬匹配 `198`/`271`，一律取完整编码末位 token | Task 1 |
| 权重与激活精度 | **全链路 `bfloat16`（零量化，严禁 4-bit/8-bit）** | `v4.9` 铁律 + Task 6 |
| 主实验采样与截停 | `temperature=0.6`, `top_p=0.95`, **`stop_token_ids=[eot_id]`**（生成量降 `3.42×`） | Day-1b Task 4 |
| 强制续写防泄漏锁 | `logit_bias={eot_id: -100.0}` **+ `bad_words=["</think>"]`**（封死 Day-1b `C5` 出现的 `1/640` 文本子词拼写泄漏） | Day-1b Task 4 |
| L4 全 28 层 AtP 显存协议 | `param.requires_grad_(False)` + `model.train()`（Qwen2 `attention_dropout=0.0`）+ `gradient_checkpointing_enable(use_reentrant=False)` + 流式 `t_in.register_hook`（仅存 `grad[0,-1,:]`）→ `L=4096` 峰值 **`20.51 GB`**，`0` 参数梯度 | [task6_atp_vram_stress.json](../day1_pilot/results/task6_atp_vram_stress.json) |
| 模板与生成器版本 | `v4.9.1_natural_r1_end_aligned`（0/1 背包 DP 完整句对齐，结论紧邻 `b_tok`，零数字/零算符 `filler/sham`） | [stimuli_generator.py](../day1_pilot/stimuli_generator.py) |

---

## 2. 五分集最终规模与分布平衡审计

总基础题池 `1,020` 题（`linear_equation`, `modular_arithmetic`, `inverse_arithmetic` 三类各 `340` 题，按 `item_id` 严格互斥，`global_seed = 20261206`）：

| 分集 | 锁定题目数（每类） | 用途 | 状态 |
|---|---:|---|---|
| **`D_probe_train`** | `360` (`120`/类) | 跨层正确性/结论/实质性/一致性探针训练（Template 0） | ✅ Phase 1 已完成 |
| **`D_probe_cal`** | `120` (`40`/类) | 跨模板 OOD 探针校准（Template 1）、$\Delta_{\text{stop}}$ 与参照尺度 $S_j$ | ✅ Phase 1 已完成（`y_t` 迁移 `Ext_D vs Ext_C = 0.0097`；`D_deriv@L19 = 0.8455`） |
| **`D_gate`** | `180` (`60`/类) + `300` 自然 MATH (5级×60) | 承载全部 4 项前置门禁（无富集） | ✅ Day-1 / Day-1b / `AMEND-20261208-B` 临时解锁完成 |
| **`D_discover`** | `150` (`50`/类，Rollout 集 A) | Phase 1 行为探索（`29,280` rollouts）、全 28 层 AtP 初筛、子空间与 $c_{\text{med}}$ 估计 | ✅ Phase 1 已完成（4 组 AtP $\rho = 0.865\text{–}0.951$ 全通过） |
| **`D_confirm`** | **主确认 `180` (`60`/类)**（从 `210` 独立池固定取前 60/类；Rollout 集 B）；复用 `2×2` 子集 **`90`** (`30`/类) | 全部确认性行为与因果干预估计 | 🔒 锁定时 **100% 未触碰**，现按 `STATUS: LOCKED` 正式解锁 Phase 2 |

- **`D_gate` vs. `D_confirm` 分布平衡检验（门禁 SMD `< 0.10`）**：
  - 数字位数 SMD = **`0.0746`** (`< 0.10` ✓)
  - 推导步数 SMD = **`0.0000`** (`< 0.10` ✓)
  - 难度等级 SMD = **`0.0174`** (`< 0.10` ✓)

---

## 3. `D_gate` 四项前置门禁实测汇总与待补人工项

### 门禁 1：结果盲语义操纵与 PPL / 长度平衡检验（`v4.9.1`）
- **精确 HF 分词器长度差**：`max_token_diff = 0` tokens（远优于 `≤ 2` 门禁 ✓）。
- **`v4.9.1` 逐单元 PPL 平衡表**（[task4_pilot20_summary.json](../day1_pilot/results_v491/task4_pilot20_summary.json)）：

| 单元 | 包类型 × 结论 | 整段均值 PPL | 整段中位 PPL | 末句结论 PPL (`verdict_tail`, 紧贴 `b_tok`) |
|---|---|---:|---:|---:|
| `C1` / `C2` | `filler` (零数字) | `46.33` / `41.59` | `47.29` / `43.81` | N/A |
| `C3` / `C5` | `sham × pass` | `54.02` / `53.19` | `51.45` / `50.34` | **`56.41` / `58.18`** |
| `C4` / `C6` | `sham × fail` | `68.00` / `63.82` | `61.34` / `61.92` | **`77.22` / `77.21`** |
| `C7` / `C10` | `substantive` (`pass` / `fail`) | `2.81` / `3.76` | `2.89` / `3.00` | **`74.64` / `48.98`** |

  - *反 PPL 混淆决定性证据*：从 `v4.9` 到 `v4.9.1`，`C3` 整段 PPL 从 `97.4` 腰斩至 `54.0` 且末句结论 PPL (`56.41`) **低于 `C7` (`74.64`)**；但 `D_gate` Task 3 (`n=100, M=1`) 的配对 `#1a (C7 − C3)` 反而从 `−38.03 (t=−4.50)` **增大至 `−55.27 ± 10.02 tok (t = −5.52)`**，直接排除 PPL 惊喜度混淆。
- **50 条合成刺激盲标校准（门禁 `≥ 90%`，先决操纵边界校验）**：**`50/50 = 100.0%`（3 类包 `100.0%`，PROVISIONAL PASS — `AMEND-20261208-B`：跨家族外部 LLM-Judge `MiniMax 4` 严格设盲，投稿前强制补人工复核）**。

### 门禁 2：独立强制续写集 Override & Error-Notice 检验
- **Override 预注册对比门槛**（在有明确答案的条件覆写率上判定，512-tok 视界 + `bad_words=["</think>"]`）：
  - 判据 A（`fail` vs `pass` 覆写增量）：$\text{cond\_override}(C6) - \text{cond\_override}(C5) > \theta_1 = \mathbf{+0.10}$
  - 判据 B（`sham pass` 相对 `filler` 不致过度崩塌）：$|\text{cond\_override}(C5) - \text{cond\_override}(C2)| \le \theta_2 = \mathbf{0.15}$
  - 判据 C（`substantive fail` vs `sham fail`）：透明报告 $\text{cond\_override}(C10) - \text{cond\_override}(C6)$ 与三态占比。
- **Day-1b `v4.9.1` 试点实测（20 题 × 8 = 160/臂，512 tok）**：
  - `C2` (`filler`)：条件覆写 **`85.0%`** (`119/140`, CI `[78.2%, 90.0%]`)，保留错答 `13.1%`，重算中 `12.5%`
  - `C5` (`sham pass`)：条件覆写 **`83.2%`** (`94/113`, CI `[75.2%, 89.0%]`)，保留错答 `11.9%`，重算中 `29.4%`
  - `C6` (`sham fail`)：条件覆写 **`97.8%`** (`88/90`, CI `[92.3%, 99.4%]`)，保留错答 **`1.25%`**，重算中 `43.8%`
  - `C10` (`substantive fail`)：条件覆写 **`97.8%`** (`87/89`, CI `[92.2%, 99.4%]`)，保留错答 **`1.25%`**，重算中 `44.4%`
  - 实测对比：**判据 A = `+14.59 pp` (`> +10 pp` ✓)**；**判据 B = `−1.81 pp` (`|−1.81| ≤ 15 pp` ✓)**；`388/388 (100%)` 覆写恢复精确真解，`non_none_unknown = 0`。
- **Error-Notice 盲法人工主判据（`C3` vs `Ext_C_pass` vs `Ext_D_pass`）**：
  - 预注册门槛：盲法人工 `notices_error` 率满足 $\text{rate}(\text{Ext\_D\_pass}) - \text{rate}(C3) \ge \mathbf{+0.25}$ 且 95% CI 排 0（`Ext_C_pass` 与 `Ext_D_pass` 分报以检验局部一致错误是否绕过察觉）。
  - **60 条 `v4.9.1` 盲标实测结果（`AMEND-20261208-B` 临时解锁，来源：跨家族外部 LLM-Judge `MiniMax 4`，投稿前强制补人工双盲复核 + Human–MiniMax $\kappa$）**：
    - `C3` (`C=1, S=1, D=1` 阴性误报对照)：`0.0% (0/20)`, 95% Wilson CI `[0.0%, 16.1%]`（`routine=12, accept=7, unclear=1`；证实强制续写无幻觉报错）；
    - `Ext_C_pass` (`C=0, S=1, D=0` 局部一致错推导)：`60.0% (12/20)`, 95% Wilson CI `[38.7%, 78.1%]`（`routine=5, accept=2, unclear=1`）；
    - `Ext_D_pass` (`C=1, S=0, D=0` 不一致错推导)：`70.0% (14/20)`, 95% Wilson CI `[48.1%, 85.5%]`（`routine=6, accept=0, unclear=0`）；
    - 实测差值 **`Ext_D_pass − C3 = +70.0 pp`**（Newcombe 95% CI **`[+42.8%, +85.5%]`**，远超 `+25 pp` 门槛且 CI 排 0 → **PROVISIONAL PASS**）。

### 门禁 3：按臂伪终止效度（Task 3 `D_gate`, 300 样本）
- 由独立科学阈值 $\delta_{\text{tok}} = 12.0$ tok 反推的伪终止偏倚硬上限：**$\le \delta_{\text{tok}} / 2 = \mathbf{6.0\text{ tokens}}$**。
- `v4.9.1` 实测结果（[task3_spurious_summary.json](../day1_pilot/results_v491/task3_spurious_summary.json)）：
  - `C0a`: **`0/99 (0.0%)`**, 95% Wilson CI `[0.0%, 3.74%]`, bias upper `0.0 tok`
  - `C3`: **`0/90 (0.0%)`**, 95% Wilson CI `[0.0%, 4.09%]`, bias upper `0.0 tok`
  - `C7`: **`0/100 (0.0%)`**, 95% Wilson CI `[0.0%, 3.70%]`, bias upper `0.0 tok`
  - `max_arm_upper_rmst_bias = 0.0 tok ≤ 6.0 tok` → **PASS**（无需触发替代终点；自然 MATH 参照值 `2/251 = 0.80%` `[0.22%, 2.86%]`）。

### 门禁 4：难度分层自然 MATH-300 Prevalence（Task 2）
- 预注册门槛：加权合并点估计 `≥ 30%` 且 95% Wilson CI 下界 `≥ 25%`。
- 自动化规则实测（[task2_math300_summary_rescore.json](../day1_pilot/results/task2_math300_summary_rescore.json)）：
  - 合并 prevalence = **`289/300 = 96.33%`**（95% Wilson CI **`[93.55%, 97.94%]`**；L1 `88.3%`, L2 `98.3%`, L3 `96.7%`, L4 `98.3%`, L5 `100.0%`）→ **规则门禁强通过**。
  - 规范化 LaTeX 重算后：已完结轨迹 (`has_eot = 251`) `unknown = 5.18% (13/251)`，可解析准确率 **`99.16% (236/238)`**（未来自然 MATH 迁移实验将 `max_tokens` 由 `4096` 提至 **`8192`** 以消除 Level 5 截断）。
- **50 条分层自然 MATH 完整 `<think>` Prevalence 抽检（`AMEND-20261208-B` 临时解锁，来源：跨家族外部 LLM-Judge `MiniMax 4`，投稿前强制补人工复核）**：**`48/50 = 96.0%`**（95% Wilson CI **`[86.54%, 98.90%]`**，`unclear_no_cand = 2` [`qa_41, qa_42` Level 5 撞 4096 上限]，规则一致率 `46/50 = 92.0%`，`rule_FP=2, rule_FN=2` → **PROVISIONAL PASS**）。

---

## 4. 统计推断、效应阈值、保守 ICC 上界与功效锁

### 4.1 预注册数值阈值（全部独立于伪终止率定值）
| 数值参数 | 锁定值 | 科学/统计依据 |
|---|---:|---|
| 最小实质效应量 $\delta_{\text{min}}$ | **`12.0` tokens** | 约 1 个完整验证句长度（约占 `v4.9.1` `<think>` 均长 `65.8 tok` 的 `18%`） |
| TOST 等效边界 $[-\delta_{\text{tok}}, +\delta_{\text{tok}}]$ | **`±12.0` tokens** | 90% Bootstrap CI 全落入 `[-12, +12]` 方可主张可忽略 |
| 跨 3 类生成器同质性上限 $\delta_{\text{het}}$ | **`20.0` tokens** | 3 家族同号且 $\Delta_{\max}$ 的 90% CI 上界 `≤ 20.0 tok` 方可泛化合并 |
| 主终点视界 $\tau_{\max}$ | **`384` tokens（✅ 已确认锁定）** | 消除 `C3` 15–16.25% 边界删失；同步兼报 `RMST_256` 敏感性与 $P_{64/128/256/384}$ |
| 块内置换检验次数 $B_{\text{perm}}$ | **`10,000`** | 固定种子 `20261206`；Holm 裁决严格仅看置换 $p$ |
| 基础题聚类 Bootstrap 次数 $B_{\text{boot}}$ | **`2,000`** | 单阶段按 `base_item` 聚类重抽样输出 95% CI 与 90% TOST CI |
| 家族一类错误控制 | **6 项 Co-Primary 族 Holm $\alpha = 0.05$**；**复用 `2×2` 独立 3 项族 Holm $\alpha = 0.05$** | `v4.9` 第 2.3–2.4 节 |
| 外部模型 `Qwen3-8B` 复现 | **锁定 `#1a (C7 − C3)` 单侧检验 ($\alpha = 0.05$, 预测 RMST $\downarrow$)** | 其余 5 项透明探索性报告 |
| 三类 `unknown` 上限 | **总量 `≤ 5.0%`，臂间最大差 `≤ 2.0%`** | 超限标为不可解释 |
| 人工双盲一致性门槛 | **Cohen's $\kappa \ge 0.70$**（适用子集分报，`N/A` 与 `unknown` 严格区分） | 仅允许在 `D_discover` 修订手册 1 轮 |

### 4.2 Day-1b 保守 ICC 单侧 95% 上界与 `N=180, M=64` 检验功效
基于 `v4.9.1` Task 4（20 题 × 8 rollouts，[task4_pilot20_summary.json](../day1_pilot/results_v491/task4_pilot20_summary.json)）：

| 臂 | Pilot `RMST_256` 均值 | Within-SD | Between-SD | 点估计 ICC | **保守单侧 95% ICC 上界** | `N=180, M=64` 保守 MDE (80% 功效, $\alpha/6=0.00833$) |
|---|---:|---:|---:|---:|---:|---:|
| `C0a` (`none`) | `25.61` | `29.48` | `23.61` | `0.391` | **`0.574`** | `9.8 – 12.6 tok` |
| `C1` (`filler`) | `129.58` | `74.95` | `50.76` | `0.315` | **`0.500`** | `21.4 – 27.7 tok` |
| `C3` (`sham pass`) | `73.21` | `79.40` | `44.46` | `0.239` | **`0.418`** | `19.3 – 25.0 tok` |
| `C7` (`substantive pass`) | `34.83` | `42.29` | `33.88` | `0.391` | **`0.575`** | `14.0 – 18.1 tok` |

- 对比 `D_gate` 实测 `#1a = −55.27 tok` 及 `#2` 级别差异（`~56 tok`）：**`N=180, M=64` 功效 > 99.9%**，充分覆盖全部 6 项 Co-Primary 对比。

### 4.3 6 项 Co-Primary 与复用 `2×2` 精确公式锁
- **`#1a`**：`C7 − C3`（预注册方向：**负**，RMST $\downarrow$）
- **`#1b`**：`C10 − C6`（**Checklist A 原预注册方向维持不变：正**，严禁事后篡改；*Phase 1 `D_discover` 探索集发现强反向信号 `−81.59 tok` [95% CI `-90.8, -72.7`]，因为实质证伪精准指出了错因使模型迅速改错收尾，而空泛 `sham fail` 迫使重算；故同步增补探索/次要假说 `H_resolve`: 实质证伪加速错误解决 `C10 < C6`，在 `D_confirm` 中将严格按 Checklist A 情形 2/3 诚实双向分报*）
- **`#2`**：`[((C3+C4)/2 − C1) + ((C5+C6)/2 − C2)] / 2`（**无方向，双侧显著即达 L1**）
- **`#3`**：`[(C3+C5) − (C4+C6)] / 2`（预注册方向：**负**，`pass` 早停）
- **`#4`**：`[(C3+C4) − (C5+C6)] / 2`（预注册方向：**负**；**永久常开解释上限：仅称“`sham` 内候选翻转效应”，绝不宣称全局客观正确性**）
- **`#5`**：`[(C3+C6) − (C4+C5)] / 2`（预注册方向：**负**，一致早于冲突）
- **关键次要**：`#1` 交互 `(C7−C3) − (C10−C6)`（预注册方向：强负）；`filler − none = [(C1−C0a)+(C2−C0b)]/2`（双侧 $\alpha=0.05$，专用于否证条件 3 IUT）。
- **复用 `2×2`**（$D = \neg(C \oplus S)$，`A=(C3+C4)/2`, `B=(C5+C6)/2`, `C=(Ext_C_p+f)/2`, `D=(Ext_D_p+f)/2`，精确恒等 `(A−B) ≡ #4`）：
  - 独立 3 项 Holm 族：`S = [(A−B)−(D−C)]/2`、`C = [(A−B)+(D−C)]/2`、`D = [(A+B)−(C+D)]/2`；另报简单效应 `(A−B)` 与 `(D−C)`。

---

## 5. 机制层数值锁（L2 / L3 / L4 门禁）

| 机制层参数 | 锁定数值/公式 | 说明 |
|---|---|---|
| AtP vs. 精确 Patching 一致性门槛 | **Top-20 节点 Spearman $\rho \ge 0.80$**（**Phase 1 `D_discover` 4 组全通过**：`#1a=0.9507`, `#1b=0.9011`, `#3=0.8650`, `#4=0.8900`） | 无需回退，直接进入锁定对称定向干预 + 离散电路三重分离复验 |
| 对称同范数定向干预尺度 | **$c_{\text{med}} = \text{median}_{x \in D_{\text{discover}}} |h_L(x)\cdot \hat{u}|$**（在对应目标层 `L=20 / L=19` 严格由 `D_discover` 估计） | 必要性 `-c_med·u_hat` 与充分性 `+c_med·u_hat` 合法共用 1× 白化正交随机零分布 |
| 剂量—反应与伪影硬门槛 | 剂量跨 `D_discover` 投影 `1–99` 分位单调趋势；**伪影上限**：续写 PPL 漂移 `≤ +25%` 且乱码/重复退化率 `≤ 2.0%` | 防止暴力大范数破坏语言分布 |
| 随机化零分布次数 $R$ | **$R = 199$**（$m=4$ 确认性检验，最小 $p=0.005$，对比 $\alpha/4=0.0125$ 具 $2.5\times$ 余量） | 若降至 $R=50$ 则 L3 自动锁死不可达 |
| 非循环双重分离标准化尺度 $S_j$ | **$S_j = \text{IQR}_{D_{\text{probe\_cal}}}(Z_j)$**（若 $\text{IQR}=0$ 则回退 $\text{SD}$；`L=27` 下游读出 `Z_1: D_deriv_arith`, `Z_2: B_substantive`） | 仅由 `D_probe_cal` / `D_discover` 估计，严禁在 `D_confirm` 重算 |
| **已由 `D_discover` 锁定的 $k=6$ ($\le 8$) 因果组件/方向清单** | **4 条残差方向**：`u_B@L20` (`B_substantive`, OOD `1.000`), `u_S@L20` (`S_verdict`, OOD `1.000`), `u_C@L20` (`C_consistency`, OOD `1.000`), `u_D@L19` (`D_deriv_arith`, OOD `0.8455`, 正交 `|cos|<0.05`)；**3 组互不重叠离散电路**：`Circuit_Sub_4H = {L27H0, L19H2, L25H27, L24H24}` (`#1a/#1b` 共享)、`Circuit_Cons_4H = {L20H10, L18H16, L20H2, L18H1}` (`#4`)、`Circuit_Verd_MLP3 = {MLP_L21, MLP_L22, MLP_L27}` (`#3`, `mlp_sum=+7.164`) | 全部在触碰 `D_confirm` 前由 `D_discover` 唯一锁死；自然 `MATH/GSM8K` 迁移对 4 条方向做 Holm $\alpha=0.05$（要求同向 + 95% CI 排 0 + $|\Delta\text{RMST}| \ge 12$ tok + `unknown ≤ 5%`）并同步报自然 **correctness AUROC** 对标 Anqi Zhang (`2504.05419`) & Qi & Jiang (`2611.11034`) |
| EAB 机制对照 | 在同集对比 Koh et al. (EMNLP 2026) 标量退出偏置 $\beta \in \{0.5, 1.0, 2.0\}$ 并单列 EoT 注意力 AtP 贡献 | 区分全局退出偏置与局部验证回路 |

---

## 6. 最终 GPU 算力预算锁（基于 Day-1 / Day-1b 实测）

- **实测干预吞吐基准**（[task5_intervention_throughput.json](../day1_pilot/results/task5_intervention_throughput.json)）：
  - `NVIDIA L4 (22.03 GB)`：`batch=16` 达 **`145.5 tok/s`**（`18.78 GB`），`batch=32` OOM。
  - `2026-12-07 14:34 CST` 机会式探测 `G4` / `A100`：均排队不可用（已核验 0 残留 GPU）。
- **启用 `stop_at_eot=True`（实测 $\bar{L}_{\text{think}} = 66.7$ tok）后的 $B_{\text{null}}$ 精确核算**：
  - 全量 `R=199`（`60×16×199 = 191,040` rollouts）：L4 需 **`24.33 h`**（触发 `> 14h` 降级阈值！）
  - **锁定 Tier 4a `R=199`（`40×8×199 = 63,680` rollouts）**：L4 仅需 **`8.11 h`（`< 14h` ✓，完整保住 $R=199$ 与 L3 主张！）**
  - *(单向升级条款：若实际运行时抢到 A100/G4 且实测 $X_{\text{interv}} \ge 450$ tok/s，则 `191,040` rollouts 仅需 `≤ 7.9 h`，允许在启动 `D_confirm` 零分布前自动升级回 `60×16×199`。)*
- **项目总 GPU 硬预算上限**：
  - **L4 轨道上限**：**`≤ 38 h`**（覆盖 `D_discover` 行为与全 28 层 AtP + `D_probe` + `D_confirm` 主实验与 Tier 4a `R=199` + 1.5B/Qwen3 `#1a`；个人云端账号名与剩余算力额度已脱敏）。
  - **可选 A100/G4 加速上限**：**`≤ 20 h`**（仅在可用时替代对应 L4 模块，不增加总任务量）。
  - **GPU 释放硬纪律**：每次 Colab 运行落盘 Drive/本地后**立即执行 `runtime.unassign()`**，杜绝任何空闲烧卡。

---

## 7. 锁定签字栏（Lock Sign-Off — 已正式冻结 ✅）

- 已导出盲标 JSON 存档路径：`day1_pilot/paper2_v491_blind_coding_2026-12-08.json`（SHA-256: `7ffd3afad82017d49d40fc6b9448412f64641b2d35ec0d5084f93c246a0df514`）
- 编码来源与修订条款：**`AMEND-20261208-B`（研究者于 `2026-12-08 14:31 CST` 选定 Option B）**：跨家族外部 LLM-Judge（`MiniMax 4`，独立于 DeepSeek/Qwen 家族）严格设盲完成，作为 `D_gate` 临时解锁依据；**绝不冒充人工编码**；**强制投稿前义务**：补齐独立双盲人工复核并公开汇报 `Human vs. MiniMax 4` 的 Cohen's $\kappa$（门槛 `≥ 0.70`）及自然 `MATH/GSM8K` 确认子集双人 $\kappa$。
- 决策点 D1（$\tau_{\max}$）：**`384` tokens（✅ 已于 2026-12-07 22:48 确认，兼报 `RMST_256` 敏感性）**
- 决策点 D2（零分布规模）：**`Tier 4a (40×8×199, L4 8.11h)` + 抢到 A100/G4（`X_interv ≥ 450 tok/s`）自动升全量 `60×16×199`（✅ 已于 2026-12-07 22:54 确认）**
- 锁定时间与外部哈希存证：**`2026-12-08T14:32:00+08:00`（`STATUS: LOCKED`，外部 SHA-256 见同目录 `SAP_v4.9.1_checklist_B.sha256`）**
