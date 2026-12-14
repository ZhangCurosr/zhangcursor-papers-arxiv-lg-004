---
title: "WHEN-SPARSE-REWARD-MEETS-DENSE-DISTILLA-TION-TRAINING-DYNAMI"
source: https://arxiv.org/pdf/2609.34849v1.pdf
model: agnes-2.5-flash
chunks: 4
summarized_at: "2026-12-14 06:51:52"
---

# 论文速读：WHEN-SPARSE-REWARD-MEETS-DENSE-DISTILLATION-TRAINING-DYNAMICS

## 一句话总结

本文系统分析了 RLVR（可验证奖励强化学习）稀疏 sequence-level 信号与 teacher distillation 密集 token-level 信号在 scalar mixing 联合训练中的冲突机制（量级淹没与局部方向冲突），并提出 M3 家族方法（M3-Select / M3-Soft / M3-Norm），通过在残差层面做量级归一化并用 cross-signal NTK 在 token 粒度分配 teacher 权重，使 500 步长时程 GSM8K 训练成为唯一无崩塌的方案（M3-Select Full mean 0.835 vs. 所有 baseline 均 collapse）。

## 研究问题与动机

1. **两种互补信号的结构性冲突**：RLVR 对整条 rollout 给出单一二值 reward，所有 token 共享同一 sequence-level advantage；teacher distillation 提供逐 token 的密集指导，但在部分位置不可靠。二者以简单 scalar mixing 联合训练时，梯度在 token 粒度可能方向相反，导致训练不稳定甚至 catastrophic collapse。
2. **缺乏 token 粒度的诊断工具**：已有工作（GRPO、Hybrid OPSD、GradNorm、RLSD、SDPO）只在 sequence 或 batch 层面混合两种信号，无法识别哪些 token 位置上两种信号真正冲突，因此无法针对性地协调。
3. **长时程训练普遍崩塌**：在 500 步 GSM8K 训练上，GRPO 第 412 步崩塌至 0.075，Hybrid OPSD 第 221 步崩塌，GradNorm 第 358 步崩塌，RLSD 第 362 步崩塌，SDPO 第 50 步即崩塌至 0.061——所有 uniform / adaptive baseline 最终均 collapse，暴露了 scalar mixing 范式的根本缺陷。
4. **量级不对称缺乏理论刻画**：reward 梯度范数 ‖g_R‖ 可超过 distillation 梯度 ‖g_D‖ 数个数量级（κ = ‖g_R‖/‖g_D‖ 跨任务 1.4×10³ ~ 1.3×10⁴），即使 cos φ 略小于 0，reward 更新引起的 distillation loss 增量也可超过其自身下降量，使"显式包含 distillation loss"的目标函数反而上升。

## 核心贡献（创新点）

1. **引入 cross-signal NTK $K_{DR}(n)$ 作为 token 粒度诊断量**：将同一位置 $n$ 处 teacher 残差 $\delta_D^n$ 与 reward 残差 $\delta_R^n$ 经共享 Jacobian $\mathbf{J}^n$ 映射到参数空间后取内积，度量两种信号在 token 粒度的局部对齐程度；实测冲突率 $C_{\mathrm{NTK}}$ 稳定在 0.37–0.46。
   - 与已有工作的本质区别：先前方法仅在 sequence / batch 层面分析 reward 与 distillation 的关系，本文首次将 NTK 分析下沉到 token 粒度，揭示冲突是**局部化**的（每条 rollout 内 compatible 与 conflicting positions 交织）。

2. **识别两种失败模式并给出经验阈值 $\kappa^*\approx5{,}000$**：(a) Magnitude drowning——κ 超过阈值时弱负对齐即可使 distillation loss 上升；(b) Localized directional conflict——$K_{DR}(n)<0$ 位置约 40%，GRPO advantage 广播的更新与 teacher 分布产生相反梯度，反复削弱 rollout 多样性 → 组内 reward 方差趋零 → GRPO advantage 归零 → 持续 collapse。
   - 与已有工作的本质区别：先前 collapse 现象仅被经验观察，本文给出第一性分解（$-A(\sigma_n+\eta_n)$）与不对称伤害比 $[(1-\alpha)/\alpha]^2\kappa^2$（$\alpha=1/2, \kappa=3{,}400$ 时 ≈ 1.16×10⁷），将 collapse 机制从黑箱变为可预测、可干预。

3. **提出 M3 家族（M3-Select / M3-Soft / M3-Norm），核心为残差归一化 + NTK-guided token-level gating**：先在残差层面做量级归一化 $\hat\delta_q^n = \delta_q^n/(\|\delta_q^n\|+\varepsilon)$ 解耦 scale 与 direction，再用 $K_{DR}(n)$ 分配 per-token teacher 权重 $\alpha_n$，使冲突 token 上 teacher 信号被自动压制。
   - 与已有工作的本质区别：GradNorm 在 batch 层面做梯度范数平衡，RLSD/SDPO 做 sequence-level 门控；M3 将协调粒度推进到 **token level** 且基于 NTK 兼容性分数，而非固定比例或启发式阈值。

4. **建立实践者决策树（Remark 4）**：$\bar\kappa > 5{,}000$（灾难区）→ M3-Select 硬门控；$1{,}000 < \bar\kappa \le 5{,}000$（稳定区）→ M3-Soft，$\beta\approx1$；$C_{\mathrm{NTK}}$ 随准确率 $p$ 递增，admitted mass fraction 自动递减（Cor 4）。
   - 与已有工作的本质区别：先前方法需用户手动调 α 且缺乏失败预警；本文给出 κ̄ 与 $C_{\mathrm{NTK}}$ 的定量判据，将方法选择从 trial-and-error 转为可计算诊断。

5. **收敛性与集中性理论**：Unified NTK Learning Efficiency（Thm 3）$\eta^{\mathrm{eff}}=(1-\gamma)[1-\alpha+\alpha\Phi_{DR}]$；$C_{\mathrm{NTK}}$ 集中性（Prop 22）$\mathrm{Var}(C_{\mathrm{NTK}})\le D_\rho/(4N)$；累积冲突预算（AF）精确 sign masking 使预算累积速度比 naive mixing 慢约 44 倍。
   - 与已有工作的本质区别：先前多信号训练理论仅分析单信号收敛；本文将 cross-signal 交互项（$\Phi_{DR}$、$\gamma$ folding）纳入学习效率与方差界，并给出 collapse 时间尺度的预算预测。

## 方法详解

### 1. 信号形式化
- **Reward 信号（RLVR / GRPO）**：对 group 内 $G$ 条 rollout 计算 $\bar r, \sigma_r^2$，advantage $A^{(i)}=(r^{(i)}-\bar r)/\sigma_r^2$，所有 token 共享同一 $A$，梯度 $g_R$ 为 sequence-level。
- **Distillation 信号（OPSD）**：teacher-student 对称散度 $D_\lambda(p\|q)=\lambda\mathrm{KL}(p\|m)+(1-\lambda)\mathrm{KL}(q\|m)$，$\lambda=1/2$；截断 token 梯度为零，未截断 token 局部梯度 $\nabla_{z^n}D_\lambda=(\lambda(1-\lambda))(p_S^n-p_T^n)+O(\|p_S-p_T\|^2)$。

### 2. Cross-signal NTK（Definition 1）
- 同一位置 $n$ 的 teacher 残差 $\delta_D^n$ 与 reward 残差 $\delta_R^n$ 经共享 Jacobian $\mathbf{J}^n$ 映射到参数空间，$K_{DR}(n)=\langle\mathbf{J}^n\delta_D^n,\;\mathbf{J}^n\delta_R^n\rangle$。
- 实测：$K_{DR}(n)<0$ 的 token 占比 $C_{\mathrm{NTK}}\approx0.40$（跨模型 0.37–0.46）；正确 rollout 冲突率 44.3%，错误 rollout 54.9%。

### 3. 残差归一化（M3 核心）
- $\hat\delta_q^n = \delta_q^n/(\|\delta_q^n\|+\varepsilon)$，将 scale 控制与方向协调解耦，消除 magnitude drowning 的一阶效应。

### 4. M3 三个变体
- **M3-Select（硬门控）**：$\alpha_n^* = \alpha_{\max}\cdot\mathbf{1}[K_{DR}(n)\ge 0]$，仅保留 compatible token 上的 teacher 信号。
- **M3-Soft（软门控）**：$\alpha_n^* = \alpha_{\max}\cdot\sigma(\beta\cdot c_n)$，$c_n$ 为归一化 NTK 分数；$\beta$ 控制 gate 锐度。实验发现柔和 gate（$\beta\in\{0.5,1\}$）在 12 个 model×dataset 组合中 11/12 为最佳。
- **M3-Norm（范数平衡）**：投影比 $\Theta(\kappa)$ 于 GradNorm，即 M3-Norm 投影 $=1-\alpha+\alpha\Phi_{DR}$，GradNorm 投影 $=(1+\Phi_{DR})/(1+\kappa)$，M3 在 κ 大时保持远优于 GradNorm 的有效学习率。

### 5. 训练 collapse 机制链
冲突更新 → 削弱 rollout 多样性 → 组内 reward 方差 $\sigma_r^2\to 0$ → GRPO advantage 全部归零 → reward 梯度消失 → 仅 teacher 项驱动 → 持续 collapse。

### 6. 一阶符号条件
$\Delta\mathcal{L}_D > 0 \iff \cos\varphi < -\alpha/((1-\alpha)\kappa)$；不对称伤害比 $H_{R\to D}/H_{D\to R}=[(1-\alpha)/\alpha]^2\kappa^2$。

### 7. 收敛性
- 充分步数：$T\ge 4\Delta_R/(\eta c_j\epsilon)$；各优化项在公共尺度与步长下差异与 $1+\kappa$ 成正比。
- 蒸馏作为隐式正则化（Prop 10）：混合流退化比 $\delta_H/\delta_R\le(1-\alpha)/(1+\alpha\rho_{\text{reg}})$，$\rho_{\text{reg}}=\eta f_D T/2$。

## 实验与结果

### 实验设置
- **模型**：Qwen3-1.7B、Llama-3.2-1B、Qwen2.5-1.5B、InternLM2.5-1.8B（均 LoRA 微调，r=64 为最佳）
- **数据集**：MATH、GSM8K、SVAMP、ARC（均为公开基准）
- **基线**：Pure GRPO、Hybrid OPSD (α=0.5)、OPSD+GradNorm、RLSD (Yang et al., 2026)、SDPO (Hübotter et al., 2026)
- **评估**：last-50 mean / 分阶段（100/200/300/400/500 步）

### 主要结果

| 方法 | GSM8K 500-step Full mean | 崩塌步 | MATH 500-step | SVAMP 500-step |
|---|---|---|---|---|
| GRPO | 0.665 | 412 | ↓0.018 (崩塌) | — |
| Hybrid OPSD | 0.348 | 221 | — | ↓0.170 (崩塌) |
| OPSD+GradNorm | 0.606 | 358 | ↓0.015 (崩塌) | — |
| RLSD | 0.573 | 362 | — | — |
| SDPO | 0.061 | 50 | — | — |
| **M3-Select** | **0.835** | **无崩塌** | 0.367 | 0.943 |
| **M3-Soft** | — | — | **0.523** | 0.950 |

- **最强结果**：M3-Select 在 GSM8K 500 步全阶段均 ≥ 0.81，Full mean 0.835，为唯一无崩塌方法；M3-Soft 在 MATH 上达 0.523（列最高）。
- **提升幅度**：M3-Select GSM8K 较 GRPO (0.665) 提升 **+0.170**；较 SDPO (0.061) 提升 **+0.774**。
- **ARC 弱点**：M3-Select ARC 仅 0.282（M3-Soft 0.667），说明硬门控在需要多样性的任务上偏保守。
- **LoRA rank 不敏感性**：r∈{8,16,32,64,128}，mean reward 0.824–0.844（16× rank 变化仅 0.020 spread），最佳 r=64。
- **Gate 锐度**：$\beta=0.5$ 最软 gate last-20 reward 0.881（Qwen3-GSM8K），优于 $\beta=1$ (0.856)、GRPO (0.850)、hard M3-Select (0.844)。
- **Qwen2.5-SVAMP 极软配方** (β=0.1, α_max=0.001)：三 seed 0.855/0.892/0.905，mean 0.884±0.026，超 RLSD 0.860 约 **2.4 pp**（seed-robust）。

### 机制验证
- On-policy OPSD：75% trajectories 标注语义冲突，但 true opposition（梯度方向相反）仅 25/157 (16%)，median κ=388；off-policy true opposition 90/157 (57%)，median κ=68。
- 各 setting mean magnitude ratio 维持 3,400–4,000；parameter-level cosine 均值 −0.009。

## 相关工作脉络

1. **GRPO（Group Relative Policy Optimization）**：本文 RLVR 信号来源，sequence-level advantage 广播是冲突的结构性根源；M3 将协调粒度从 sequence 降至 token。
2. **OPSD / On-Policy Sequence Distillation**：密集 token-level 蒸馏信号来源；Hybrid OPSD (α=0.5) 在 500 步 GSM8K 第 221 步崩塌，本文 M3 系列替代其 scalar mixing 为 NTK-guided gating。
3. **RLSD（Yang et al., 2026）**：adaptive reward-distillation 混合，第 362 步崩塌，Full 0.573；本文 M3-Select 0.835 稳定超越。
4. **SDPO（Hübotter et al., 2026）**：第 50 步即崩塌至 0.061，为所有基线中最脆弱；凸显 uniform mixing 在 κ 大时的不可行性。
5. **GradNorm / OPSD+GradNorm**：batch 级梯度范数平衡，第 358 步崩塌；本文 M3-Norm 投影比 $\Theta(\kappa)$ 于 GradNorm，κ 大时优势显著。
6. **NTK 学习理论**：本文将 NTK 从单信号分析工具扩展为 cross-signal 诊断量（$K_{DR}$），并给出集中性（Prop 22）与学习效率（Thm 3）的 unified 框架。

## 局限性与未来方向

1. **κ\*≈5,000 非普适阈值**：依赖 compatible-token fraction、conflict strength、模型与数据集，文中明确指出"non-universal"，缺乏跨更多任务的系统性标定。
2. **ARC 任务 M3-Select 偏弱**（0.282 vs. M3-Soft 0.667）：硬门控在需要探索多样性的任务上过于保守，soft gate 的 β 选择缺乏自动适配机制。
3. **LoRA rank 消融仅记录 reward**：κ 与 token-level conflict rate 未对每个 rank 单独记录，仅支持 reward robustness 而非 diagnostics 的 rank invariance。
4. **InternLM-SVAMP 为 best-observed 而非 mean separation**：三 seed 0.710/0.777/0.722（mean 0.736 ≈ RLSD 0.737），增益不具 seed-robustness。
5. **理论假设较强**：$\mathbf{K}(n,n)=\lambda_n\mathbf{I}$（各向同性）、二值模型、fixed-cohort 等假设在真实 LLM 训练中的偏离程度未充分量化。
6. **累积冲突预算为描述性指标**：AF 节明确标注实验观察（非理论预测），纯 GRPO 的崩塌由"冲突预算以外"的动力学驱动，机制不完全闭合。

## 研究启发与可借鉴点

1. **NTK 作为多信号冲突诊断的通用范式**：cross-signal NTK $K_{DR}(n)$ 可迁移到任何"两种梯度信号混合训练"场景（如 RL+KL、多教师蒸馏、reward+preference），只需定义各信号的 residual 与共享 Jacobian。
2. **残差归一化解耦 scale 与 direction**：$\hat\delta = \delta/\|\delta\|+\varepsilon$ 的技巧可推广到任何量级不对称的多目标优化（如 PPO 中 clip 与 entropy 的联合调节），避免 magnitude drowning。
3. **Token-level gating 的决策树设计**：基于 κ̄ 与 $C_{\mathrm{NTK}}$ 的定量判据（灾难区→硬门控、稳定区→软门控 β≈1）为超参选择提供了可计算、可预诊断的流程，可借鉴到任何需要"何时用哪种 mixing 策略"的场景。
4. **累积冲突预算作为 collapse 预警**：$E(t)=\sum\kappa_s q_s$ 的线性累积模型可用于在线监控训练是否接近崩塌阈值 $T_\Gamma\approx\Gamma/\bar d$，对长时程 RL 训练的 early-stopping / 干预策略有直接应用价值。
5. **柔和 gate（β=0.5）优于硬 gate 的 11/12 cell 结果**：提示在 NTK-guided gating 中，sigmoid 的锐度是关键超参，过硬的 0/1 门控在多数场景下次优；此发现可迁移到其他 soft-thresholding 策略设计。

## 关键术语表

- **Cross-signal NTK $K_{DR}(n)$**：同一 token 位置 $n$ 处 teacher 残差与 reward 残差经共享 Jacobian 映射到参数空间后的内积，度量两种信号在该位置的局部对齐程度。
- **Magnitude drowning（量级淹没）**：reward 梯度范数远超 distillation 梯度（κ 可达 10³–10⁴），即使弱负对齐也导致 distillation loss 上升的失败模式。
- **$C_{\mathrm{NTK}}$（NTK 冲突率）**：$K_{DR}(n)<0$ 的 token 占比，实测稳定在 0.37–0.46，表明冲突是系统性而非孤立现象。
- **M3-Select / M3-Soft / M3-Norm**：本文提出的三种 NTK-guided token-level gating 变体，分别对应硬门控、软门控（sigmoid）与范数平衡投影。
- **κ ratio（‖g_R‖/‖g_D‖）**：reward 与 distillation 梯度范数之比，跨任务 1.4×10³ ~ 1.3×10⁴，决定 scalar mixing 是否可行。
- **GRPO（Group Relative Policy Optimization）**：对 group 内 rollout 计算 relative advantage 的 RLVR 方法，所有 token 共享同一 sequence-level advantage。
- **Accumulated Conflict Budget $E(t)$**：按 $\sum\kappa_s q_s$ 累积的冲突"预算"，naive mixing 线性增长，精确 sign masking 下累积速度慢约 44 倍，可预测 collapse 时间。
- **Cosine Inversion（Prop 13）**：on-policy OPSD 下错误轨迹上 reward–teacher alignment 与正确轨迹方向相反（mean cosine 错误 +0.14 vs. 正确 −0.11），揭示 distillation 在错误轨迹上的反向作用。

## 可复现要素

- **数据集**：MATH、GSM8K、SVAMP、ARC 均为公开基准（论文未提及是否使用全部 split 或子集）。
- **模型**：Qwen3-1.7B、Llama-
