# 六轴 IMU 手写动作生成：Subject–Character 组合泛化方案

> **文档状态：研究者已审核；数据准备已完成；联合 VAE + Flow LoRA 训练代码已提交，尚待 AutoDL 运行验证。**
>
> 本文定义生成任务、数据协议、变长序列处理、联合 LoRA 微调、条件设计和评价边界。代码已实现不等于模型已训练或实验已验证。
>
> **更新时间：** 2026-12-02  
> **项目：** IMU-Handwriting-Biometrics  
> **代码目录：** generation/  
> **相关上游说明：** 本目录 README.md

---

## 1. 研究目标

### 1.1 核心任务

当前生成任务不是增加受试者数量，也不是为同一个汉字生成大量重复轨迹。目标是：

**利用已经观察到的书写者运动特征和汉字运动特征，生成该书写者尚未采集过的其他汉字的六轴 IMU 动作。**

例如，训练数据中已经有书写者 A 写「一、人、入、口、山」的记录，也有其他书写者写「明」的记录，但没有 A 写「明」的记录。模型需要利用 A 在其他汉字上的动作，以及其他书写者写「明」的动作，生成 A 写「明」的六轴序列。

这属于 **Subject–Character Compositional Generation / Missing-Pair Completion（书写者—汉字组合生成 / 缺失组合补全）**。

### 1.2 形式化定义

一条真实样本表示为：

\[
X_{s,c}\in\mathbb{R}^{6\times L_{s,c}},
\]

其中：

- \(s\)：书写者 ID；
- \(c\)：汉字类别 ID；
- \(L_{s,c}\)：该条记录的有效时间点数；
- 六个通道依次为三轴加速度和三轴角速度。

观测组合集合为：

\[
\Omega_{\mathrm{obs}}\subseteq\mathcal S\times\mathcal C.
\]

训练时将观测组合划分为：

\[
\Omega_{\mathrm{obs}}
=
\Omega_{\mathrm{train}}
\sqcup
\Omega_{\mathrm{dev}}
\sqcup
\Omega_{\mathrm{test}}.
\]

对任意验证或测试目标组合 \((s^\star,c^\star)\)，必须满足：

\[
(s^\star,c^\star)\notin\Omega_{\mathrm{train}},
\]

同时：

\[
s^\star\in\mathcal S_{\mathrm{train}},
\qquad
c^\star\in\mathcal C_{\mathrm{train}}.
\]

也就是说，目标书写者在训练集中写过其他汉字，目标汉字也在训练集中被其他书写者写过；只有这个具体组合没有在训练中出现。

模型目标可以表示为：

\[
\widehat X_{s,c}
=
G_\theta(z_s,z_c,\epsilon),
\]

其中：

- \(z_s\)：由可学习 Subject Embedding 表示的书写者条件；
- \(z_c\)：由可学习 Character Embedding 表示的汉字条件；
- \(\epsilon\)：Flow Matching 采样所需的随机初始状态；
- \(\widehat X_{s,c}\)：生成的六轴 IMU 序列。

有效点数由独立的长度统计与估计流程处理，具体规则见第 5 节。当前不把秒数或采样率作为模型条件。

### 1.3 本阶段不研究的任务

以下任务不属于当前第一阶段：

1. 生成训练集中从未出现过的新书写者；
2. 生成训练集中从未出现过的新汉字类别；
3. 以同一个「书写者 × 汉字」组合的多次真实采集为基础，学习该组合内部的重复测量分布；
4. 通过增加合成受试者来扩展人群多样性；
5. 将生成质量直接等同于未知用户身份验证性能提升。

本阶段所说的「轨迹多样性」，主要指**同一个书写者能够覆盖更多不同汉字的运动轨迹**，而不是同一个汉字产生多条随机变体。

---

## 2. 当前数据基础

根据现有项目交接记录：

- 当前有效受试者：9 人；
- 当前字符类别：50 个汉字；
- 当前记录总数：450 条；
- 每个已观测的「受试者 × 汉字」组合通常只有一条真实记录；
- 原始数据保存在 AutoDL，不随 GitHub 仓库提交。

当前有效受试者 ID：

\[
\{A,F,lrx,sg,yl,ypb,zjl,zjq,zpc\}.
\]

每条数据使用六轴 IMU：

\[
[a_x,a_y,a_z,\omega_x,\omega_y,\omega_z].
\]

生成数据适配层需要读取原始 Excel，并保留每条记录的真实有效行数。不得将每条序列预先重采样成相同动作长度，也不得把原始记录切成互相独立的窗口后再随机分配到不同集合。

数据文件格式、轴顺序、单位、坐标系以及重力补偿流程必须通过实际数据和当前代码核对。特别是现有项目的重力处理属于近似方案，不能在生成数据适配中隐式重复执行重力补偿。

---

## 3. 组合级数据划分

### 3.1 为什么不能沿用原来的字符级划分

原有识别实验中的 35/5/10 是字符类别级划分。若直接沿用，验证集或测试集中的某些汉字可能完全没有在训练集中出现。

这不符合当前生成任务：我们要测试的是**已经见过的汉字与已经见过的书写者，能否组合成训练中未见过的动作记录**。

因此，生成模型必须建立独立的组合级划分文件，不直接复用原来的字符级 split 作为生成协议。

### 3.2 划分约束

划分单位是完整的 \((subject\_id, character\_id)\) 组合。

必须满足：

1. Train、Dev、Test 之间不存在重复组合；
2. 每个参与实验的书写者都必须在 Train 中出现；
3. 每个参与实验的汉字类别都必须在 Train 中出现；
4. Dev/Test 中的每个组合，其书写者和汉字都必须分别在 Train 中出现；
5. 每个书写者和每个汉字在 Train 中应有足够的不同组合，避免仅凭一个样本估计条件；
6. Train/Dev/Test 的组合清单、随机种子和划分结果必须保存，模型间使用相同协议。

这本质上是一个二部图上的边划分问题：书写者和汉字是两类节点，每条观测记录是一条边；Dev/Test 留出边，但不能删除任一节点在 Train 中的全部连接。

### 3.3 初始数量候选

450 条记录下，可以先把以下方案作为候选：

| 集合 | 记录数 | 比例 |
|---|---:|---:|
| Train | 315 | 70% |
| Dev | 45 | 10% |
| Test | 90 | 20% |
| Total | 450 | 100% |

注意：315/45/90 对应的是 **70/10/20**，不是 70/15/15。若后续决定采用严格的 70/15/15，则数量应调整为约 315/67/68。

最终比例必须以组合级约束能否满足为准，不能为了达到预设数量而破坏书写者或汉字在 Train 中的覆盖。

### 3.4 防止数据泄漏

- 留出的完整组合不得参与生成模型梯度训练；
- 归一化参数只从 Train 的有效数据点拟合；
- Subject/Character Embedding 只能通过 Train 中的组合学习；
- 长度估计模型只能使用 Train 的长度记录拟合；
- Dev 用于模型选择和参数调整，Test 只用于最终报告；
- 测试组合的真实信号只用于离线评价，不能参与原型、条件向量或生成模型训练。

---

## 4. 条件生成模型设计

### 4.1 条件定义

第一版采用两个离散条件：

**Subject Embedding**

- 每个已知书写者对应一个可学习向量；
- 同一个书写者在不同汉字上的记录共享该条件；
- 对测试组合，使用该书写者在其他 Train 汉字上的学习结果。

**Character Embedding**

- 每个汉字类别对应一个可学习向量；
- 同一个汉字在不同书写者上的记录共享该条件；
- 对测试组合，使用其他 Train 书写者写该汉字时学习到的结果。

两个 Embedding 融合后，作为条件输入 Flow 网络。

### 4.2 不采用的条件

当前不将以下信息作为模型条件：

- 采样率（50 Hz 或 100 Hz）；
- 以秒为单位的真实持续时间；
- 未知用户的 Few-shot Style Encoder；
- 原始 LRF-IMU 的四分类 Activity ID；
- 测试组合专属的可学习 Embedding。

原始四分类 Activity Label 不是汉字标签，不能直接映射成 Character ID。

### 4.3 VAE 与 Flow Matching 的联合 LoRA 微调

本项目采用**联合微调**，不设置独立的 VAE 微调阶段：

1. 从同一 fold 的匹配六通道 checkpoint 加载预训练 VAE 和 Flow U-Net；
2. 冻结两者全部原始参数，在 VAE Encoder/Decoder 与 Flow U-Net 的适当 Linear、Conv1d、ConvTranspose1d 层插入 LoRA；
3. 新建 Subject Embedding 与 Character Embedding，替代上游四分类 Activity Conditioning；原 Activity Embedding 不参与手写任务；
4. 每个 batch 同时计算 masked VAE reconstruction + KL loss 和 masked latent Flow Matching loss；
5. 两项损失在同一次 backward/optimizer step 中联合更新 VAE LoRA、Flow LoRA 及两个条件 Embedding；
6. Flow Matching 使用 VAE posterior mean 作为数据 latent，不得 detach 或置于 no_grad 环境，确保 Flow loss 能更新 VAE Encoder LoRA；
7. VAE reconstruction loss 更新 Encoder 与 Decoder LoRA；Flow loss 更新 Flow LoRA，并通过 latent 路径更新 Encoder LoRA；
8. Dev 组合用于联合目标的模型选择和 early stopping，Test 不参与训练或选模。

联合目标为：

\[
\mathcal L_{joint}
=
\lambda_{rec}\mathcal L_{VAE}
+
\lambda_{FM}\mathcal L_{Flow},
\]

其中 VAE loss 由有效点区域的重构项与 latent 有效区域的 KL 项组成；Flow loss 只在有效 latent 时间位置计算。两个 loss 权重、LoRA rank、各参数组学习率必须写入配置和日志。

上游 Flow 训练器显式冻结 VAE 并在 encode 路径使用 no-grad，因此不能直接复用其原始训练循环。本项目通过独立联合训练器复用上游模型结构和 checkpoint loader，同时保留上游 submodule 不变。

### 4.4 预训练模型迁移注意事项

本目录现有 README 已记录上游六通道 LRF-IMU 模型的来源和配置。上游公开模型使用 REALDISP 数据，其六通道配置包含 160 个输入点、48×40 的 latent 表示和四个 Activity 类别。

因此：

- 不得将 160 个输入点误认为 160 秒；
- 不得假定上游模型的输入长度可直接适配当前数据的最大点数；
- 不得未经验证就将当前数据固定为 256 点；
- 必须检查 VAE Encoder/Decoder、latent 长度和 Flow U-Net 的实际输入输出几何；
- 已核对当前 pinned upstream 实现：VAE 输入长度需为4的倍数；Flow U-Net 在 latent 时间轴上有两级 factor-2 下采样，因此 latent 长度需为4的倍数；组合后统一输入长度需为16的倍数；
- 这只代表卷积结构的张量形状兼容，不代表在更长手写序列上的预训练分布迁移已经成功；应在联合微调的 Dev 指标和重构分量中检查迁移效果；
- 若当前统一长度与预训练模型不兼容，需要设计明确的结构适配或其他迁移方案；
- checkpoint manifest 记录的上游代码 commit（`de48a2e4dc5d1de16b2adc77ff75eec65ba5b21a`）与仓库 submodule 固定 commit（`ba333680db97a7bfeaf3e3540274b53dfb9d99c7`）中的 `models/vae.py` 和 `models/flow.py` 文件内容 SHA-256 对应的 Git blob SHA 相同，当前 VAE/Flow 主干定义一致；
- 保留上游 submodule、checkpoint 和原始配置，不直接修改上游代码来掩盖适配问题；
- 上游四分类条件模块需要替换或扩展为 Subject + Character 条件。

预训练权重必须来自同一 fold 的匹配 VAE/Flow pair。当前实现冻结原始主干参数并联合训练两部分 LoRA；LoRA rank、目标层、参数组学习率和联合损失权重仍需通过 Dev 结果选择。

---

## 5. 变长序列与有效点数处理

### 5.1 核心约定

不同汉字的书写动作可能具有不同的有效点数。例如：

- 一条动作有 200 个有效点；
- 另一条动作有 800 个有效点。

统一输入长度由数据集中的最大有效点数决定。短序列不进行时间拉伸或插值，而是在末尾补零：

\[
X\in\mathbb R^{6\times T_{\max}}.
\]

例如，统一长度为 1000 点时，200 点的记录在 200 点之后补 800 行六轴零值。

所有六个通道必须使用相同的有效长度边界。

### 5.2 不使用秒数和采样率

模型只把序列视为按顺序排列的时间点，不使用物理秒数作为条件。

因此：

- 保留原始有效点数；
- 不为了统一采样率而重采样；
- 不把 50 Hz 和 100 Hz 转换成额外的模型条件；
- 不使用秒数训练 Duration Network；
- 不进行随机时间拉伸或压缩。

采样率如需保留，只作为数据来源的元信息，不参与模型条件计算。

### 5.3 Padding Mask

除补零后的张量外，每条样本还要保存有效位置掩码：

\[
M_{t}=
\begin{cases}
1,&t<L,\\
0,&t\geq L.
\end{cases}
\]

其中 \(L\) 为该条记录的有效点数。

Mask 用于：

1. 区分真实有效数据和补零区域；
2. 计算 VAE 重构损失时排除 padding 区域；
3. 计算 Flow Matching Loss 时排除 padding 区域；
4. 将有效区域映射到 latent 时间轴时，正确处理下采样后的掩码；
5. 生成后确定有效动作边界。

不能让大量补零区域主导训练损失，否则模型可能通过输出大量零值获得较低的平均损失，却没有学到有效动作。

此外，上游 Flow U-Net 使用沿时间维计算的 GroupNorm。仅在损失中 mask padding 并不能阻止 padding 位置影响 GroupNorm 统计量。联合训练器因此采用长度分桶（Length Bucketing），将有效长度相近的记录放入同一 batch，并将每个 batch 动态裁剪/补齐到该 batch 最大有效长度向上取整至16的倍数。这样可减少 padding 对归一化统计的影响，但不能保证完全消除；后续若发现长短序列差异仍显著，应评估 masked normalization 或更严格的长度分桶。

### 5.4 归一化与补零顺序

建议采用以下处理顺序：

1. 读取原始有效六轴序列；
2. 仅使用 Train 的有效数据点拟合每个通道的归一化统计量；
3. 对有效数据点执行归一化；
4. 将归一化后的序列补齐到统一长度，并建立 Padding Mask；
5. 训练损失只在有效位置计算；
6. 生成结果反归一化后，依据预测有效点数，将尾部六轴数据强制设为原始数值空间的零。

最后一步很重要：如果在标准化空间中直接把尾部设为零，反归一化后不一定对应原始六轴数据的零值。

### 5.5 统一最大长度

统一长度 \(T_{\max}\) 需要在数据质量检查后确定：

- 先统计所有记录的原始有效点数；
- 检查异常长记录和读取错误；
- 不得静默截断真实动作；
- 若 VAE/U-Net 的下采样结构要求长度满足特定倍数，则向上补齐到兼容长度；
- 将最终 \(T_{\max}\) 写入数据配置和训练配置。

最大点数和模型结构兼容性尚待实际数据检查，不在本阶段提前假设具体数值。

---

## 6. 长度统计与缺失组合长度估计

### 6.1 一次性统计

有效点数统计由独立的数据准备脚本提取，保存到 generation/data 中。训练、验证和采样阶段直接读取统计文件，不应每次启动模型时重新扫描 Excel 并计算长度分布。

建议生成：

**sequence_lengths.csv**

| 字段 | 含义 |
|---|---|
| sample_id | 稳定样本 ID |
| subject_id | 书写者 ID |
| character_id | 汉字 ID |
| file_path | 原始记录路径 |
| valid_length | 原始有效点数 |

**sequence_length_summary.csv**

保存整体、按书写者和按汉字汇总的点数统计，例如均值、中位数、标准差、最小值、最大值和分位数。

如果原始文件有时间戳，可以额外保留原始时间信息用于数据审计，但不将秒数作为当前生成模型的输入条件。

数据发生变化时，应重新运行数据准备流程并更新统计文件；正常训练不重复提取。

### 6.2 未观测组合的有效点数

对于缺失组合 \((s,c)\)，没有真实的 \(L_{s,c}\) 可直接读取。因此，完整生成任务还需要估计目标有效点数。

第一版不引入复杂的 Duration Network，建议先使用基于 Subject 和 Character 两个因素的简单统计基线。例如：

\[
\log(1+\widehat L_{s,c})
=
\mu+\alpha_s+\beta_c,
\]

其中：

- \(\mu\)：Train 的总体长度基线；
- \(\alpha_s\)：书写者的长度偏移；
- \(\beta_c\)：汉字的长度偏移。

所有参数仅由 Train 的组合长度估计。模型形式、正则化和边界约束在实现时确定。

这里估计的是**有效时间点数**，不是秒数。

### 6.3 长度评价应与信号生成评价分开

建议分别报告两种实验：

- **Oracle-length 评价：** 使用测试真实组合的有效点数，只用于隔离分析信号生成质量；这不是完整部署场景。
- **Predicted-length 评价：** 使用仅由 Train 估计的有效点数，生成后按预测边界截断并补零。这才是完整组合生成流程。

长度估计单独报告点数 MAE、RMSE 和相对误差。不能用测试组合的真实长度拟合长度模型或调整预测规则。

---

## 7. 生成质量评价

评价重点是模型是否学会了跨书写者、跨汉字的组合规律，而不是单纯观察生成曲线是否平滑。

### 7.1 组合泛化

对 Dev/Test 中留出的组合生成六轴序列，检查：

- 目标书写者特征是否保留；
- 目标汉字特征是否保留；
- 生成信号是否同时体现两个条件；
- 是否出现只模仿 Subject 或只模仿 Character 的捷径；
- 生成结果是否只是复制某一条 Train 记录。

### 7.2 独立因素识别

可以训练两个独立评价器，训练数据只使用真实 Train 组合：

1. Subject Probe：判断生成信号是否保留目标书写者特征；
2. Character Probe：判断生成信号是否体现目标汉字特征。

评价器必须独立于生成器训练，且不能使用 Dev/Test 真实信号训练。

### 7.3 信号统计与动力学

建议比较真实 Train、真实留出样本和生成样本的：

- 六轴均值、标准差和幅值分布；
- 加速度与角速度 RMS；
- 频谱和自相关；
- 时间变化趋势；
- 有效点数及尾部补零情况；
- 生成样本与训练样本之间的最近邻距离。

如果使用 DTW 或嵌入距离等指标，应说明它们对时间对齐和评价器的依赖，不应把单一距离指标视为生成质量的充分证据。

### 7.4 多样性的解释

本阶段的主要多样性指标是**一个书写者能够生成多少种不同汉字的合理动作，以及不同汉字生成结果是否具有可区分的内容特征**。

可以为同一个目标组合使用不同随机种子检查采样稳定性，但不把「同一个汉字生成很多随机轨迹」作为主要研究目标，也不能据此声称学到了该组合的真实重复测量分布。

### 7.5 下游验证是独立阶段

生成质量通过基本检查后，再研究合成样本能否作为训练增强数据，改善下游跨字符身份验证。

该实验必须比较：

- 仅真实训练数据；
- 真实数据 + 生成数据；
- 不同生成数据数量和组合覆盖范围。

下游实验使用固定验证协议、Dev 阈值和未参与生成训练的评价数据。生成质量好不等于未知用户身份验证一定改善，最终结论必须由下游实验决定。

当前已有的 zjq/zpc 测试结果曾用于探索性分析；若继续据此调参，应明确标注为探索性结果，不能再称为独立盲测。

---

## 8. 工程边界与建议目录

生成代码独立放在 generation/ 下，不覆盖原有识别和验证实现。

建议后续逐步形成以下结构：

~~~text
generation/
├── README.md
├── HANDWRITING_GENERATION_PLAN.md
├── lrf_imu/                     # 上游 LRF-IMU submodule，保持独立
├── configs/
│   ├── data_config.json
│   ├── split_config.json
│   └── train_config.yaml
├── data/
│   ├── sequence_lengths.csv
│   ├── sequence_length_summary.csv
│   ├── generation_split.json
│   ├── length_model_train.json
│   └── normalization.json
├── prepare_data.py
├── data.py
├── dataset.py
├── batching.py                     # 长度分桶与 batch 动态 padding
├── validate_vae.py                 # 可选的预训练重构诊断
├── lora.py
├── joint_model.py
├── train_joint.py
├── sample.py
├── evaluate.py
└── tests/
~~~

以上是当前与后续目标结构示意。数据准备、Dataset、LoRA、联合模型和联合训练入口已实现；sample.py、evaluate.py 仍是后续开发项。原始 Excel、下载的 checkpoint、训练产物和生成样本不应提交到 GitHub；应保存在 AutoDL 的实验目录中，并按项目约定忽略大文件。

---

## 9. 后续实现顺序

数据准备和变长 Dataset 已完成，联合 LoRA 训练代码已提交。后续按以下顺序推进：

1. **数据准备：** 已完成，AutoDL 的 generation/data/ 已由研究者准备；训练脚本直接读取现有元数据，不重复扫描 Excel。
2. **联合 LoRA 训练：** 已实现 VAE + Flow 同步优化、Subject/Character Embedding、有效点/latent mask、长度分桶动态 padding、Dev early stopping 和 adapter-only checkpoint 保存；尚待 AutoDL 单 batch 与完整训练验证。
3. **训练稳定性检查：** 检查 VAE reconstruction、KL、Flow Matching 各损失分量，以及 Flow loss 到 VAE Encoder LoRA 的梯度是否非零。
4. **LoRA 选型：** 在固定 split 上比较 rank、学习率和 loss 权重；只用 Dev 选型，不用 Test 调参。
5. **采样实现：** 从联合 LoRA checkpoint 恢复两个模型的 adapter，完成 Subject–Character 条件采样、反归一化和长度处理。
6. **完整评价：** 生成 Dev/Test 缺失组合，报告信号质量、因素一致性、长度误差和记忆化检查。
7. **下游实验：** 在生成质量可接受后，再测试生成数据是否改善身份验证。

每一步都需要保存配置、随机种子、split 文件、checkpoint 标识和日志。不得在没有真实 AutoDL 运行结果的情况下宣称实验通过。

---

## 10. 审核时需要最终确认的事项

以下项目目前保留为待确认项，后续实现前应根据真实数据或小实验确定：

1. 数据清洗后实际最大有效点数，以及 VAE/U-Net 可接受的统一长度；
2. 组合级划分最终采用 315/45/90 还是其他比例；
3. 六轴原始数据是否需要统一重力处理，以及如何避免重复补偿；
4. 长度估计采用双因素加性模型还是更简单的 Subject/Character 统计基线；
5. LoRA rank、目标层集合、dropout 和 VAE/Flow/Embedding 参数组学习率；
6. VAE reconstruction 与 Flow Matching 的联合损失权重及 KL 系数；
7. 独立 Subject/Character Probe 的具体评价结构；
8. 下游身份验证实验使用何种未污染的评价协议。

**当前明确不做的事情：** 不实现未知书写者生成、不做未见汉字类别生成、不以同一汉字的多轨迹采样作为主要目标、不引入秒数或采样率条件、不修改原有 OMC/verification 代码。

---

## 11. 研究定位

本阶段的核心问题可以概括为：

> 在每个已观测的「书写者 × 汉字」组合只有一条真实六轴 IMU 记录的条件下，能否通过 Subject–Character 条件 Flow Matching，学习两个因素的可组合运动表示，并生成训练期间未直接观测到的书写者—汉字组合？

这是一个有限书写者集合、有限汉字集合上的组合泛化问题。它不等同于未知书写者泛化，也不等同于真实重复测量分布建模。

最终需要通过组合级留出实验、独立因素评价、信号统计和下游验证，分别回答：

1. 生成的动作是否合理；
2. 生成的动作是否保留目标书写者特征；
3. 生成的动作是否体现目标汉字特征；
4. 生成数据是否真正改善后续跨字符身份验证。

以上四个问题必须分别验证，不能由单一生成 Loss 或可视化结果替代。
