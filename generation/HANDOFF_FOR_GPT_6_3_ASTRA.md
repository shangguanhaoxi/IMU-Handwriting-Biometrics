# 毕设交接文档：六轴 IMU 手写动作生成与当前实验状态

> **用途：** 将当前项目状态交接给新对话中的 GPT-6.3 Astra，供后续代码开发、生成实验和研究分析使用。
>
> **更新日期：** 2026-12-30  
> **GitHub 仓库：** https://github.com/shangguanhaoxi/IMU-Handwriting-Biometrics  
> **主要分支：** main  
> **生成代码目录：** generation/  
> **最近已知 main 提交：** 91b37525e91ac8963a41108d05ee8c64a09a3163
>
> 本文件优先记录已经发生并由用户提供日志确认的事实。旧 README / 研究方案中尚未更新的状态描述，以本交接文件的“当前状态”一节为准。不要把计划中的功能写成已实现或已验证。

---

## 0. 给接手模型的工作要求

请先阅读本文件，再检查 GitHub main 分支中的实际代码和 AutoDL 本地文件。不要仅凭本文件假设文件内容、checkpoint schema 或 upstream API 一定未变化。

后续工作的优先级：

1. **先实现和验证生成采样流程**：从现有联合 LoRA checkpoint 恢复模型，给定 Subject + Character 条件生成六轴 IMU。
2. **再实现 Dev 生成质量评价**：先生成 Dev 中未见过的 Subject–Character 组合，检查真实信号与生成信号。
3. **最后进行 Test 最终评价和下游识别增强实验**：不能用 Test 反复调参。
4. 不要重新训练 VAE 或 Flow；当前已经完成一轮 100 epoch 的联合 LoRA 训练，先验证这个 checkpoint 的实际生成能力。
5. 生成代码必须留在 generation/，不要把生成逻辑混入原有识别模型，也不要擅自修改上游 LRF-IMU submodule。
6. 对模型加载、采样时间方向、latent 长度、mask、归一化和 Subject/Character ID 映射，必须通过源码检查和测试验证，不能猜 API。
7. 代码写入 GitHub 前先检查当前 main 分支；不要覆盖用户 AutoDL 上的原始 Excel、预训练权重或已完成训练结果。

## 1. 项目全貌与研究目标

本项目是基于六轴 IMU 的汉字手写生物识别研究。整体有两个相互独立的模型/工作流：

- **识别部分：** 负责利用真实手写 IMU 进行书写者身份识别/验证。现有代码主要位于仓库的 omc/ 和 verification/ 等目录。
- **生成部分：** 负责生成指定书写者书写指定汉字的六轴运动轨迹，当前独立位于 generation/。生成模型与识别模型是两个模型，不要把二者混为一个端到端模型。

生成数据的最终潜在用途是扩充识别模型可利用的书写者—汉字组合覆盖范围，后续通过下游识别实验检验是否带来收益。

### 1.1 当前生成任务的准确含义

生成任务是 **Subject–Character Compositional Generation / Missing-Pair Completion（书写者—汉字组合泛化 / 缺失组合补全）**。

例如：

- 训练数据中，书写者 A 写过汉字「一、人、入、口、山」；
- 其他书写者写过汉字「明」；
- 但训练集中没有 A 写「明」这一组合；
- 模型利用 A 在其他汉字上的运动特征，以及其他书写者写「明」时学到的字符动作特征，生成 A 写「明」的六轴 IMU 序列。

目标是**泛化到同一个书写者未采集过的不同汉字**，不是扩展书写者人群，也不是主要研究同一个汉字的多条随机轨迹。

当前阶段不做：

- 训练集中完全没出现过的新书写者 zero-shot 生成；
- 训练集中完全没出现过的新汉字类别 zero-shot 生成；
- 未知用户的 few-shot style encoder；
- 通过合成新受试者扩展人群多样性。

测试组合中的 Subject 和 Character 都必须分别在 Train 中出现过，只有具体二元组合没有在 Train 中出现。

### 1.2 形式化目标

真实记录：

\[
X_{s,c}\in\mathbb R^{6\times L_{s,c}},
\]

其中 s 是 Subject ID，c 是 Character ID，L 是原始有效时间点数。输出是指定组合的六轴 IMU 序列：

\[
\widehat X_{s,c}=G_\theta(s,c,\epsilon).
\]

当前模型的条件是两个可学习 embedding：

- Subject Embedding；
- Character Embedding。

随机噪声 epsilon 由 Flow Matching 采样使用。有效点数单独预测，不将秒数或采样率作为模型条件。

---

## 2. 数据现状与数据协议

### 2.1 数据规模

当前生成数据集共有：

- 9 个书写者；
- 50 个汉字类别；
- 450 条记录；
- 每个已观测 Subject–Character 组合通常只有一条真实记录。

当前有效 Subject ID（以项目数据元信息为准）：

~~~text
A, F, lrx, sg, yl, ypb, zjl, zjq, zpc
~~~

六轴通道顺序：

~~~text
ax, ay, az, gx, gy, gz
~~~

分别为三轴加速度和三轴角速度。

### 2.2 组合级数据划分

生成模型有独立的 Subject–Character 组合级划分，不沿用识别任务的字符级划分。

当前实际划分（用户已在 AutoDL 成功运行）：

| Split | 记录数 | 比例 |
|---|---:|---:|
| Train | 315 | 70% |
| Dev | 45 | 10% |
| Test | 90 | 20% |
| Total | 450 | 100% |

约束：

- Train、Dev、Test 的 Subject–Character pair 不重叠；
- 每个 Dev/Test 的 Subject 在 Train 中出现；
- 每个 Dev/Test 的 Character 在 Train 中出现；
- Dev/Test 留出的是完整组合，而不是新 Subject 或新 Character；
- 训练和模型选择不使用 Test；
- 归一化参数和长度模型只从 Train 拟合。

划分元数据在 AutoDL 的 generation/data/ 下，关键文件为 generation_split.json。不要随意重新生成 split，否则结果无法与当前训练 checkpoint 对齐。

### 2.3 原始数据与路径

AutoDL 项目根目录：

~~~text
/root/autodl-tmp/OMC_IMU_Research
~~~

主要路径：

~~~text
../excel/                              # 原始 Excel，按 Subject 子目录组织
generation/data/                       # 生成任务元数据，不是原始信号数组
generation/checkpoint-lrf/             # 本地上游预训练权重，不提交 Git
generation/outputs/joint_lora_smoke/   # 2 epoch smoke run
generation/outputs/joint_lora_r4_full/ # 正式 100 epoch 联合 LoRA 训练
~~~

generation/data/ 关键文件：

- sequence_lengths.csv：每条源记录的有效点数、Subject、Character、split、相对文件路径和源文件哈希等；
- sequence_length_summary.csv：整体、split、Subject 和 Character 长度统计；
- generation_split.json：固定的组合级 split；
- length_model_train.json：仅 Train 拟合的长度估计模型；
- normalization.json：仅 Train 有效点拟合的六轴归一化统计量；
- dataset_manifest.json：通道、输入几何和数据协议；
- 其他 QC 报告，例如 prepare_report.json、ignored_files.csv、skipped_records.csv。

训练 Dataset 仍需访问原始 Excel，因为 generation/data/ 保存的是元数据和归一化参数，不是完整原始 IMU 数组。

### 2.4 变长序列与用户已确认的规则

用户明确要求：

- 不同汉字记录的有效时间点数可以不同；
- Excel 记录有多少有效数值行，就保留多少点；
- 不需要把所有记录重采样到固定长度；
- 不需要考虑 50 Hz 与 100 Hz 的区别；对当前生成模型只处理有序数据点，不用秒数或采样率作为模型条件；
- 短序列尾部补零（原始物理数值空间的六轴零值）；
- 不截断真实有效数据。

当前用户已明确确认：书写者 F 的长记录是有效数据，不是异常值，不需要再调查或裁剪。

当前长度统计（用户提供）：

| 统计量 | 有效点数 |
|---|---:|
| 最小值 | 39 |
| 25% 分位 | 414 |
| 中位数 | 525 |
| 75% 分位 | 687.75 |
| 90% 分位 | 1349.4 |
| 95% 分位 | 2520 |
| 99% 分位 | 3360 |
| 最大值 | 3570 |

各 split：

| Split | Count | Min | Median | Mean | Max |
|---|---:|---:|---:|---:|---:|
| Dev | 45 | 237 | 501 | 655.98 | 3360 |
| Test | 90 | 150 | 550.5 | 745.48 | 3570 |
| Train | 315 | 39 | 523 | 745.14 | 3570 |

最长 10 条记录来自 Subject F。用户已确认它们都是有效动作数据，保留。

数据准备将最长有效长度 3570 向上补齐到模型输入长度：

- Input length：3584；
- VAE stride：4；
- Latent length：896；
- Flow U-Net latent 时间轴有两级 factor-2 下采样；
- 每个 batch 的动态长度需向上取整为 16 的倍数。

### 2.5 归一化、padding 与 mask

- 每个通道采用 Train 有效点拟合的 population mean/std 做 z-score；
- 原始物理零值在标准化空间中对应 -mean/std，因此标准化 padding 不能简单设为 0；
- Dataset 返回 signal、point mask、latent mask、valid_length、subject_index、character_index 及字符串 ID；
- latent mask 按 VAE stride=4 下采样，一个 latent block 中只要有有效输入点，该 latent 位置就视为有效；
- 训练损失只在有效点/latent 区域计算；
- 生成后先反归一化，再把预测有效长度之后的六轴尾部强制设为原始物理零值。

上游 Flow U-Net 的 GroupNorm 沿时间位置统计，普通 loss mask 无法完全消除 padding 对 GroupNorm 的影响。当前训练使用 Length Bucketing，将有效长度相近的记录放在同一 batch，并动态裁剪到 batch 最大有效长度向上取整为 16 的倍数，以减少 padding 影响；并不保证完全消除。

---

## 3. 生成模型与上游预训练模型

### 3.1 Baseline

当前生成 baseline 是公开的 **LRF-IMU**，其核心使用 latent Flow Matching / Rectified Flow 与 VAE。

- 上游仓库：https://github.com/aminsens/LRF-IMU
- Hugging Face 模型仓库：https://huggingface.co/Aminrezaei/LRF-IMU
- Git submodule 路径：generation/lrf_imu/
- 固定 submodule commit：ba333680db97a7bfeaf3e3540274b53dfb9d99c7
- 本地 checkpoint fold：fold_01
- 配置：six_channel_160_40.yaml
- checkpoint manifest：generation/checkpoint-lrf/fold_01/manifest.json

本地预训练权重布局：

~~~text
generation/checkpoint-lrf/
├── six_channel_160_40.yaml
└── fold_01/
    ├── vae.pt
    ├── flow.pt
    └── manifest.json
~~~

VAE、Flow 和 manifest 必须来自同一个 fold。训练脚本会校验 checkpoint SHA-256 与 manifest 是否匹配。

上游预训练权重来自 REALDISP 六通道配置，原始输入几何是 160 points、latent 40 steps、latent channels 48，原始 Activity conditioning 是四分类。Activity label 与当前汉字类别没有语义对应关系，不能直接复用为 Character ID。

当前任务不将 50 Hz/100 Hz 或秒数作为模型条件；只按原始点序列建模。上游预训练数据域与手写数据域不同，因此 checkpoint 能加载、训练 loss 下降都不等于生成质量已得到证明。

### 3.2 当前联合模型

用户明确要求：**VAE 与 Flow 同时用 LoRA 微调，不接受单独微调 VAE 的方案。**

当前实现位于：

- generation/lora.py
- generation/joint_model.py
- generation/train_joint.py
- generation/batching.py

模型组成：

1. 原始 VAE Encoder/Decoder 主干冻结；
2. VAE Encoder/Decoder 插入 LoRA；
3. 原始 Flow U-Net 主干冻结；
4. Flow U-Net 插入 LoRA；
5. 新建 Subject Embedding；
6. 新建 Character Embedding；
7. 原始四类 Activity Embedding 不用于当前手写任务。

LoRA 注入到 Linear、普通 Conv1d、普通 ConvTranspose1d。Grouped/depthwise 长卷积没有做 per-channel LoRA，保持冻结。此处是当前方案的工程取舍，后续可以作为模型能力限制讨论，但不要在没有消融证据前自行改动。

当前训练输出显示：

| 参数组 | 可训练参数量 |
|---|---:|
| VAE LoRA | 27,008 |
| Flow LoRA | 162,176 |
| Subject + Character Embeddings | 15,104 |
| Total | 204,288 |

注入模块数：

- VAE：13；
- Flow：29。

SubjectCharacterFlow 将两个 embedding 加到上游时间 embedding，再送入原始 U-Net 输入投影。模型具体实现以 generation/joint_model.py 为准。

### 3.3 联合损失与梯度路径

当前训练不是先训练 VAE、再冻结 VAE 训练 Flow，而是在同一个优化循环中联合训练。

联合目标：

\[
\mathcal L_{\mathrm{joint}}
=
\lambda_{\mathrm{VAE}}\mathcal L_{\mathrm{VAE}}
+
\lambda_{\mathrm{FM}}\mathcal L_{\mathrm{FM}}.
\]

VAE 部分包括 masked reconstruction（L1/L2）与 KL 项。Flow 部分在 latent 空间做 Flow Matching。

训练使用 VAE posterior mean 作为 z0，并保留梯度计算图，不能 detach：

\[
z_0 = \mu_{\mathrm{VAE}}(X), \quad
z_1\sim\mathcal N(0,I),
\]

\[
z_t=(1-t)z_0+t z_1,\quad
v_{\mathrm{target}}=z_1-z_0.
\]

模型时间输入遵循上游 convention：1000*t。Flow loss 会更新 Flow LoRA，并通过 z0 路径更新 VAE Encoder LoRA；VAE reconstruction/KL 更新 VAE Encoder 和 Decoder LoRA。两项损失在一次 backward/optimizer step 中共同更新。

---

## 4. 已完成的代码、测试与训练

### 4.1 已实现的代码

| 文件 | 当前职责 |
|---|---|
| generation/prepare_data.py | 一次性数据扫描、组合 split、长度/归一化元数据准备 |
| generation/data.py | Excel 读取、pair split、长度统计和长度预测 |
| generation/dataset.py | Train-only normalizer、变长序列、point/latent mask |
| generation/batching.py | Length Bucket Sampler、batch 动态 padding |
| generation/lora.py | Linear/Conv1d/ConvTranspose1d LoRA |
| generation/joint_model.py | VAE + Subject/Character 条件 Flow 模型 |
| generation/train_joint.py | VAE + Flow 联合 LoRA 训练 |
| generation/validate_vae.py | 原始预训练 VAE 的只读重构诊断；不代表联合模型生成质量评价 |
| generation/tests/ | 数据、Dataset、LoRA、联合梯度、batching 等单元测试 |

当前尚未实现：

- generation/sample.py：联合 LoRA checkpoint 恢复、Flow 采样、VAE 解码、输出保存；
- generation/evaluate.py：生成信号质量评价；
- 生成结果可视化脚本；
- Subject Probe / Character Probe 独立评价器；
- 下游识别增强对比实验。

### 4.2 单元测试与 smoke run

曾执行：

~~~bash
python -m unittest discover -s generation/tests -v
~~~

第一次结果有 3 项失败（1 failure + 2 errors）：

- 测试错误地把六轴标准化物理零 padding 都假定为 -1；
- compute_joint_losses 对 NumPy mask 直接调用 .to()。

这两处已修复并提交：

- padding 测试改为逐通道检查 -mean/std；
- compute_joint_losses 使用 torch.as_tensor，兼容 NumPy 和 Tensor。

修复后用户执行了 2 epoch 联合训练 smoke run，成功完成；因此至少证明训练入口、模型加载和小规模训练可运行。但用户没有在后续消息中提供修复后完整 unittest suite 的最终输出，不要写成“21项测试已全部通过”，除非重新运行确认。

Smoke run 结果：

- Train records：315；
- Dev records：45；
- Input/latent length：3584/896；
- VAE LoRA modules：13；
- Flow LoRA modules：29；
- Trainable parameters：204,288；
- 2 epochs 完成；
- 最佳 Dev total loss：0.151495；
- Test 未用于训练。

Smoke output：

~~~text
generation/outputs/joint_lora_smoke/
~~~

### 4.3 正式 100 epoch 联合 LoRA 训练——已完成

用户已在 AutoDL 完成正式训练：

训练命令：

~~~bash
python -m generation.train_joint \
  --data-path ../excel \
  --metadata-dir generation/data \
  --checkpoint-dir generation/checkpoint-lrf/fold_01 \
  --output-dir generation/outputs/joint_lora_r4_full \
  --epochs 100 \
  --patience 15 \
  --batch-size 2 \
  --lora-rank 4 \
  --lora-alpha 8 \
  --vae-lr 5e-5 \
  --flow-lr 1e-4 \
  --embedding-lr 3e-4 \
  --device cuda
~~~

未在命令中显式覆盖的训练参数以 generation/train_joint.py 默认值为准；训练目录中的 train_config.json 是该次运行的最终配置权威来源。代码默认值包括：

- LoRA dropout：0.05；
- weight decay：1e-4；
- KL beta：0.04；
- reconstruction L1 weight：0.1；
- reconstruction L2 weight：0.5；
- VAE loss weight：1.0；
- Flow loss weight：1.0；
- gradient clip：1.0；
- random seed：42。

正式训练输出（用户提供）：

~~~json
{
  "status": "completed",
  "best_epoch": 96,
  "epochs_completed": 100,
  "best_dev_total_loss": 0.021259059653513962,
  "best_checkpoint": "generation/outputs/joint_lora_r4_full/best_joint_lora.pt",
  "last_checkpoint": "generation/outputs/joint_lora_r4_full/last_joint_lora.pt",
  "history_csv": "generation/outputs/joint_lora_r4_full/history.csv",
  "trainable_parameter_counts": {
    "vae_lora": 27008,
    "flow_lora": 162176,
    "subject_character_embeddings": 15104
  },
  "test_split_used": false
}
~~~

Epoch 100 的 loss：

| Metric | Train | Dev |
|---|---:|---:|
| Total | 0.024260 | 0.021573 |
| VAE | 0.009803 | 0.006239 |
| Flow | 0.014457 | 0.015334 |

Best Dev total loss = 0.021259059653513962，best epoch = 96。

Train total 从 smoke 的初始阶段到最终明显下降；最终 Dev loss 与最佳 Dev loss 接近。可以得出训练优化过程正常完成的结论，但**不能仅凭 loss 宣称生成质量好**。目前没有生成样本、生成曲线、DTW/PSD 或独立条件 probe 的实际结果。

正式训练输出目录：

~~~text
generation/outputs/joint_lora_r4_full/
├── best_joint_lora.pt
├── last_joint_lora.pt
├── train_config.json
├── history.csv
└── train_summary.json
~~~

推荐生成评估使用 best_joint_lora.pt（Dev best at epoch 96），不是 last_joint_lora.pt。

### 4.4 重要 checkpoint 恢复事实

best_joint_lora.pt 和 last_joint_lora.pt 是 **adapter-only checkpoint**，不包含原始 VAE/Flow backbone。

训练保存的 payload 包含：

- schema_version；
- checkpoint_type = joint_vae_flow_lora；
- epoch / best_validation_loss；
- config；
- base_checkpoint_identity；
- data_manifest_sha256；
- subject_ids；
- character_ids；
- vae_lora；
- flow_lora_and_conditions；
- lora_reports；
- history；
- optimizer；
- base_weights_included = false。

恢复模型时必须：

1. 从原始同 fold checkpoint 加载 VAE 和 Flow；
2. 使用与训练相同 rank/alpha/dropout 及相同遍历顺序重新注入 LoRA；
3. 根据 checkpoint 中 subject_ids / character_ids 的顺序创建条件 embedding；
4. 将 payload["vae_lora"] 加载到 VAE trainable state；
5. 将 payload["flow_lora_and_conditions"] 加载到 SubjectCharacterFlow trainable state；
6. 严格检查参数名称、shape、checkpoint SHA 和 data manifest SHA。

可复用 generation/lora.py 的 trainable_state_dict / load_trainable_state_dict。不要自行假定 state_dict key 名称；应检查保存代码和测试。

---

## 5. 下一步：实现采样与生成效果评价

当前最重要的工作不是继续训练，而是**用已训练好的 best_joint_lora.pt 真正生成样本，并评价效果**。

### 5.1 建议开发顺序

1. 先实现 checkpoint restore helper；
2. 实现 Flow reverse Euler sampling；
3. 实现 VAE decode、反归一化、有效长度截断和尾部零值处理；
4. 先生成少量 Dev 组合并画六通道图；
5. 验证采样稳定后，再生成全部 Dev 组合；
6. 完成 Dev 指标和条件 probe；
7. 固定采样方案后，才进行 Test 一次性最终评价。

建议新增：

~~~text
generation/
├── sampling.py
├── sample.py
├── evaluate.py
├── visualize.py
└── tests/
    ├── test_sampling.py
    └── test_evaluation.py
~~~

### 5.2 采样数学方向

训练时：

\[
z_0=\mu_{\mathrm{VAE}}(X),\quad
z_1\sim\mathcal N(0,I),
\]

\[
z_t=(1-t)z_0+t z_1,\quad
v_\theta(z_t,t,s,c)\approx z_1-z_0.
\]

生成从噪声端 t=1 反向积分到数据端 t=0。对反向 Euler，若步长 h=1/N：

\[
z\leftarrow z-h\,v_\theta(z,t,s,c),
\quad t:1\rightarrow0.
\]

上式仅给出训练定义推导出的方向。实现前必须核对上游 Flow U-Net 的 forward、time embedding convention、latent mask 和 VAE decode API。不能把上游 Activity sampling 代码未经检查直接照搬，因为当前已经替换成 Subject + Character 条件。

初步可将 10 steps 作为采样起点（上游 paper generation profile 使用 10 steps），但它并不自动意味着适合当前手写域。采样步数应在 Dev 上比较，例如 10/20/40 steps，固定同一批组合和随机种子，报告耗时与质量差异后再选定。

### 5.3 长度处理

完整生成路径需要两种长度设置：

- **Oracle-length diagnostic：** 只为隔离研究信号生成能力，使用真实 Dev 长度；不代表部署场景；
- **Predicted-length generation：** 读取 generation/data/length_model_train.json，调用 generation/data.py 中现有 predict_length(model, subject_id, character_id)，使用 Train-only 两因素加性 log1p 模型预测缺失组合的有效点数。

模型输入长度必须满足 16 的倍数。建议根据预测长度向上取整到 16 的倍数构造采样输入；最终输出按预测有效点数截断，并反归一化后将尾部六轴设为原始零值。需检查生成输入长度与 VAE/Flow 的实际 shape 兼容性，不能只按理论猜测。

长度指标单独报告：

- point-count MAE；
- point-count RMSE；
- relative error。

不要把采样率转换成秒数条件，也不要把 50Hz/100Hz 区别重新引入生成模型。

### 5.4 第一轮 Dev 生成实验

先从 Dev 中选少量留出组合（例如 5–10 组）：

- 每个组合先生成 1 条；
- 固定随机 seed；
- 保存 Subject ID、Character ID、seed、采样步数、预测长度、基础 checkpoint SHA、LoRA checkpoint SHA；
- 保存标准化信号和反归一化原始单位信号，或者至少保存最终原始单位六轴数组；
- 输出六通道真实/生成叠图；
- 检查是否出现 NaN/Inf、异常幅值、通道常数、全零、尾部不为零等错误。

通过后再对全部 45 条 Dev 缺失组合生成。

### 5.5 生成质量评价

不能只看训练 loss，也不能只看曲线是否平滑。至少包含：

**A. 六轴信号质量与分布**

- per-channel mean/std；
- per-channel RMS；
- peak-to-peak / amplitude quantiles；
- PSD / frequency-band power；
- autocorrelation；
- 六通道可视化；
- 真实与生成的长度分布。

**B. 时间序列相似度**

- DTW distance；
- 需要时报告 aligned MAE/RMSE；
- 明确 DTW 的归一化方式、距离定义和时间对齐协议。

单个 Dev pair 通常只有一条真实记录，因此不要把某个生成样本和唯一真实样本之间的逐点差异解释成该组合的真实重复测量分布。时间速度和随机变化可能不同，DTW 也不是充分质量证据。

**C. Subject / Character 条件一致性**

训练两个独立 probe，只使用真实 Train 数据训练：

- Subject Probe：识别生成信号所属书写者；
- Character Probe：识别生成信号对应汉字。

评价生成数据时报告 Subject accuracy / macro-F1、Character accuracy / macro-F1；同时报告同一 probe 在真实 Dev 上的基准成绩。Probe 不得使用生成数据训练，也不得用 Dev/Test 真实信号训练。

**D. 记忆化检查**

- 对生成样本与所有 Train 样本做最近邻距离；
- 检查是否过度接近单条 Train 样本；
- 如采用 DTW 或 learned embedding，说明距离空间和限制；
- 不以单一阈值就断言复制或无记忆化。

**E. 多随机种子**

可对少量相同条件生成 5 个 seed，检查生成输出之间的统计差异、稳定性和模式坍塌。但当前每个已观测 pair 通常只有一条真实记录，因此不能声称已学到该 Subject–Character 组合的真实重复书写分布。

### 5.6 Test 的使用边界

- Dev 用于调采样步数、采样设置和模型诊断；
- Test 在方案固定后只做最终评价；
- Test 组合的真实信号不能用于模型训练、probe 训练、长度模型拟合或采样参数选择；
- 项目研究方案中记录过 zjq/zpc 的 Test 结果曾用于探索性分析。如果继续沿用这些结果，必须标记为 exploratory，不能称为完全独立的 blind test；
- 如果需要严格盲测，考虑重新制定 split 或保留一个从未查看/用于调参的独立评估集合，但必须先评估数据量和组合覆盖约束。

### 5.7 下游识别增强实验

生成质量评价通过后，才进入下游任务：

- Baseline：仅使用真实训练数据训练识别模型；
- Augmentation：真实训练数据 + 生成的缺失组合数据训练同一识别模型；
- 保持识别模型结构、训练参数、验证协议和测试集合一致；
- 比较 EER、TAR@FAR、ROC-AUC 等指标；
- 生成质量好不等于识别性能必然提升，必须由下游实验验证。

生成模型和识别模型始终是两个独立模型。生成模型只产出合成 IMU 数据，之后再由识别训练流程选择是否使用这些数据。

---

## 6. AutoDL 操作提示

从仓库根目录更新代码：

~~~bash
cd /root/autodl-tmp/OMC_IMU_Research
git pull --ff-only origin main
git submodule sync --recursive
git submodule update --init --recursive
~~~

安装上游依赖（若环境已安装则无需重复）：

~~~bash
python -m pip install -e "generation/lrf_imu[training]"
~~~

当前已训练的结果位于：

~~~text
generation/outputs/joint_lora_r4_full/
~~~

正式生成前建议先检查本地文件是否存在：

~~~bash
ls -lh \
  generation/checkpoint-lrf/fold_01/vae.pt \
  generation/checkpoint-lrf/fold_01/flow.pt \
  generation/checkpoint-lrf/fold_01/manifest.json \
  generation/outputs/joint_lora_r4_full/best_joint_lora.pt \
  generation/outputs/joint_lora_r4_full/train_config.json \
  generation/data/normalization.json \
  generation/data/length_model_train.json \
  generation/data/dataset_manifest.json \
  generation/data/generation_split.json
~~~

如果要重新检查现有单元测试：

~~~bash
python -m unittest discover -s generation/tests -v
~~~

注意：generation/data/、generation/checkpoint-lrf/、generation/outputs/ 等 AutoDL 数据和模型产物不应提交到 GitHub。仓库忽略规则应保持有效。

---

## 7. 当前必须避免的误区

1. **不要重新单独微调 VAE。** 用户已明确要求 VAE + Flow 同时联合 LoRA 微调。
2. **不要把识别模型与生成模型合并。** 两个模型、两个实验目标。
3. **不要把生成目标理解为新书写者生成或新汉字 zero-shot。** 当前是已见 Subject × 已见 Character 的未见组合补全。
4. **不要按秒数或采样率重新处理序列。** 当前模型使用有效点数，不使用 50/100 Hz 条件。
5. **不要截断 Subject F 的长记录。** 用户已确认这些都是有效数据。
6. **不要用标准化空间的 0 代替原始物理零 padding。** 标准化 padding 应为 -mean/std，最终反归一化后尾部为六轴原始零值。
7. **不要把 best_joint_lora.pt 当成完整模型。** 必须与同一 fold 的原始 VAE/Flow checkpoint 配合恢复。
8. **不要只凭 train/dev loss 判断生成质量。** 必须真正采样并评价信号、条件一致性、长度和记忆化。
9. **不要提前使用 Test 调参。** Dev 用于开发，Test 用于最终固定方案评价。
10. **不要将“代码已提交”写成“生成实验已验证”。** 当前训练已完成，但生成采样与生成质量评价尚未完成。

---

## 8. 接手后的第一项具体任务

先检查当前仓库中以下文件及其真实 API：

- generation/train_joint.py
- generation/joint_model.py
- generation/lora.py
- generation/dataset.py
- generation/data.py
- generation/lrf_imu/src/lrf_imu/models/vae.py（以 submodule 实际目录为准）
- generation/lrf_imu/src/lrf_imu/models/flow.py（以 submodule 实际目录为准）
- generation/outputs/joint_lora_r4_full/train_config.json（AutoDL 本地文件）
- generation/outputs/joint_lora_r4_full/best_joint_lora.pt（AutoDL 本地文件）

随后优先实现：

1. generation/sampling.py：安全加载基础 checkpoint 与 adapter，完成条件 Flow reverse sampling；
2. generation/sample.py：CLI 输入 Subject、Character、seed、steps、length mode，保存生成六轴序列；
3. generation/tests/test_sampling.py：检查 checkpoint 恢复、条件 ID、shape、有限数值、长度和尾部零值；
4. 先跑 1 个 Dev 组合，再扩展到全部 Dev；
5. generation/evaluate.py：生成质量、条件 probe、长度误差和最近邻记忆化评价。

请先做代码审查和采样方案说明，再开始写代码。重点确认上游 VAE decode API、Flow 时间输入、LoRA state dict 名称和输入长度几何，不要猜接口。

---

## 9. 研究项目与当前状态的一句话总结

**六轴 IMU 手写生物识别项目的生成分支，已基于 LRF-IMU 完成 Subject–Character 组合级数据准备、变长 Dataset、联合 VAE + Flow LoRA 训练，并在 AutoDL 完成 100 epoch 正式训练（最佳 epoch 96，最佳 Dev total loss 0.021259）；下一步不是继续训练，而是实现采样、生成 Dev 缺失组合、检查六轴信号质量与 Subject/Character 条件一致性，之后再进行 Test 最终评价和下游识别增强实验。**
