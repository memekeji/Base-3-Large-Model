# Trivita 视频生成模型

Trivita 是一个轻量级视频扩散研究原型，包含文本到视频、实验性图像到视频、训练和三值导出。卷积和部分线性层的权重取值为 `{-1, 0, +1}`，以 `int8` 和浮点缩放因子存储；前向仍使用浮点算子，不是原生三进制计算。文本编码器、归一化等保留浮点权重。

**现有权重仅适合验证流程，不代表画质达标。** 本地 `best.pt` 来自第 79 个优化步，训练配置为 128×128、8 帧；本地数据目录仅有 22 条通过抽样审计的视频，部分 WebM 的解码日志仍提示文件提前结束。抽查 640×384 的生成样本仍可见明显彩色噪声，未呈现提示词中的主体。开放仓库不附带模型权重或训练数据。

## 推理

使用 Python 3.10+ 和 PyTorch 2.4+。GPU 推理需要与显卡兼容的 CUDA 版 PyTorch。MP4 由系统 FFmpeg 或 `imageio-ffmpeg` 编码。

```bash
pip install -r requirements.txt
python serve_video.py --checkpoint checkpoints_production/video_model_ternary.pt
python server.py --checkpoint checkpoints_production/video_model_ternary.pt
```

演示监听 `127.0.0.1:8899`，API 监听 `127.0.0.1:8000`，接口文档位于 `/docs`。`POST /v1/video/generations` 至少需要 `prompt`，可指定 `size`、`num_frames`、`fps`、`seed`、`negative_prompt`，或传入 Base64 `image`。默认返回下载 URL；`response_format: "b64_json"` 返回完整 MP4 的 Base64。

两个入口共享严校验的检查点加载器。新导出文件内含文本编码器；旧版导出仍需同目录的 `text_encoder.pt`。找不到权重或维度不匹配时直接报错。CUDA 默认 FP16；可用 `--fp32` 排查精度问题，或用 `--device cpu` 在无 GPU 时运行。

### 电影画面微调（Wan2.1 + 自有 LoRA）

当前自研 Trivita 权重没有达到可用画质，不能通过继续训练几百步变成多题材电影模型。本路线以 [Wan2.1 T2V 1.3B](https://github.com/Wan-Video/Wan2.1)（Apache-2.0）为冻结底模，用团队有权用于商业训练的视频和逐条镜头描述训练自有电影摄影/光色 LoRA。交付物是 **Wan2.1 底模 + 团队训练的 LoRA**，不是从零训练的基础模型；LoRA 调整视觉风格，不承诺从小数据学会新题材。训练复用 [DiffSynth-Studio 官方 Wan LoRA 入口](https://github.com/modelscope/DiffSynth-Studio)。

本机 12 GB RTX 5070 的试跑配置先用 480×832、17 帧、rank 32 和梯度检查点卸载。训练显存尚未在本机验证，首次训练必须先用少量授权素材做冒烟；若 OOM，降低分辨率或 rank，不能把未跑通的配置称为可用。当前 `data/quality_pilot`、海岸候选和 LTX 蒸馏提示词都不是电影训练集，不会自动纳入。

为 DiffSynth-Studio 单独准备与其版本兼容的 Python/CUDA 环境，然后克隆其仓库并安装：

```powershell
git clone https://github.com/modelscope/DiffSynth-Studio.git tools/DiffSynth-Studio
python -m pip install -e tools/DiffSynth-Studio
```

把有明确商业训练权利的素材放入 `data/film_lora/media`，并创建 `data/film_lora/manifest.jsonl`，每行一个 JSON 对象：

```json
{"path":"clip-001.mp4","caption":"Wide anamorphic night exterior, a rain-soaked 1970s street, a lone taxi crosses frame left to right, slow lateral dolly, tungsten practicals against cool blue shadows, restrained film grain.","source_id":"production-2026-scene-014","source_url":"https://your-rights-record/scene-014","license":"owned-production","commercial_use":true,"training_allowed":true}
```

`source_id` 应标识原始电影/拍摄来源，而不是单个切片；同一来源只会进入一个数据划分。工具校验文件路径、字幕、授权字段和重复内容，按来源分出留出集，输出 DiffSynth `video,prompt` CSV。先执行 dry-run 检查分组与命令：

```powershell
python train_film_lora.py `
  --manifest data/film_lora/manifest.jsonl `
  --media-root data/film_lora/media `
  --diffsynth-root tools/DiffSynth-Studio `
  --metadata-dir outputs/film_lora/run-001/metadata `
  --output checkpoints_film_lora/run-001
```

确认底模许可、训练清单和输出路径后，增加 `--execute` 才会下载缺少的 Wan 权重并开始 LoRA 训练。训练完成后从 `checkpoints_film_lora/run-001` 选择生成的 LoRA 文件，用相同提示词和种子分别比较底模与微调模型：

```powershell
python generate_film_lora.py --prompt "A detective enters a dim jazz club, slow dolly in, practical amber lights, deep shadows, 35mm film grain." --seed 42 --output outputs/film-base.mp4
$lora = Get-ChildItem checkpoints_film_lora/run-001 -Filter '*.safetensors' -Recurse | Select-Object -First 1 -ExpandProperty FullName
python generate_film_lora.py --lora $lora --prompt "A detective enters a dim jazz club, slow dolly in, practical amber lights, deep shadows, 35mm film grain." --seed 42 --output outputs/film-lora.mp4
```

是否达标按留出来源上的多场景对照判断：主体/动作符合描述、镜头运动稳定、画面无明显闪烁，并且电影光色风格相对底模有一致提升。当前没有电影素材，也没有训练出的自有 LoRA；因此此提交落地训练与生成管线，不宣称模型已经可用。

### 720P 工作台（LTX 浮点画质基线）

工作台默认使用 LTX 浮点基线，不再将三值学生补丁作为生成默认值。启动本地 720P 工作台：

```powershell
python serve_video.py --device cuda --port 8900 --ltx-workbench
```

打开 `http://127.0.0.1:8900/`，输入英文提示词后点击「生成视频」。输出固定为 **1280×720、24 FPS、240 帧、10 秒**，支持预览和下载。工作台要求本机隔离 LTX 环境；模型文件不随仓库分发。旧的 `--student <path>` 启动参数仍作为兼容别名接受，但不会加载该学生权重。同一海滩提示词与种子 42 的新对照中，浮点版本保留了红衣行人，学生版本未保留；浮点生成耗时约 99 秒、PyTorch 峰值已分配显存约 5.0 GiB。该单样本结果不代表开放域画质验收通过。

中文输入尚未通过语义测试。实测本机 T5 分词器把“小桥流水人家”中的汉字合并为一个未知词元；相同场景的扩写中文在浮点教师和三值学生上都漏掉石桥和房屋。使用同一随机种子和英文场景描述，两种权重均生成了石桥、河道和白墙黑瓦房屋。工作台拦截含汉字的请求，并在结果旁显示实际提交的提示词；这不是对任意英文提示词准确性的保证。

学生按层拟合浮点教师的去噪激活，使用三值量化感知训练和每输出通道缩放。仅替换 12 个前馈输出投影（201,326,592 个参数，占去噪器 **10.47%**）；文本编码器、VAE、注意力等保持浮点。该文件是约 192 MiB 的投影补丁，启动推理时校验配套底模的 SHA-256，不能脱离 LTX 使用，也不是自研 Trivita 或原生三进制计算。底模与派生权重适用本机 `checkpoints_reference_ltx/weights/LTX-Video-Open-Weights-License-0.X.txt`，按上游条款使用；不要作为 Apache 权重发布。

复跑训练（输出须为新文件）：

```powershell
$env:OMP_NUM_THREADS = '4'
& checkpoints_reference_ltx/runtime/Scripts/python.exe -B train_ltx_student.py `
  --train-prompt 'A bright blue tractor drives slowly through a green field, fixed camera.' `
  --train-prompt 'A gray bicycle rolls along a cobblestone street. The camera follows from the side.' `
  --validation-prompt 'A small red sailboat glides across a misty lake, wide shot, soft daylight.' `
  --output checkpoints_reference_ltx/student_12_repro.pt
```

试验使用两个训练提示词、一个独立留出提示词，每层 32 步。与同覆盖率的直接量化相比，留出提示词的 12 层平均投影 MSE 从 **0.36868 降至 0.25348**；该数据不是视频画质评分。RTX 5070 上用未参与训练的行人提示词、种子 42 冷启动实测 **95.5 秒**，PyTorch 峰值已分配/预留显存 **4,877/6,176 MiB**；抽帧可辨认行人及步行动作。单机和少数提示词的结果不代表开放域画质通过或低显存显卡实机兼容。

### 自动环境音与对白

保持「自动环境音」开启，工作台会根据英文提示词选择本地实录环境音（例如 `flowing canal` 匹配流水，`forest` 匹配林间风与鸟鸣）。未命中或没有相应素材时不会随机配音，结果会显示未匹配。填写「对白」使用本机 Kokoro int8 中英多音色模型合成；对白最长 160 字符，若无法在 10 秒内自然读完会提示缩短。MP4 音频为双声道 AAC，与视频同长，画面不重新编码。

Kokoro 模型需要 `checkpoints_audio/kokoro-int8-multi-lang-v1_1` 文件夹及已安装的 `sherpa-onnx`。模型许可和文件随本机权重目录提供；模型不纳入 Git。此功能是提示词选环境音与合成配音，不会自己编台词、克隆声音或让人物口型跟对白同步。中文对白不改变 LTX 画面模型仅使用英文描述的现状。

```powershell
python prepare_open_audio.py
python serve_video.py --device cuda --port 8900 --ltx-workbench
```

公开音频已下载并校验到 `data/open_audio`。`licenses.jsonl` 保存逐条来源、许可和校验和，`ambience` 是已接入的播放素材，`candidates` 是待人工标注的独立录音。现有样本只够验证流程，未用于训练新的音频模型。

下一阶段的数据分开准备：用 [FSD50K 原始发布](https://zenodo.org/records/4060432) 做环境声分类或匹配，按每条录音许可筛选并沿用官方划分；用 [AISHELL-1 原始发布](https://www.openslr.org/33/) 的音频和转录做普通话语音研究，按说话人隔离训练和测试，不把说话人身份当作声线授权。两者都不是逐帧视听配对数据。声音与动作同步训练需要额外收集带原始同期声、清晰事件时间标注且许可经核实的开放视频，按原视频隔离留出集。不要把后配音的导出成片当作同期声真值。

## 720P、10 秒

在项目目录执行以下命令。`--hd10` 固定原尺寸 **1280×720、24 FPS、240 帧**。去噪在同一条潜变量时间线上使用重叠窗口；默认窗口大小取检查点的训练帧数，重叠 1/4。解码裁掉 VAE/UNet 对齐所需的填充，逐帧交给 H.264 编码，不重复帧、不插帧、不把低分辨率帧放大到 720P。窗口只能约束局部时间上下文，不能保证长镜头的一致性。

```bash
python verify_generation.py --hd10 --device cuda --steps 12 --guidance 5 --guidance-rescale 0.7 --seed 42 --keep-output
```

RTX 5070 测试中（8 帧窗口、重叠 2 帧），旧权重、校准权重的生成与编码分别用时 48.5 和 47.7 秒，两者的 PyTorch 峰值已分配/预留显存均为 372.60/800.00 MiB，不含 CUDA 驱动等进程开销。以 OpenCV 实际读出 240 帧，另用 `ffprobe` 确认 H.264、1280×720、24 FPS、10.000 秒。**这里通过的是视频规格和资源测试，两版权重的画面都未呈现提示词中的主体。** 10 秒路径通过命令行提供，现有网页和 API 的时长控制不变。

## 训练与导出

使用授权视频和 `licenses.jsonl`，先运行 `python audit_open_dataset.py --root data/open_pretrain` 检查数据。清单每行包含相对 `path`、`license`、布尔值 `commercial_use`、`training_allowed`，以及可选的 `caption`。请为正式训练提供逐条视频字幕；目录类别名只作为缺少字幕时的回退。以下是小模型起点，不是画质训练配方：

```bash
python run_train.py --data-root data/open_pretrain --output-dir checkpoints_train --image-size 128 --num-frames 8 --model-channels 128 --channel-mult 1,2,2 --attention-levels 1,2 --vae-base-channels 32 --text-dim 128 --text-layers 2 --text-heads 4 --max-text-length 64 --grad-accum-steps 4
python -m trivita.training.export_ternary --checkpoint checkpoints_train/last.pt --output checkpoints_train/video_model_ternary.pt
```

`--ternary-qat` 在训练时模拟导出后的三值权重，保留浮点主权重和梯度。用 `--init-from` 加载架构相同的浮点训练权重到新训练目录，用 `--resume` 恢复同版训练检查点的优化器。旧训练检查点的优化器可能包含已移除的懒初始化参数，使用 `--init-from` 即可继续使用其模型权重。

训练 16:9 片段时，加 `--image-width 1280 --image-height 720 --clip-fps 24`。输入保持纵横比并居中裁剪，局部片段按固定时间步采样；请先将可变帧率素材转为恒定帧率并检查文件完整性。原始 22 条素材没有逐条字幕，本地试验另从中选取并标注了 16 条短片。这个规模不足以验证开放域文本到视频画质。

对未使用 QAT 的浮点检查点，可用 `--calibrate-ternary` 按层拟合三值阈值和缩放，不改变权重格式。对 6 段本地样本各取 2 帧重建的平均 PSNR 为 9.15 → 10.36 dB；这是小样本重建对照，不是生成画质评分。QAT 检查点保留训练时的量化规则，不使用该选项。

```bash
python -m trivita.training.export_ternary --checkpoint checkpoints_production/best.pt --output checkpoints_hd10_calibrated/video_model_ternary.pt --calibrate-ternary
python verify_generation.py --hd10 --checkpoint checkpoints_hd10_calibrated/video_model_ternary.pt --device cuda --steps 12 --guidance 5 --guidance-rescale 0.7 --seed 42 --keep-output
```

### 分阶段画质试验

先用 `--stage vae` 训练重建，在按场景隔离的验证目录上执行 `verify_reconstruction.py`。再用 `--stage diffusion --vae-checkpoint <VAE权重>` 固定编码器和解码器训练扩散模型；此阶段要求各训练视频都有 `caption`。潜变量缩放用训练目录估计，不使用验证集估计。三值扩散需要对应的 QAT VAE，两阶段都用 `--ternary-qat`；导出时不加 `--calibrate-ternary`。VAE 单独的权重不可用于生成。评估完整浮点扩散检查点时使用 `verify_generation.py --float-checkpoint`。

本地试验使用 `data/quality_pilot/train` 的 13 个带字幕片段及 `data/quality_pilot/validation` 的 3 个独立场景。以下为 192×112 的 24 张留出帧平均重建 PSNR，并非生成质量评分：旧浮点 **12.44 dB**、旧校准三值 **11.72 dB**、分阶段浮点 VAE **13.24 dB**、分阶段 QAT VAE **13.67 dB**。浮点扩散与其训练后三值导出在同一海边行人提示词下均未生成可辨认主体；不应据此替换正式默认权重。

冻结 QAT VAE 后训练了 560 个扩散优化步，导出文件位于 `checkpoints_quality_pilot/diffusion_qat/video_model_ternary.pt`，导出后重建 PSNR 仍为 13.67 dB。RTX 5070 上生成与编码 1280×720、240 帧、24 FPS、10.000 秒的用时为 **29.0 秒**，PyTorch 峰值已分配/预留显存为 **353.03/700.00 MiB**。抽查画面仍没有可辨认的人或海滩，画质未通过；保留默认权重不变。

```bash
python verify_reconstruction.py --data-root data/quality_pilot/validation --checkpoint checkpoints_production/best.pt checkpoints_hd10_calibrated/video_model_ternary.pt checkpoints_quality_pilot/vae_float/last.pt checkpoints_quality_pilot/vae_qat/last.pt
python verify_reconstruction.py --data-root data/quality_pilot/train --checkpoint checkpoints_quality_pilot/vae_qat/last.pt --estimate-scale
python verify_generation.py --hd10 --checkpoint checkpoints_quality_pilot/diffusion_qat/video_model_ternary.pt --device cuda --steps 12 --guidance 5 --guidance-rescale 0.7 --seed 42 --prompt "A person walks by the water on a sandy beach under a blue sky." --keep-output
```

## 复测

```bash
python -m unittest discover -s tests -v
python verify_generation.py --width 640 --height 384 --frames 16 --steps 8 --seed 42 --guidance 7 --guidance-rescale 0.7 --keep-output
```

RTX 5070、本地三值检查点、640×384、16 帧、8 步、CFG 7：生成阶段的 PyTorch 峰值已分配显存从 **2,157.69 MiB** 降至 **148.98 MiB**，优化后峰值预留显存为 **234 MiB**。这是单卡、单请求的 PyTorch 统计，不包含驱动或其他进程开销，也不等于已在低显存实机完成兼容测试。

`verify_generation.py` 检查编码、帧数、尺寸和基础像素统计，不评价语义或画质。画质验收需使用独立评估视频和固定提示词，单独检查主体可辨识性、提示词匹配、运动连贯性和闪烁情况。

### 本地 720P 交付候选

本机隔离目录 `checkpoints_reference_ltx` 保存了 Lightricks LTX-Video 2B 0.9.8、SHA-256 校验后的权重和隔离 Python 环境。复跑入口是 `reference_hd10.py`，采用低分辨率去噪、潜空间放大、全分辨率细化和分块解码，**不是 Trivita 自研模型**。上游模型权重有单独的许可；使用或重新分发前应审核 `checkpoints_reference_ltx/weights/LTX-Video-Open-Weights-License-0.X.txt`，不能沿用本仓库的 Apache 许可。
## 许可证

同一海滩提示词、种子 42、RTX 5070：浮点基线生成了可辨认的红衣行人和海浪；将 12 个去噪块的前馈输出投影替换为三值权重后仍可辨认，但颜色与构图有变化。混合权重覆盖 201,326,592 个去噪参数（10.47%），仍使用浮点前向算子。两次都核验了 H.264、1280×720、240 帧、24 FPS、10.000 秒。浮点/混合冷启动分别为 92.6/93.4 秒，PyTorch 峰值已分配均为 9,176 MiB，预留分别为 9,902/9,818 MiB。没有证据表明该混合精度方案降低了峰值已分配显存。

```powershell
$env:OMP_NUM_THREADS = '4'
& checkpoints_reference_ltx/runtime/Scripts/python.exe -B reference_hd10.py --seed 42 --prompt 'A wide cinematic shot at a sunny beach. A person in a red jacket walks from left to right along the waterline, with small blue waves washing onto the sand. Stable camera, realistic daylight.'
```

默认使用 CPU 文本编码、12 块混合三值和分块前馈。输出后读取 MP4 验证尺寸、帧数与帧率；这不是内容验收。用 `--ternary-blocks 0` 切换浮点对照，`--no-text-cpu` 切换 GPU 文本编码，`--ff-chunk 0` 可关闭前馈分块。脚本默认复用配置和权重一致的潜变量缓存；冷启动计时使用 `--fresh`。混合候选也生成了火车场景，但行进方向与提示词冲突。重叠解码在同一海滩潜变量上将最大相邻帧平均像素差从 3.92 降至 3.07（320×180、8 位像素），不是全量画质评分。

皮划艇提示词、种子 105、RTX 5070 的对照：

| 配置 | 去噪器三值参数 | 冷启动 | PyTorch 峰值已分配 / 预留 |
| --- | ---: | ---: | ---: |
| 优化前 12 块 | 10.47% | 131.5 秒 | 8,236 / 9,818 MiB |
| 默认 12 块：去掉文本填充、前馈分块 | 10.47% | 110.2 秒 | 7,757 / 9,436 MiB |
| 实验 28 块 | 24.42% | 108.6 秒 | 7,498 / 9,482 MiB |
| 当前默认 12 块：再按阶段加载模型 | 10.47% | 100.3 秒 | 4,880 / 6,196 MiB |

这些样片均为 1280×720、240 帧、24 FPS、10.000 秒。28 块在抽帧中明显损失了山林和划手的细节，因此没有设为默认。按阶段加载只在去噪时保留所需的 VAE 统计量，上采样器只在两段去噪之间放到 GPU，解码复用同一份 VAE。单独关闭缓存复测阶段加载前后的 12 块配置，用时 105.4 → 100.3 秒，两份 MP4 的 SHA-256 完全相同。峰值数据来自单请求，不含驱动等额外开销，不能据此判定 8 GB 显卡兼容。

海滩提示词、种子 42 在同一 RTX 5070 上另以 7 GiB 的 PyTorch CUDA 分配器限额进行冷启动，98.6 秒完成生成和编码，峰值已分配/预留为 4,879 / 6,194 MiB，输出通过相同规格校验。这是软件限额测试，不是 8 GB 显卡实测。

原自研默认权重保持不变。候选扩充数据位于 `data/quality_candidates`，有 9 段通过抽样审计；来源描述并非逐条训练字幕，完成内容与许可复核前不并入正式训练集。

训练权重、数据与生成视频默认不纳入 Git 管理。项目由广州米姆信息科技有限公司开发，采用 Apache License 2.0，见 `LICENSE`。
