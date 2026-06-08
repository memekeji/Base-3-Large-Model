# Trivita Video Generation Model

Trivita 是一个用于视频生成研究与演示的 Python 项目，包含三进制权重视频扩散模型、训练流程、推理服务和 FastAPI 接口示例。

## 重要声明

本项目当前未经过完整训练，不包含可直接用于生产的视频生成能力保证。仓库中的代码主要用于模型结构、训练流程、推理接口和工程实现参考。

如需获得可用模型效果，需要自行准备合法授权的数据集，并按照项目训练流程完成训练、评估与安全测试。

## 开发公司

广州米姆信息科技有限公司

## 联系我们

www.51mimu.com

## 功能概览

- 三进制权重视频扩散模型结构
- 文本到视频与图像到视频的推理接口
- FastAPI 服务与 OpenAI 风格接口示例
- 开放数据集准备与审核脚本
- 训练、导出和生成验证脚本

## 环境要求

- Python 3.10+
- PyTorch 2.0+
- CUDA 环境可选，CPU 可运行部分基础流程但推理速度较慢

## 安装依赖

```bash
pip install -r requirements.txt
```

在中国大陆网络环境下，可使用可信镜像源安装依赖，例如：

```bash
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

## 快速启动

启动 API 服务：

```bash
python server.py --host 0.0.0.0 --port 8000
```

启动本地演示服务：

```bash
python serve_video.py
```

运行基准检查：

```bash
python server.py --benchmark
```

## 训练说明

项目提供训练入口与数据准备脚本，但当前开源版本不附带经过训练验证的可用模型权重。训练前请确认数据集授权、存储路径、显存配置和训练参数。

常见入口：

```bash
python prepare_open_dataset.py
python run_train.py
python run_production_pretrain.py
```

## 开源发布说明

为避免误传大文件、训练产物、缓存和本地输出，以下内容不应提交到公开仓库：

- `checkpoints_*` 目录
- `data` 目录中的原始或下载数据
- `outputs` 目录中的生成结果
- `__pycache__` 和 `*.pyc`
- `*.pt`、`*.pth`、`*.ckpt`、`*.safetensors` 等模型权重文件
- 本地环境配置、密钥和临时文件

## 许可证

本项目使用 Apache License 2.0 开源，详见 `LICENSE`。
