# README

## 环境配置

### 1. 基础环境安装

```bash
# 创建conda环境
conda create -n MTECVR python=3.10
conda activate MTECVR

# 安装PyTorch (根据CUDA版本选择)
pip install torch==2.6.0+cu118 torchvision --index-url https://download.pytorch.org/whl/cu118

# 安装其他依赖
pip install transformers
pip install decord
pip install pandas
pip install ftfy
pip install regex
pip install tqdm
pip install opencv-python
pip install timm
pip install nltk
```

### 2. 大模型环境配置

#### Llama-3.1-8B-Instruct 配置
```bash
# 下载Llama模型到项目根目录
# 确保模型路径为: ./Llama-3.1-8B-Instruct/
```

#### VideoLLaMA2-7B 配置
```bash
# 下载VideoLLaMA2模型到项目根目录
# 确保模型路径为: ./VideoLLaMA2-7B/
```

### 3. CLIP模型下载

请下载 [ViT-B-32.pt](https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt) 模型文件，并将其放置在 `tvr/models/` 目录下。

## 数据集准备

### 支持的数据集
- **MSR-VTT**: 微软研究院视频到文本数据集
- **ActivityNet Captions**: 活动识别数据集

### 数据集目录结构

```
data/
├── MSR-VTT/
│   ├── anns/                    # 标注文件
│   │   ├── train_list.txt
│   │   ├── val_list.txt
│   │   └── test_list.txt
│   └── videos/                  # 视频文件
│       ├── video0.mp4
│       └── ...
└── ActivityNet/
    ├── anns/                    # 标注文件
    └── videos/                  # 视频文件
```

##  标签提取模块

MTECVR的核心创新在于使用大模型提取高质量的语义标签。项目提供了四个标签提取脚本：

### 1. MSR-VTT文本标签提取

```bash
python msrvtt_text_tag_extract.py
```

**功能**: 使用Llama-3.1-8B从视频描述文本中提取语义标签

**输入**: 
- MSR-VTT数据集的videodatainfo.json文件
- 包含视频ID和对应的文本描述

**输出**: 
- `msrvtt_text_tags_new.json`: 包含每个视频的文本标签
- 格式: `[{"video_id": "video0", "text_tags": ["music", "performance", ...]}, ...]`

### 2. MSR-VTT视频标签提取

```bash
python msrvtt_video_tag_extract.py
```

**功能**: 使用VideoLLaMA2-7B从视频内容中提取视觉标签

**输入**: 
- MSR-VTT视频文件目录
- 支持.mp4和.webm格式

**输出**: 
- `msrvtt_video_tags_new.json`: 包含每个视频的视觉标签
- 格式: `[{"video_id": "video0", "video_tags": ["outdoor", "sports", ...]}, ...]`

### 3. ActivityNet文本标签提取

```bash
python activitynet_tag_extraction.py
```

**功能**: 处理ActivityNet数据集的文本标签提取

**输入**: 
- `./activitynet/train.json`
- `./activitynet/val_1.json`

**输出**: 
- `activitynet_text_tags.json`: 包含训练集和验证集的文本标签

### 4. ActivityNet视频标签提取

```bash
python activitynet_video_tag_extractor.py
```

**功能**: 处理ActivityNet数据集的视频标签提取

**输入**: 
- `./activitynet/Activity_Videos/`: 视频文件目录

**输出**: 
- `activitynet_video_tags.json`: 视频标签结果

## 模型训练

### 1. MSR-VTT数据集训练

#### MTECVR模型训练 (推荐)
```bash
python main_retrieval.py \
--do_train 1 \
--workers 12 \
--distributed 0 \
--device cuda:0 \
--n_display 50 \
--batch_size 64 \
--batch_size_val 64 \
--lr 5e-5 \
--coef_lr 1e-3 \
--epochs 10 \
--anno_path data/MSR-VTT/anns \
--video_path ../MSRVTT/all_videos \
--datatype msrvtt \
--max_words 32 \
--max_frames 12 \
--video_framerate 1 \
--output_dir output/new_mte_cvr3 \
--center 8 \
--temp 3 \
--alpha 0.01 \
--beta 0.005 \
--model_name MTECVR \
--use_visual_tags \
--use_textual_tags
```

#### DiCoSA基线模型训练
```bash
python main_retrieval.py \
--do_train 1 \
--workers 12 \
--distributed 0 \
--device cuda:0 \
--n_display 50 \
--batch_size 64 \
--batch_size_val 64 \
--lr 5e-5 \
--coef_lr 1e-3 \
--epochs 10 \
--anno_path data/MSR-VTT/anns \
--video_path ../MSRVTT/all_videos \
--datatype msrvtt \
--max_words 32 \
--max_frames 12 \
--video_framerate 1 \
--output_dir output/DiCoSA_msrvtt \
--center 8 \
--temp 3 \
--alpha 0.01 \
--beta 0.005 \
--model_name DiCoSA
```

### 2. ActivityNet数据集训练

```bash
python main_retrieval.py \
--do_train 1 \
--workers 12 \
--distributed 0 \
--device cuda:0 \
--n_display 10 \
--batch_size 32 \
--batch_size_val 32 \
--lr 5e-5 \
--coef_lr 1e-3 \
--epochs 15 \
--anno_path data/ActivityNet/anns \
--video_path data/ActivityNet/videos \
--datatype activity \
--max_words 64 \
--max_frames 64 \
--video_framerate 1 \
--output_dir output/MTECVR_activity \
--center 8 \
--temp 3 \
--alpha 0.01 \
--beta 0.005 \
--t2v_beta 50 \
--v2t_beta 50 \
--model_name MTECVR \
--use_visual_tags \
--use_textual_tags \
--visual_tags_path ./activitynet_video_tags.json \
--textual_tags_path ./activitynet_text_tags.json
```

### 关键训练参数说明

| 参数 | 说明 | MSR-VTT推荐值 | ActivityNet推荐值 |
|------|------|---------------|-------------------|
| `--distributed` | 分布式训练标志 | 0 | 0 |
| `--device` | 指定GPU设备 | cuda:0 | cuda:0 |
| `--workers` | 数据加载进程数 | 12 | 12 |
| `--batch_size` | 训练批次大小 | 64 | 32 |
| `--batch_size_val` | 验证批次大小 | 64 | 32 |
| `--lr` | 学习率 | 5e-5 | 5e-5 |
| `--coef_lr` | BERT分支学习率 | 1e-3 | 1e-3 |
| `--epochs` | 训练轮数 | 10 | 15 |
| `--video_path` | 视频文件路径 | ../MSRVTT/all_videos | data/ActivityNet/videos |
| `--model_name` | 模型类型 (DiCoSA/MTECVR) | MTECVR | MTECVR |
| `--use_visual_tags` | 是否使用视觉标签 | True | True |
| `--use_textual_tags` | 是否使用文本标签 | True | True |
| `--center` | 概念中心数量 | 8 | 8 |
| `--temp` | 温度参数 | 3 | 3 |
| `--alpha` | 概念间解耦损失权重 | 0.01 | 0.01 |
| `--beta` | 概念内对齐损失权重 | 0.005 | 0.005 |
| `--t2v_beta` | T2V重排序参数 | - | 50 |
| `--v2t_beta` | V2T重排序参数 | - | 50 |

##  模型评估

### 使用预训练模型评估

```bash
python main_retrieval.py \
--do_eval 1 \
--workers 12 \
--distributed 0 \
--device cuda:0 \
--n_display 50 \
--batch_size 64 \
--batch_size_val 64 \
--lr 5e-5 \
--coef_lr 1e-3 \
--epochs 10 \
--anno_path data/MSR-VTT/anns \
--video_path ../MSRVTT/all_videos \
--datatype msrvtt \
--max_words 32 \
--max_frames 12 \
--video_framerate 1 \
--output_dir output/eval_results \
--center 8 \
--temp 3 \
--alpha 0.01 \
--beta 0.005 \
--model_name MTECVR \
--use_visual_tags \
--use_textual_tags \
--visual_tags_path ./msrvtt_video_tags_new.json \
--textual_tags_path ./msrvtt_text_tags_new.json \
--init_model ./best.pth
```

### 测试并生成UMAP可视化图

```bash
python main_retrieval.py \
--do_eval 1 \
--do_train 0 \
--distributed 0 \
--device cuda:0 \
--workers 8 \
--n_display 50 \
--epochs 10 \
--batch_size 64 \
--batch_size_val 64 \
--lr 5e-5 \
--coef_lr 1e-3 \
--anno_path data/MSR-VTT/anns \
--video_path ../MSRVTT/all_videos \
--datatype msrvtt \
--max_words 32 \
--max_frames 12 \
--video_framerate 1 \
--output_dir output/MTECVR_test_umap \
--center 8 \
--temp 3 \
--alpha 0.01 \
--beta 0.005 \
--use_visual_tags \
--use_textual_tags \
--model_name MTECVR \
--generate_umap \
--init_model output/new_mte_cvr2/pytorch_model.bin.5
```

**UMAP可视化说明**:
- `--generate_umap`: 启用UMAP降维可视化功能
- 生成的图片将保存在 `output_dir` 目录下
- **MTECVR模型**会生成4张图:
  - `umap_MTECVR_test_base_concepts_8.png`: 测试集基本概念图(文本+视觉)
  - `umap_MTECVR_test_all_concepts_8.png`: 测试集全部概念图(包含标签)
  - `umap_MTECVR_train_base_concepts_8.png`: 训练集基本概念图(文本+视觉)
  - `umap_MTECVR_train_all_concepts_8.png`: 训练集全部概念图(包含标签)
- **DiCoSA模型**会生成2张图:
  - `umap_DiCoSA_test_concepts_8.png`: 测试集概念图
  - `umap_DiCoSA_train_concepts_8.png`: 训练集概念图

### 评估指标

系统会输出以下检索指标：

#### Text-to-Video检索 (T2V)
- **R@1**: Recall@1 (前1个结果的召回率)
- **R@5**: Recall@5 (前5个结果的召回率)  
- **R@10**: Recall@10 (前10个结果的召回率)
- **MedR**: 中位数排名
- **MeanR**: 平均排名

#### Video-to-Text检索 (V2T)
- 相同的指标，但方向相反

## 输出文件说明

### 训练输出
```
output/
├── pytorch_model.bin.{epoch}     # 模型检查点
├── training.log                  # 训练日志
└── eval_results.json            # 评估结果
```

### 标签文件格式

#### 文本标签文件
```json
[
  {
    "video_id": "video0",
    "text_tags": ["music", "performance", "indoor", "person"]
  },
  ...
]
```

#### 视频标签文件
```json
[
  {
    "video_id": "video0", 
    "video_tags": ["outdoor", "sports", "action", "people"]
  },
  ...
]
```

## 项目结构

```
MTE-CVR/
├── main_retrieval.py                    # 主训练和评估脚本
├── msrvtt_text_tag_extract.py          # MSR-VTT文本标签提取
├── msrvtt_video_tag_extract.py         # MSR-VTT视频标签提取
├── activitynet_tag_extraction.py       # ActivityNet文本标签提取
├── activitynet_video_tag_extractor.py  # ActivityNet视频标签提取
└── tvr/                                 # 核心模块
    ├── models/                          # 模型定义
    │   ├── mte_cvr.py                   # MTECVR模型
    │   ├── modeling.py                 # DiCoSA基础模型
    │   ├── module_clip.py              # CLIP模块
    │   ├── tag_loader.py               # 标签加载器
    │   └── ...
    ├── dataloaders/                     # 数据加载器
    │   ├── dataloader_msrvtt_retrieval.py
    │   ├── dataloader_activitynet_retrieval.py
    │   └── ...
    └── utils/                           # 工具函数
        ├── metrics.py                   # 评估指标
        └── ...
```
