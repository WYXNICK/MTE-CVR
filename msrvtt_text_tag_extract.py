import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import json
import re
from tqdm import tqdm
import nltk
from nltk.corpus import stopwords
import logging
import sys
from datetime import datetime
import os

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(message)s',
    handlers=[
        logging.FileHandler('msrvtt_tag_extraction.log'),
        logging.StreamHandler(sys.stdout)
    ]
)

class MSRVTTTagExtractor:
    def __init__(self):
        logging.info("Initializing MSRVTTTagExtractor...")
        
        # 创建 NLTK 数据目录
        nltk_data_dir = os.path.expanduser('~/nltk_data')
        if not os.path.exists(nltk_data_dir):
            os.makedirs(nltk_data_dir)
        
        nltk.data.path.append(nltk_data_dir)
        
        # 下载必要的nltk数据
        logging.info("Downloading NLTK data...")
        try:
            try:
                stopwords.words('english')
                logging.info("Stopwords already downloaded")
            except LookupError:
                nltk.download('stopwords', quiet=True)
            
            try:
                nltk.pos_tag(['test'])
                logging.info("Tagger already downloaded")
            except LookupError:
                nltk.download('averaged_perceptron_tagger_eng', quiet=True)
            
            logging.info("NLTK data check completed")
        except Exception as e:
            logging.error(f"Error checking/downloading NLTK data: {str(e)}")
            raise
        
        # 初始化 Llama 模型
        logging.info("Loading Llama model...")
        try:
            self.text_llm = AutoModelForCausalLM.from_pretrained(
                "./Llama-3.1-8B-Instruct",
                torch_dtype=torch.bfloat16,
                device_map={"": 0},
                local_files_only=True
            )
            logging.info("Model loaded successfully")
        except Exception as e:
            logging.error(f"Error loading model: {str(e)}")
            raise
        
        logging.info("Loading tokenizer...")
        try:
            self.text_tokenizer = AutoTokenizer.from_pretrained(
                "./Llama-3.1-8B-Instruct",
                padding_side='left'
            )
            logging.info("Tokenizer loaded successfully")
        except Exception as e:
            logging.error(f"Error loading tokenizer: {str(e)}")
            raise
        
        self.text_tokenizer.pad_token = self.text_tokenizer.eos_token
        self.text_llm.config.pad_token_id = self.text_tokenizer.eos_token_id
        
        logging.info("Initialization complete!")

    def clean_tags(self, tags):
        """清理标签,偏向保留单个词的标签"""
        cleaned = []
        stop_words = set(stopwords.words('english'))
        
        for tag in tags:
            tag = re.sub(r'[^\w\s]', '', tag).strip().lower()
            words = [w for w in tag.split() if w not in stop_words]
            
            # 优先保留单个词标签
            if len(words) == 1:
                if words[0]:
                    cleaned.append(words[0])
            # 其次考虑两个词的标签，但仅当它们符合特定条件
            elif len(words) == 2:
                tag = ' '.join(words)
                if tag:
                    pos_tags = nltk.pos_tag(words)
                    # 只保留名词+名词或形容词+名词组合
                    if ((pos_tags[0][1].startswith('NN') and pos_tags[1][1].startswith('NN')) or
                        (pos_tags[0][1].startswith('JJ') and pos_tags[1][1].startswith('NN'))):
                        cleaned.append(tag)
                    else:
                        # 如果不符合组合条件，只保留名词
                        for word, pos in pos_tags:
                            if pos.startswith('NN'):
                                cleaned.append(word)
            # 对于三个词的标签，直接提取其中的名词
            elif len(words) == 3:
                pos_tags = nltk.pos_tag(words)
                for word, pos in pos_tags:
                    if pos.startswith('NN'):
                        cleaned.append(word)
        
        return list(set(cleaned))

    def extract_text_tags(self, videos_data, batch_size=40, max_retries=3):
        """提取文本标签,带有真正的批处理机制"""
        logging.info(f"Starting to process {len(videos_data)} videos with batch_size={batch_size}")
        all_tags = []
        
        # 将视频ID和句子组织成批次
        for i in tqdm(range(0, len(videos_data), batch_size)):
            batch_videos = videos_data[i:i + batch_size]
            batch_size_actual = len(batch_videos)
            
            # 准备批量输入
            video_ids = []
            batch_messages = []
            
            for video in batch_videos:
                video_id = video["video_id"]
                video_ids.append(video_id)
                sentences = [caption for caption in video.get("captions", [])]
                sentences_list = "\n".join([f"{idx+1}) {sent}" for idx, sent in enumerate(sentences)])
                
                messages = [
                    {"role": "system", "content": "A chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the user's questions."},
                    {"role": "user", "content": "You are a conversational AI agent. You typically extract general tags of an action."},
                    {"role": "assistant", "content": "I understand. I'll help extract general tags from actions."},
                    {"role": "user", "content": f"""A general tag of an action is a fundamental and overarching idea that encapsulates the essential principles, commonalities, or recurrent patterns within a specific behavior or activity, providing a higher-level understanding of the underlying themes and purpose associated with that action.

Given the following actions:
{sentences_list}

What are the top 10 general tags that capture the fundamental idea of these actions? Give me a bullet list as output where each point is a general tag. Prefer single words when possible, and do not give any explanation or additional text."""}
                ]
                
                batch_messages.append(messages)
            
            # 批量处理成功标志
            success_flags = [False] * batch_size_actual
            batch_results = []
            video_tags_list = [[] for _ in range(batch_size_actual)]
            
            # 添加批量重试逻辑
            for retry in range(max_retries):
                # 只重试未成功的视频
                retry_indices = [idx for idx, flag in enumerate(success_flags) if not flag]
                if not retry_indices:
                    break
                    
                try:
                    # 准备当前批次需要重试的输入
                    retry_messages = [batch_messages[idx] for idx in retry_indices]
                    current_batch_size = len(retry_indices)
                    
                    # 对每个视频单独处理，但批量送入模型
                    all_outputs = []
                    
                    # 每次处理mini_batch个视频，避免OOM
                    mini_batch = 40 # 可以根据GPU显存调整
                    for mb_idx in range(0, current_batch_size, mini_batch):
                        mb_end = min(mb_idx + mini_batch, current_batch_size)
                        mb_messages = retry_messages[mb_idx:mb_end]
                        
                        # 准备输入
                        inputs_list = []
                        for msg in mb_messages:
                            input_ids = self.text_tokenizer.apply_chat_template(
                                [msg],
                                add_generation_prompt=True,
                                return_tensors="pt"
                            )
                            inputs_list.append(input_ids)
                        
                        # 将输入填充到相同长度以便批处理
                        max_length = max(input_ids.shape[1] for input_ids in inputs_list)
                        padded_inputs = []
                        
                        for input_ids in inputs_list:
                            # 计算需要填充的长度
                            pad_length = max_length - input_ids.shape[1]
                            if pad_length > 0:
                                # 创建填充张量
                                padding = torch.full((1, pad_length), self.text_tokenizer.pad_token_id, 
                                                    dtype=input_ids.dtype, device=input_ids.device)
                                # 连接填充和原始输入（左侧填充）
                                padded_input = torch.cat([padding, input_ids], dim=1)
                            else:
                                padded_input = input_ids
                            padded_inputs.append(padded_input)
                        
                        # 合并成一个批次
                        batched_inputs = torch.cat(padded_inputs, dim=0).to(self.text_llm.device)
                        attention_mask = torch.ones_like(batched_inputs)
                        
                        # 创建注意力掩码，将填充标记设为0（现在是左侧填充）
                        for idx, input_ids in enumerate(inputs_list):
                            if idx < len(padded_inputs):  # 安全检查
                                orig_len = input_ids.shape[1]
                                pad_len = max_length - orig_len
                                if pad_len > 0:
                                    attention_mask[idx, :pad_len] = 0
                        
                        with torch.inference_mode(), torch.cuda.amp.autocast():
                            outputs = self.text_llm.generate(
                                batched_inputs,
                                max_new_tokens=64,
                                do_sample=True,
                                temperature=0.7 + (retry * 0.1),  # 每次重试增加温度
                                pad_token_id=self.text_tokenizer.pad_token_id,
                                num_beams=1,
                                attention_mask=attention_mask,
                            )
                        
                        all_outputs.extend(self.text_tokenizer.batch_decode(outputs, skip_special_tokens=True))
                    
                    # 处理每个视频的响应
                    for batch_idx, orig_idx in enumerate(retry_indices):
                        response = all_outputs[batch_idx]
                        
                        lines = [line.strip() for line in response.split('\n') if line.strip()]
                        tags = []
                        for line in lines:
                            if line.startswith('-') or line.startswith('•') or line.startswith('*'):
                                tags.append(line.lstrip('*- •').strip())
                            elif re.match(r'^\d+[.)]', line):  # 使用正则匹配任意位数的数字
                                tags.append(re.sub(r'^\d+[.)]', '', line).strip())
                            elif line[0].isdigit() and line[1] in ['.', ')']:
                                tags.append(line[2:].strip())
                        
                        cleaned_tags = self.clean_tags(tags)
                        
                        # 如果标签数量不为0则成功
                        if cleaned_tags:
                            video_tags_list[orig_idx] = cleaned_tags
                            success_flags[orig_idx] = True
                            progress = f"{i+orig_idx+1}/{len(videos_data)} [{datetime.now().strftime('%H:%M:%S')}]"
                            logging.info(f"100%|{'='*50}| {progress} - Processed video {video_ids[orig_idx]}: {cleaned_tags} (尝试 {retry+1}/{max_retries})")
                        else:
                            logging.info(f"视频 {video_ids[orig_idx]} 生成的标签为空，将在下次重试 ({retry+1}/{max_retries})")
                    
                except Exception as e:
                    logging.error(f"批处理错误 (尝试 {retry+1}/{max_retries}): {str(e)}")
                    import traceback
                    logging.error(traceback.format_exc())
            
            # 为所有视频准备结果
            for idx in range(batch_size_actual):
                if not success_flags[idx]:
                    logging.warning(f"视频 {video_ids[idx]} 在 {max_retries} 次尝试后仍未成功生成标签，返回空列表")
                
                # 添加结果
                batch_results.append({
                    "video_id": video_ids[idx],
                    "text_tags": video_tags_list[idx]
                })
            
            # 将批次结果添加到总结果
            all_tags.extend(batch_results)
        
        return all_tags

    def process_msrvtt(self, json_path, output_path):
        """处理MSRVTT数据集"""
        logging.info(f"Loading MSRVTT data from {json_path}")
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        # 从MSRVTT数据集中提取视频和对应的描述
        videos_data = []
        video_captions = {}
        
        # 首先收集所有视频的标题
        for video in data.get("videos", []):
            video_id = video.get("video_id")
            if video_id:
                video_captions[video_id] = []
        
        # 然后收集所有视频的描述
        for sentence in data.get("sentences", []):
            video_id = sentence.get("video_id")
            caption = sentence.get("caption")
            if video_id and caption and video_id in video_captions:
                video_captions[video_id].append(caption)
        
        # 将数据组织成所需的格式
        for video_id, captions in video_captions.items():
            if captions:  # 只处理有描述的视频
                videos_data.append({
                    "video_id": video_id,
                    "captions": captions
                })
        
        logging.info(f"Found {len(videos_data)} videos with captions")
        
        # 处理MSRVTT数据集
        logging.info("Processing MSRVTT dataset...")
        msrvtt_tags = self.extract_text_tags(videos_data, max_retries=3)
        
        # 保存结果，格式为[{"video_id": "...", "text_tags": [...]}, ...]
        logging.info(f"Saving results to {output_path}")
        with open(output_path, 'w') as f:
            json.dump(msrvtt_tags, f, indent=2)

if __name__ == "__main__":
    extractor = MSRVTTTagExtractor()
    extractor.process_msrvtt(
        json_path="/home/user2/MTE-CVR/MSRVTT/videodatainfo.json",
        output_path="msrvtt_text_tags_new.json"
    )