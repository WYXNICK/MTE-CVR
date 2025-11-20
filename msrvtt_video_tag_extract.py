import torch
import json
import re
from tqdm import tqdm
import nltk
from nltk.corpus import stopwords
import logging
import sys
import os
import time
from datetime import datetime
from VideoLLaMA2.videollama2 import model_init, mm_infer
from VideoLLaMA2.videollama2.utils import disable_torch_init

class MSRVTTVideoTagExtractor:
    def __init__(self):
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(message)s',
            handlers=[
                logging.FileHandler('msrvtt_video_tag_extraction.log'),
                logging.StreamHandler(sys.stdout)
            ]
        )
        
        # 初始化NLTK
        self._init_nltk()
        
        # 初始化VideoLLaMA2
        logging.info("Loading VideoLLaMA2 model...")
        try:
            disable_torch_init()
            model_path = './VideoLLaMA2-7B'
            
            # 初始化模型时指定帧数为10
            self.model, self.processor, self.tokenizer = model_init(
                model_path,
                num_frames=10  # 设置为10帧
            )
            logging.info("VideoLLaMA2 model loaded successfully")
        except Exception as e:
            logging.error(f"Error loading VideoLLaMA2: {str(e)}")
            raise

    def _init_nltk(self):
        nltk_data_dir = os.path.expanduser('~/nltk_data')
        os.makedirs(nltk_data_dir, exist_ok=True)
        nltk.data.path.append(nltk_data_dir)
        
        try:
            stopwords.words('english')
        except LookupError:
            nltk.download('stopwords', quiet=True)
        try:
            nltk.pos_tag(['test'])
        except LookupError:
            nltk.download('averaged_perceptron_tagger', quiet=True)

    def clean_tags(self, tags):
        """清理标签,偏向保留单个词的标签"""
        cleaned = []
        stop_words = set(stopwords.words('english'))
        
        for tag in tags:
            # 1. 移除标点和转换为小写
            tag = re.sub(r'[^\w\s]', '', tag).strip().lower()
            
            # 2. 移除停用词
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
        
        # 移除重复标签
        return list(set(cleaned))

    def extract_video_tags(self, video_path, max_retries=3):
        """提取视频标签，包含重试机制"""
        prompt = """A general tag of an action is a fundamental and overarching idea that encapsulates the essential principles, commonalities, or recurrent patterns within a specific behavior or activity, providing a higher-level understanding of the underlying themes and purpose associated with that action. What are the top 10 general tags that capture the fundamental idea of this action? Give me a bullet list as output where each point is a general tag. Prefer single words when possible, and do not give any explanation or additional text."""
        
        video_id = os.path.splitext(os.path.basename(video_path))[0]
        
        # 尝试提取标签，最多重试max_retries次
        for retry in range(max_retries):
            try:
                temperature = 0.7 + (retry * 0.1)  # 每次重试增加温度
                
                # 预处理视频
                processed_video = self.processor['video'](video_path, num_frames=10)
                
                # 执行推理
                output = mm_infer(
                    processed_video,
                    prompt, 
                    model=self.model, 
                    tokenizer=self.tokenizer, 
                    do_sample=True,
                    temperature=temperature,
                    modal='video',
                    max_new_tokens=64
                )
                
                # 解析标签
                lines = [line.strip() for line in output.split('\n') if line.strip()]
                tags = []
                
                for line in lines:
                    # 检查是否使用*分隔
                    if '*' in line:
                        # 按*分割
                        line_tags = [tag.strip() for tag in line.split('*') if tag.strip()]
                        tags.extend(line_tags)
                    # 检查是否使用列表格式（如1. tag, 2. tag等）
                    elif re.match(r'^\d+[\.\)]', line):
                        tag = re.sub(r'^\d+[\.\)]', '', line).strip()
                        if tag:
                            tags.append(tag)
                    # 检查是否使用-或•作为列表标记
                    elif line.startswith('-') or line.startswith('•'):
                        tag = line[1:].strip()
                        if tag:
                            tags.append(tag)
                    # 如果没有明确的分隔符，可能是单个标签
                    else:
                        tags.append(line)
                        
                cleaned_tags = self.clean_tags(tags)
                
                # 如果获取到了标签，则返回结果
                if cleaned_tags:
                    return cleaned_tags
                
                logging.warning(f"No valid tags extracted for {video_id} (retry {retry+1}/{max_retries})")
                
            except Exception as e:
                logging.error(f"Error extracting tags for {video_id} (retry {retry+1}/{max_retries}): {str(e)}")
        
        # 如果所有重试都失败，返回空列表
        return []

    def process_msrvtt(self, videos_dir, output_path, max_retries=3):
        """顺序处理MSRVTT视频数据集，不使用批处理"""
        logging.info(f"Processing MSRVTT videos from {videos_dir}")
        
        # 获取所有视频文件
        video_files = [f for f in os.listdir(videos_dir) if f.endswith(('.mp4', '.webm'))]
        logging.info(f"Found {len(video_files)} videos")
        
        all_results = []
        
        # 使用tqdm进度条
        with tqdm(total=len(video_files), desc="处理视频") as pbar:
            # 顺序处理每个视频
            for i, video_file in enumerate(video_files):
                video_path = os.path.join(videos_dir, video_file)
                video_id = os.path.splitext(video_file)[0]
                
                start_time = time.time()
                
                try:
                    # 提取视频标签
                    video_tags = self.extract_video_tags(video_path, max_retries)
                    
                    # 记录结果
                    result = {
                        "video_id": video_id,
                        "video_tags": video_tags
                    }
                    all_results.append(result)
                    
                    # 计算处理时间
                    process_time = time.time() - start_time
                    
                    # 计算预计剩余时间
                    videos_processed = i + 1
                    videos_remaining = len(video_files) - videos_processed
                    avg_time_per_video = process_time
                    eta_seconds = videos_remaining * avg_time_per_video
                    
                    # 格式化ETA
                    eta_hours, remainder = divmod(eta_seconds, 3600)
                    eta_minutes, eta_seconds = divmod(remainder, 60)
                    eta_str = f"{int(eta_hours):02d}:{int(eta_minutes):02d}:{int(eta_seconds):02d}"
                    
                    # 更新日志
                    progress = f"{videos_processed}/{len(video_files)} [{datetime.now().strftime('%H:%M:%S')}]"
                    if video_tags:
                        logging.info(f"{progress} - Processed video {video_id}: {video_tags}")
                    else:
                        logging.warning(f"{progress} - Failed to extract tags for {video_id}")
                    
                    # 更新进度条
                    pbar.update(1)
                    pbar.set_postfix({
                        'time': f"{process_time:.2f}s",
                        'ETA': eta_str
                    })
                    
                except Exception as e:
                    logging.error(f"Error processing video {video_id}: {str(e)}")
                    # 记录失败结果
                    all_results.append({
                        "video_id": video_id,
                        "video_tags": []
                    })
                    pbar.update(1)
                
                # 定期保存中间结果
                if (i + 1) % 10 == 0:
                    logging.info(f"Saving intermediate results after processing {i+1} videos")
                    with open(f"{output_path}.part", 'w') as f:
                        json.dump(all_results, f, indent=2)
                
                # 释放CUDA缓存以防内存溢出
                torch.cuda.empty_cache()
        
        # 保存最终结果
        logging.info(f"Saving final results to {output_path}")
        with open(output_path, 'w') as f:
            json.dump(all_results, f, indent=2)
        
        return all_results

if __name__ == "__main__":
    extractor = MSRVTTVideoTagExtractor()
    extractor.process_msrvtt(
        videos_dir="/home/user2/MTE-CVR/MSRVTT/all_videos",  # MSRVTT视频目录
        output_path="msrvtt_video_tags_new.json",
        max_retries=3  # 设置最大重试次数
    )