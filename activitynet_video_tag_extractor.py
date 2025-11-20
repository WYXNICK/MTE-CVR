import torch
import json
import re
from tqdm import tqdm
import nltk
from nltk.corpus import stopwords
import logging
import sys
import os
from VideoLLaMA2.videollama2 import model_init, mm_infer
from VideoLLaMA2.videollama2.utils import disable_torch_init

class ActivityNetVideoTagExtractor:
    def __init__(self):
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(message)s',
            handlers=[
                # logging.FileHandler('activitynet_video_tag_extraction.log'),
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
        """
        严格按照论文的清理规则:
        1. 移除标点
        2. 移除停用词
        3. 移除包含动词和名词的标签(避免完整句子)
        4. 移除超过3个词的标签
        """
        cleaned = []
        stop_words = set(stopwords.words('english'))
        
        for tag in tags:
            # 1. 移除标点和转换为小写
            tag = re.sub(r'[^\w\s]', '', tag).strip().lower()
            
            # 2. 移除停用词
            words = [w for w in tag.split() if w not in stop_words]
            
            # 3&4. 检查词数和词性
            if len(words) <= 3:  # 首先检查长度
                tag = ' '.join(words)
                if tag:  # 确保tag不为空
                    pos_tags = nltk.pos_tag(words)
                    
                    # 检查是否同时包含动词和名词
                    has_verb = any(pos[1].startswith('VB') for pos in pos_tags)
                    has_noun = any(pos[1].startswith('NN') for pos in pos_tags)
                    
                    # 只有当标签不同时包含动词和名词时才保留
                    if not (has_verb and has_noun):
                        cleaned.append(tag)
        
        # 移除重复标签
        return list(set(cleaned))

    def extract_video_tags(self, video_path):
        prompt = """A general tag is a single concept or theme, expressed in one or two words, that captures a fundamental aspect of an action or scene. Tags should be simple nouns or descriptive words, not complete phrases or actions.

For example:
Good tags: 'music', 'outdoor', 'friendship', 'urban', 'night scene', 'slow motion'
Bad tags: 'playing music', 'walking outside', 'friends meeting', 'city life'

What are the top 10 general tags for this video? Provide them in a bullet list format, with each tag being either a single word or two-word combination (but not a verb-noun pair). Use asterisks (*) to separate tags.

Example format:
* Music * Outdoor * Friendship * Urban * Night * Motion

Remember:
- Use only 1-2 words per tag
- Avoid verb-noun combinations
- Keep tags conceptual and descriptive
- No complete actions or sentences."""
        
        output = mm_infer(
            self.processor['video'](video_path, num_frames=10),  # 明确指定10帧
            prompt, 
            model=self.model, 
            tokenizer=self.tokenizer, 
            do_sample=True,
            temperature=0.7,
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
        return cleaned_tags

    def process_activitynet(self, videos_dir, output_path, batch_size=4):
        """处理ActivityNet视频数据集"""
        logging.info(f"Processing ActivityNet videos from {videos_dir}")
        
        # 获取所有视频文件
        video_files = [f for f in os.listdir(videos_dir) if f.endswith(('.mp4', '.mkv'))]
        logging.info(f"Found {len(video_files)} videos")
        
        results = {}
        
        for video_file in tqdm(video_files):
            video_id = os.path.splitext(video_file)[0]  # 去除扩展名获取视频ID
            video_path = os.path.join(videos_dir, video_file)
            
            try:
                logging.info(f"Processing video: {video_id}")
                video_tags = self.extract_video_tags(video_path)
                
                # 只保存视频ID和对应的标签
                results[video_id] = video_tags
                
                logging.info(f"Extracted tags for {video_id}: {video_tags}")
                
            except Exception as e:
                logging.error(f"Error processing video {video_id}: {str(e)}")
                results[video_id] = []
                
        # 保存结果
        logging.info(f"Saving results to {output_path}")
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        return results

if __name__ == "__main__":
    extractor = ActivityNetVideoTagExtractor()
    extractor.process_activitynet(
        videos_dir="./activitynet/Activity_Videos",  # 请替换为你的视频目录路径
        output_path="activitynet_video_tags.json"
    ) 