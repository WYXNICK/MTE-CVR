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
        logging.FileHandler('activitynet_tag_extraction.log'),
        logging.StreamHandler(sys.stdout)
    ]
)

class ActivityNetTagExtractor:
    def __init__(self):
        logging.info("Initializing ActivityNetTagExtractor...")
        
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
        """清理标签,与原始代码相同"""
        cleaned = []
        stop_words = set(stopwords.words('english'))
        
        for tag in tags:
            tag = re.sub(r'[^\w\s]', '', tag).strip().lower()
            words = [w for w in tag.split() if w not in stop_words]
            
            if len(words) <= 3:
                tag = ' '.join(words)
                if tag:
                    pos_tags = nltk.pos_tag(words)
                    has_verb = any(pos[1].startswith('VB') for pos in pos_tags)
                    has_noun = any(pos[1].startswith('NN') for pos in pos_tags)
                    
                    if not (has_verb and has_noun):
                        cleaned.append(tag)
        
        return list(set(cleaned))

    def extract_text_tags(self, video_data, batch_size=8):
        """提取文本标签"""
        logging.info(f"Starting to process {len(video_data)} videos with batch_size={batch_size}")
        all_tags = {}
        
        # 将视频ID和句子组织成批次
        video_ids = list(video_data.keys())
        
        for i in tqdm(range(0, len(video_ids), batch_size)):
            batch_video_ids = video_ids[i:i + batch_size]
            batch_messages = []
            
            for video_id in batch_video_ids:
                # 获取该视频的所有句子
                sentences = video_data[video_id]["sentences"]
                sentences_list = "\n".join([f"{idx+1}) {sent}" for idx, sent in enumerate(sentences)])
                
                messages = [
                    {"role": "system", "content": "A chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the user's questions."},
                    {"role": "user", "content": "You are a conversational AI agent. You typically extract general tags of an action."},
                    {"role": "assistant", "content": "I understand. I'll help extract general tags from actions."},
                    {"role": "user", "content": f"""A general tag of an action is a fundamental and overarching idea that encapsulates the essential principles, commonalities, or recurrent patterns within a specific behavior or activity, providing a higher-level understanding of the underlying themes and purpose associated with that action.

Given the following actions:
{sentences_list}

What are the top 10 general tags that capture the fundamental idea of these actions? Give me a bullet list as output where each point is a general tag, and use one or two significant words per tag and do not give any explanation."""}
                ]
                batch_messages.append(messages)

            try:
                inputs = self.text_tokenizer.apply_chat_template(
                    batch_messages,
                    add_generation_prompt=True,
                    return_tensors="pt",
                    padding=True,
                    truncation=True
                ).to(self.text_llm.device)
                
                attention_mask = torch.ones_like(inputs)
                
                with torch.inference_mode(), torch.cuda.amp.autocast():
                    outputs = self.text_llm.generate(
                        inputs,
                        max_new_tokens=64,
                        do_sample=True,
                        temperature=0.7,
                        pad_token_id=self.text_tokenizer.pad_token_id,
                        num_beams=1,
                        attention_mask=attention_mask,
                    )
                
                responses = self.text_tokenizer.batch_decode(outputs, skip_special_tokens=True)
                
                for idx, (response, video_id) in enumerate(zip(responses, batch_video_ids)):
                    lines = [line.strip() for line in response.split('\n') if line.strip()]
                    tags = []
                    for line in lines:
                        if line.startswith('-') or line.startswith('•') or line.startswith('*'):
                            tags.append(line.lstrip('*- •').strip())
                        elif line[0].isdigit() and line[1] in ['.', ')']:
                            tags.append(line[2:].strip())
                    cleaned_tags = self.clean_tags(tags)
                    
                    progress = f"{i+idx+1}/{len(video_ids)} [{datetime.now().strftime('%H:%M:%S')}]"
                    logging.info(f"100%|{'='*50}| {progress} - Processed video {video_id}: {cleaned_tags}")
                    
                    all_tags[video_id] = cleaned_tags
                    
            except Exception as e:
                logging.error(f"Error processing batch {i}: {str(e)}")
                for video_id in batch_video_ids:
                    all_tags[video_id] = []
                    
        return all_tags

    def process_activitynet(self, train_json_path, val_json_path, output_path):
        """处理ActivityNet数据集"""
        logging.info(f"Loading training data from {train_json_path}")
        with open(train_json_path, 'r') as f:
            train_data = json.load(f)
            
        logging.info(f"Loading validation data from {val_json_path}")
        with open(val_json_path, 'r') as f:
            val_data = json.load(f)
        
        # 处理训练集
        logging.info("Processing training set...")
        train_tags = self.extract_text_tags(train_data)
        
        # 处理验证集
        logging.info("Processing validation set...")
        val_tags = self.extract_text_tags(val_data)
        
        # 组织结果
        results = {
            'train': {
                video_id: {
                    'sentences': train_data[video_id]['sentences'],
                    'timestamps': train_data[video_id]['timestamps'],
                    'duration': train_data[video_id]['duration'],
                    'text_tags': train_tags[video_id]
                }
                for video_id in train_data
            },
            'val': {
                video_id: {
                    'sentences': val_data[video_id]['sentences'],
                    'timestamps': val_data[video_id]['timestamps'],
                    'duration': val_data[video_id]['duration'],
                    'text_tags': val_tags[video_id]
                }
                for video_id in val_data
            }
        }
        
        logging.info(f"Saving results to {output_path}")
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)

if __name__ == "__main__":
    extractor = ActivityNetTagExtractor()
    extractor.process_activitynet(
        train_json_path="./activitynet/train.json",
        val_json_path="./activitynet/val_1.json",
        output_path="activitynet_text_tags.json"
    )