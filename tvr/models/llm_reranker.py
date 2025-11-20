import torch
import numpy as np
import logging
import sys
import os
import re
import time
import gc
from tqdm import tqdm
sys.path.append('/home/user2/MTE-CVR')
from VideoLLaMA2.videollama2 import model_init, mm_infer
from VideoLLaMA2.videollama2.utils import disable_torch_init
from transformers import AutoModelForCausalLM, AutoTokenizer

class VideoLLaMAReranker:
    def __init__(self, top_k=5, batch_size=5, max_words=50):
        """
        初始化VideoLLaMA重排序器
        
        Args:
            top_k: 对前k个检索结果进行重排序
            batch_size: 批处理大小，每批处理的视频数量
            max_words: 视频描述的最大词数
        """
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(message)s',
            handlers=[
                logging.FileHandler('reranking.log'),
                logging.StreamHandler(sys.stdout)
            ]
        )
        self.logger = logging.getLogger("VideoLLaMAReranker")
        
        # 初始化VideoLLaMA2
        self.logger.info("加载VideoLLaMA2模型...")
        try:
            disable_torch_init()
            model_path = '/home/user2/MTE-CVR/VideoLLaMA2-7B'
            
            self.video_model, self.processor, self.video_tokenizer = model_init(
                model_path,
                num_frames=8  # 明确指定8帧
            )
            self.logger.info("VideoLLaMA2模型加载成功")
        except Exception as e:
            self.logger.error(f"加载VideoLLaMA2出错: {str(e)}")
            raise
        
        # 初始化 Llama3.1 模型
        self.logger.info("加载Llama3.1模型...")
        try:
            self.text_llm = AutoModelForCausalLM.from_pretrained(
                "/home/user2/MTE-CVR/Llama-3.1-8B-Instruct",
                torch_dtype=torch.bfloat16,
                device_map={"": 0},
                local_files_only=True
            )
            self.logger.info("Llama3.1模型加载成功")
        except Exception as e:
            self.logger.error(f"加载Llama3.1模型出错: {str(e)}")
            raise
        
        self.logger.info("加载Llama3.1分词器...")
        try:
            self.text_tokenizer = AutoTokenizer.from_pretrained(
                "/home/user2/MTE-CVR/Llama-3.1-8B-Instruct",
                padding_side='left'
            )
            self.logger.info("Llama3.1分词器加载成功")
        except Exception as e:
            self.logger.error(f"加载Llama3.1分词器出错: {str(e)}")
            raise
        
        self.text_tokenizer.pad_token = self.text_tokenizer.eos_token
        self.text_llm.config.pad_token_id = self.text_tokenizer.eos_token_id
            
        self.top_k = top_k
        self.batch_size = min(batch_size, 5)  # 最大批处理大小为5
        self.max_words = max_words
        self.logger.info(f"初始化完成: top_k={top_k}, batch_size={self.batch_size}, max_words={max_words}")

    def generate_video_descriptions(self, video_paths):
        """
        使用VideoLLaMA2批量生成视频描述
        
        Args:
            video_paths: 视频路径列表
            
        Returns:
            视频描述字典 {视频路径: 描述文本}
        """
        if not video_paths:
            return {}
        
        start_time = time.time()
        self.logger.info(f"开始生成{len(video_paths)}个视频的描述...")
        
        descriptions = {}
        
        # 将视频分成批次
        batches = [video_paths[i:i+self.batch_size] for i in range(0, len(video_paths), self.batch_size)]
        self.logger.info(f"视频被分为{len(batches)}个批次，每批最多{self.batch_size}个视频")
        
        # 处理每个批次
        for batch_idx, batch_videos in enumerate(batches):
            self.logger.info(f"处理批次{batch_idx+1}/{len(batches)}, 包含{len(batch_videos)}个视频")
            
            # 处理批次中的每个视频
            for video_path in batch_videos:
                if not os.path.exists(video_path):
                    self.logger.warning(f"视频文件不存在: {video_path}")
                    descriptions[video_path] = "视频文件不存在"
                    continue
                
                try:
                    video_name = os.path.basename(video_path)
                    
                    # 生成视频描述的提示
                    description_prompt = f"""Please provide a detailed description of this video, including the scene, people, actions, and main events.
Focus on being comprehensive and specific, limited to {self.max_words} words maximum.
Your description should be objective and accurate, highlighting only what is actually present in the video.
Include:
- Main subjects and their actions
- Setting and environment details
- Any notable objects or elements
- Temporal progression of events
- Visual characteristics (lighting, camera angles, etc.)
Do NOT include speculation or content not directly observable in the video."""
                    
                    # 处理视频帧并生成描述
                    video_frames = self.processor['video'](video_path, num_frames=8)
                    
                    description = mm_infer(
                        video_frames,
                        description_prompt,
                        model=self.video_model,
                        tokenizer=self.video_tokenizer,
                        do_sample=False,
                        temperature=0.2,
                        modal='video',
                        max_new_tokens=self.max_words * 2  # 确保有足够的token生成描述
                    )
                    
                    # 清理描述文本，去除提示词可能带来的影响
                    description = re.sub(r'^.*?描述[:：]', '', description, flags=re.DOTALL).strip()
                    description = re.sub(r'\n+', ' ', description).strip()
                    
                    # 保存描述
                    descriptions[video_path] = description
                    
                    # 记录日志
                    desc_preview = description[:50] + "..." if len(description) > 50 else description
                    self.logger.info(f"已生成视频描述 ({video_name}): {description}")
                    
                    # 清理显存
                    torch.cuda.empty_cache()
                    
                except Exception as e:
                    self.logger.error(f"处理视频时出错 ({video_path}): {str(e)}")
                    descriptions[video_path] = f"处理错误: {str(e)}"
        
        total_time = time.time() - start_time
        self.logger.info(f"所有视频描述生成完成，总耗时: {total_time:.2f}秒")
        
        # 强制进行垃圾回收和清理显存
        gc.collect()
        torch.cuda.empty_cache()
        
        return descriptions

    def rank_with_llama(self, query, video_descriptions):
        """
        使用Llama3.1对视频描述进行重排序
        
        Args:
            query: 查询文本
            video_descriptions: 视频描述字典 {视频路径: 描述文本}
            
        Returns:
            排序后的(视频路径, 得分)列表
        """
        if not video_descriptions:
            return []
        
        self.logger.info(f"使用Llama3.1对{len(video_descriptions)}个视频进行重排序")
        
        # 清理显存
        torch.cuda.empty_cache()
        
        # 截断过长的描述文本
        max_desc_length = 150  # 每个描述最大字符数
        truncated_descriptions = {}
        for path, desc in video_descriptions.items():
            if len(desc) > max_desc_length:
                truncated_descriptions[path] = desc[:max_desc_length] + "..."
            else:
                truncated_descriptions[path] = desc
        
        # 构建批次消息
        messages = [
            {"role": "system", "content": "You are a text similarity expert specialized in determining relevance between queries and video descriptions."},
            {"role": "user", "content": f"""I have a query and {len(truncated_descriptions)} video descriptions.
Query: "{query}"

Below are the video descriptions:
"""}
        ]
        
        # 添加视频描述
        for i, (video_path, desc) in enumerate(truncated_descriptions.items(), 1):
            messages[1]["content"] += f"\nVideo {i}: {desc}\n"
        
        # 添加评分指令
        messages[1]["content"] += f"""
Rate each video's relevance to the query according to these criteria:
1. Score range: 0-100
2. 0 = completely irrelevant, 100 = perfect match
3. Base your rating on semantic relevance, not just keyword matching
4. Consider whether the video content satisfies the query's intent and requirements
5. Be consistent in your scoring across all videos

Return ONLY the scores in this exact format:
Video 1 score: [number]
Video 2 score: [number]
...
Video N score: [number]

Do NOT provide any explanation or additional text."""
        
        try:
            # 使用Llama3.1进行评估
            self.logger.info("准备进行Llama3.1模型推理...")
            
            # 设置更低的内存使用
            with torch.no_grad():
                # 应用聊天模板
                inputs = self.text_tokenizer.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    return_tensors="pt"
                ).to(self.text_llm.device)
                
                # 创建attention mask
                attention_mask = torch.ones_like(inputs).to(self.text_llm.device)
                
                # 分批生成以减少内存压力
                self.logger.info(f"输入token长度: {inputs.shape[1]}")
                
                # 使用精度更低的推理
                with torch.inference_mode(), torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                    outputs = self.text_llm.generate(
                        inputs,
                        max_new_tokens=128,  # 减少生成的token数
                        do_sample=False,  # 关闭采样以减少内存使用
                        temperature=0.1,  # 降低温度
                        pad_token_id=self.text_tokenizer.pad_token_id,
                        attention_mask=attention_mask
                    )
            
            # 解码输出
            response = self.text_tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # 提取评分
            scores = []
            video_paths = list(video_descriptions.keys())
            
            # 使用正则表达式匹配评分
            score_pattern = r'Video\s*(\d+)\s*score[:：]\s*(\d+)'
            matches = re.findall(score_pattern, response)
            
            # 处理匹配结果
            if matches:
                for video_idx_str, score_str in matches:
                    try:
                        video_idx = int(video_idx_str) - 1  # 转为0-based索引
                        if 0 <= video_idx < len(video_paths):
                            score = float(score_str)
                            score = max(0, min(100, score)) / 100.0  # 归一化到0-1
                            scores.append((video_paths[video_idx], score))
                    except ValueError:
                        continue
            
            # 确保所有视频都有得分
            if len(scores) < len(video_paths):
                self.logger.warning("部分视频未提取到得分，尝试备用方法解析")
                lines = [line.strip() for line in response.split('\n') if line.strip()]
                
                # 寻找得分行
                for i, line in enumerate(lines):
                    if i < len(video_paths) and re.search(r'\d+', line):
                        score_match = re.search(r'[:：]\s*(\d+)', line)
                        if score_match:
                            score = float(score_match.group(1))
                            score = max(0, min(100, score)) / 100.0  # 归一化到0-1
                            scores.append((video_paths[i], score))
            
            # 按得分降序排序
            scores.sort(key=lambda x: x[1], reverse=True)
            
            # 清理显存
            torch.cuda.empty_cache()
            
            return scores
            
        except Exception as e:
            self.logger.error(f"使用Llama3.1重排序时出错: {str(e)}")
            # 清理显存
            torch.cuda.empty_cache()
            
            # 根据查询和视频描述进行简单的关键词匹配
            self.logger.info("使用备用方法：关键词匹配进行排序")
            query_words = set(query.lower().split())
            
            backup_scores = []
            for path, desc in video_descriptions.items():
                # 计算查询词在描述中出现的次数
                desc_words = desc.lower().split()
                matches = sum(1 for word in query_words if word in desc_words)
                score = min(matches / max(1, len(query_words)) * 0.8, 0.8)  # 最高分0.8
                
                # 检查是否有精确匹配
                if query.lower() in desc.lower():
                    score = 0.9  # 精确匹配得分0.9
                
                backup_scores.append((path, score))
            
            # 排序
            backup_scores.sort(key=lambda x: x[1], reverse=True)
            return backup_scores

    def rerank_results(self, sim_matrix, text_queries, video_paths):
        """
        两阶段重排序：先用VideoLLaMA2生成描述，再用Llama3.1进行重排序
        
        Args:
            sim_matrix: 原始相似度矩阵 [查询数, 视频数]
            text_queries: 查询文本列表
            video_paths: 视频路径列表
            
        Returns:
            重排序后的相似度矩阵
        """
        # 确保输入有效
        if not isinstance(sim_matrix, np.ndarray):
            sim_matrix = np.array(sim_matrix)
        
        if len(text_queries) != sim_matrix.shape[0]:
            self.logger.error(f"查询数量 ({len(text_queries)}) 与相似度矩阵行数 ({sim_matrix.shape[0]}) 不匹配")
            return sim_matrix
            
        if len(video_paths) != sim_matrix.shape[1]:
            self.logger.error(f"视频路径数量 ({len(video_paths)}) 与相似度矩阵列数 ({sim_matrix.shape[1]}) 不匹配")
            return sim_matrix
        
        self.logger.info(f"对{len(text_queries)}个查询的前{self.top_k}个结果进行两阶段重排序")
        
        # 创建相似度矩阵的副本进行修改
        reranked_matrix = sim_matrix.copy()
        
        # 对每个查询进行处理
        for i, query in enumerate(tqdm(text_queries, desc="重排序查询")):
            # 找出前top_k个结果
            top_indices = np.argsort(-sim_matrix[i])[:self.top_k]
            
            # 获取对应的视频路径
            top_videos = [video_paths[idx] for idx in top_indices]
            
            # 阶段1: 生成视频描述
            video_descriptions = self.generate_video_descriptions(top_videos)
            
            # 阶段2: 使用Llama3.1对描述进行排序
            ranked_results = self.rank_with_llama(query, video_descriptions)
            
            # 更新相似度矩阵
            for video_path, score in ranked_results:
                # 找到对应的索引
                if video_path in top_videos:
                    orig_idx = video_paths.index(video_path)
                    reranked_matrix[i][orig_idx] = score
            
            self.logger.info(f"已处理查询 {i+1}/{len(text_queries)}")
            
            # 记录重排序结果
            self.logger.info(f"查询 '{query}' 的重排序结果:")
            for j, (video_path, score) in enumerate(ranked_results):
                video_name = os.path.basename(video_path)
                self.logger.info(f"  {j+1}. {video_name}: {score*100:.1f}/100")
                
        self.logger.info("两阶段重排序完成")
        return reranked_matrix

if __name__ == "__main__":
    # 初始化VideoLLaMA重排序器
    reranker = VideoLLaMAReranker(top_k=5, batch_size=5, max_words=50)
    
    # 测试数据
    test_query = "a man is driving a car"
    
    # 构建视频路径
    base_path = "/home/user2/MTE-CVR/MSRVTT/all_videos"
    test_videos = [f"{base_path}/video{i}.mp4" for i in range(5)]
    
    print(f"查询: '{test_query}'")
    print(f"视频: {[os.path.basename(v) for v in test_videos]}")
    print("\n开始两阶段重排序...")
    
    # 阶段1: 生成视频描述
    print("\n第一阶段: 生成视频描述")
    start_time = time.time()
    video_descriptions = reranker.generate_video_descriptions(test_videos)
    stage1_time = time.time() - start_time
    
    print(f"\n视频描述生成完成，耗时: {stage1_time:.2f}秒")
    for i, (video, desc) in enumerate(video_descriptions.items()):
        print(f"\n视频 {i+1} ({os.path.basename(video)}):")
        print(f"描述: {desc[:150]}..." if len(desc) > 150 else f"描述: {desc}")
    
    # 清理VideoLLaMA2显存
    print("\n清理第一阶段显存...")
    torch.cuda.empty_cache()
    gc.collect()
    
    # 阶段2: 用Llama3.1重排序
    print("\n\n第二阶段: 使用Llama3.1重排序")
    start_time = time.time()
    ranked_results = reranker.rank_with_llama(test_query, video_descriptions)
    stage2_time = time.time() - start_time
    
    print(f"\n重排序完成，耗时: {stage2_time:.2f}秒")
    print("\n================== 最终排序结果 ==================")
    for i, (video, score) in enumerate(ranked_results):
        print(f"第 {i+1} 名: {os.path.basename(video)} - 得分: {score*100:.1f}/100")
    
    print(f"\n总耗时: {stage1_time + stage2_time:.2f}秒")