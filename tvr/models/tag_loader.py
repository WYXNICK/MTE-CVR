import os
import json
import torch
import random
from collections import defaultdict

class TagLoader:
    """标签加载器"""
    def __init__(self, visual_tags_path, textual_tags_path):
        self.visual_tags = self.load_tags(visual_tags_path, "视觉标签")
        self.textual_tags = self.load_tags(textual_tags_path, "文本标签")
        
        # 键映射字典，用于快速查找
        self.visual_tags_dict = {item['video_id']: item['video_tags'] for item in self.visual_tags}
        self.textual_tags_dict = {item['video_id']: item['text_tags'] for item in self.textual_tags if 'text_tags' in item}
        
        # 记录标签数量
        self.visual_tag_count = sum(len(tags) for tags in self.visual_tags_dict.values())
        self.textual_tag_count = sum(len(tags) for tags in self.textual_tags_dict.values())
        
        print(f"视觉标签总数: {self.visual_tag_count}")
        print(f"文本标签总数: {self.textual_tag_count}")
    
    def load_tags(self, tags_path, tag_type):
        """加载标签文件"""
        print(f"加载{tag_type}: {tags_path}")
        with open(tags_path, 'r', encoding='utf-8') as f:
            tags = json.load(f)
        
        # 计算标签总数
        if tag_type == "视觉标签":
            total_tags = sum(len(item['video_tags']) for item in tags)
        else:  # 文本标签
            total_tags = sum(len(item['text_tags']) for item in tags if 'text_tags' in item)
        
        print(f"成功加载 {total_tags} 个{tag_type}")
        
        return tags
    
    def get_visual_tags_dict(self):
        """获取视觉标签字典"""
        return self.visual_tags
    
    def get_textual_tags_dict(self):
        """获取文本标签字典"""
        return self.textual_tags
    
    def get_visual_tags(self, video_id, N=None, is_training=False):
        """获取视频的视觉标签
        Args:
            video_id: 视频ID
            N: 标签数量，训练时随机选择N个，推理时使用前N个
            is_training: 是否处于训练模式
        """
        if video_id not in self.visual_tags_dict:
            return []
        
        tags = self.visual_tags_dict[video_id]
        
        if N is None:
            return tags
        
        if is_training:
            # 训练时随机选择N个标签
            if len(tags) > N:
                return random.sample(tags, N)
            else:
                return tags
        else:
            # 推理时使用前N个标签
            return tags[:min(N, len(tags))]
    
    def get_textual_tags(self, caption, N=None, is_training=False):
        """获取文本的文本标签
        Args:
            caption: 文本描述
            N: 标签数量，训练时随机选择N个，推理时使用前N个
            is_training: 是否处于训练模式
        """
        if caption not in self.textual_tags_dict:
            return []
        
        tags = self.textual_tags_dict[caption]
        
        if N is None:
            return tags
        
        if is_training:
            # 训练时随机选择N个标签
            if len(tags) > N:
                return random.sample(tags, N)
            else:
                return tags
        else:
            # 推理时使用前N个标签
            return tags[:min(N, len(tags))]

    def get_visual_tag(self, video_id, default="A video of sports, soccer, stadium"):
        """获取视频的视觉标签"""
        return self.visual_tags.get(str(video_id), default)
    
    def get_textual_tag(self, video_id, default="A video of competition, field entrance, outdoors"):
        """获取文本的文本标签"""
        # 简化处理，实际应用中可能需要更复杂的匹配逻辑
        return self.textual_tags.get(str(video_id), default) 