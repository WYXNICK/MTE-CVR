import torch
import torch.nn as nn
import torch.nn.functional as F
from tvr.models.modeling import DiCoSA, AllGather
import random
from tvr.models.tokenization_clip import SimpleTokenizer

class MTE_CVR(DiCoSA):
    """
    MTE-CVR: 多模态对齐概念的视频检索模型
    基于DiCoSA架构，添加了视觉标签(VT)和文本标签(TT)的处理
    """
    def __init__(self, config):
        super(MTE_CVR, self).__init__(config)
        
        # 添加 tokenizer
        self.tokenizer = SimpleTokenizer()
        
        # 标签编码器 - 使用与文本编码器相同的结构
        self.visual_tag_encoder = self.clip
        self.textual_tag_encoder = self.clip
        
        # 潜在概念的维度
        self.K = config.K if hasattr(config, 'K') else 8
        
        # 潜在概念投影矩阵
        # 从clip中获取hidden_size
        hidden_size = self.clip.transformer.width
        
        # 视频、文本、辅助视觉和辅助文本概念的投影矩阵
        self.W_v = nn.ModuleList([nn.Linear(hidden_size, hidden_size // self.K) for _ in range(self.K)])
        self.W_t = nn.ModuleList([nn.Linear(hidden_size, hidden_size // self.K) for _ in range(self.K)])
        self.W_av = nn.ModuleList([nn.Linear(hidden_size, hidden_size // self.K) for _ in range(self.K)])
        self.W_at = nn.ModuleList([nn.Linear(hidden_size, hidden_size // self.K) for _ in range(self.K)])
        
        # 计算每个概念的特征维度
        concept_dim = hidden_size // self.K
        
        # 自适应池化的MLP
        # 四个概念向量连接，每个维度为concept_dim
        mlp_input_size = 4 * concept_dim
        self.confidence_mlp = nn.Sequential(
            nn.Linear(mlp_input_size, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )
        
        # 对齐损失的权重
        self.alpha = config.alpha if hasattr(config, 'alpha') else 1.0
        
        # 温度参数
        self.tau_a = config.tau_a if hasattr(config, 'tau_a') else 3.0
        
        # 设置最大词数
        self.max_words = config.max_words if hasattr(config, 'max_words') else 32

    def load_visual_tags(self, visual_tags):
        """加载视觉标签"""
        self.visual_tags = visual_tags
        
    def load_textual_tags(self, textual_tags):
        """加载文本标签"""
        self.textual_tags = textual_tags
    
    def tokenize(self, texts, context_length=77):
        """使用SimpleTokenizer处理文本"""
        if isinstance(texts, str):
            texts = [texts]
        
        sot_token = self.tokenizer.encoder["<|startoftext|>"]
        eot_token = self.tokenizer.encoder["<|endoftext|>"]
        
        all_tokens = []
        for text in texts:
            # 对文本进行分词
            tokens = [sot_token] + self.tokenizer.encode(text)[:context_length-2] + [eot_token]
            # 填充到固定长度
            padding = [0] * (context_length - len(tokens))
            tokens = tokens + padding
            all_tokens.append(tokens)
        
        result = torch.LongTensor(all_tokens)
        return result

    def get_visual_tag_feat(self, video_id, N=None, is_training=False):
        """获取视觉标签特征"""
        if not hasattr(self, 'visual_tags'):
            raise ValueError("请先加载视觉标签")
        
        # 从预加载的标签中获取对应视频ID的标签
        video_tags = []
        for item in self.visual_tags:
            if item['video_id'] == video_id:
                if 'video_tags' in item:
                    video_tags = item['video_tags']
                    # 训练时随机选择N个标签，推理时使用前N个
                    if N is not None:
                        if is_training:
                            if len(video_tags) > N:
                                video_tags = random.sample(video_tags, N)
                        else:
                            video_tags = video_tags[:min(N, len(video_tags))]
                break
        
        # 如果找不到标签，使用默认值
        if not video_tags:
            video_tags = ["video", "scene", "action"]
        
        # 将标签列表连接成一个字符串
        tags_text = ", ".join(video_tags)
        
        # 使用我们自己的tokenizer处理文本
        inputs = self.tokenize([tags_text])
        
        # 将输入移动到正确的设备上
        inputs = inputs.to(next(self.parameters()).device)
        
        # 使用CLIP的文本编码器获取特征
        with torch.no_grad():
            tag_features = self.visual_tag_encoder.encode_text(inputs)
        
        return tag_features.float()
    
    def get_textual_tag_feat(self, caption, N=None, is_training=False):
        """获取文本标签特征"""
        if not hasattr(self, 'textual_tags'):
            raise ValueError("请先加载文本标签")
        
        # 从预加载的标签中获取对应文本的标签
        text_tags = []
        for item in self.textual_tags:
            if 'caption' in item and item['caption'] == caption:
                if 'text_tags' in item:
                    text_tags = item['text_tags']
                    # 训练时随机选择N个标签，推理时使用前N个
                    if N is not None:
                        if is_training:
                            if len(text_tags) > N:
                                text_tags = random.sample(text_tags, N)
                        else:
                            text_tags = text_tags[:min(N, len(text_tags))]
                break
        
        # 如果找不到标签，使用默认值
        if not text_tags:
            text_tags = ["video", "scene", "action"]
        
        # 将标签列表连接成一个字符串
        tags_text = ", ".join(text_tags)
        
        # 使用我们自己的tokenizer处理文本
        inputs = self.tokenize([tags_text])
        
        # 将输入移动到正确的设备上
        inputs = inputs.to(next(self.parameters()).device)
        
        # 使用CLIP的文本编码器获取特征
        with torch.no_grad():
            tag_features = self.textual_tag_encoder.encode_text(inputs)
        
        return tag_features.float()
    
    def disentangle_concepts(self, features, W_projections):
        """将特征分解为K个独立的潜在概念"""
        concepts = []
        for k in range(self.K):
            concept_k = W_projections[k](features)
            concepts.append(concept_k)
        return concepts
    
    def calculate_confidence(self, video_concepts, text_concepts, aux_video_concepts, aux_text_concepts):
        """计算每个概念的置信度"""
        confidences = []
        
        for k in range(self.K):
            # 连接所有概念
            concat_features = torch.cat([
                video_concepts[k], 
                text_concepts[k], 
                aux_video_concepts[k], 
                aux_text_concepts[k]
            ], dim=1)
            
            # 通过MLP计算置信度
            confidence_k = self.confidence_mlp(concat_features)
            confidences.append(confidence_k)
            
        return torch.cat(confidences, dim=1)  # [B, K]
    
    def compute_similarity(self, video_concepts, text_concepts, confidences):
        """计算视频和文本的相似度"""
        similarity = 0
        
        for k in range(self.K):
            # 归一化概念向量
            v_norm = F.normalize(video_concepts[k], p=2, dim=1)
            t_norm = F.normalize(text_concepts[k], p=2, dim=1)
            
            # 计算内积
            sim_k = torch.matmul(t_norm, v_norm.t())
            
            # 加权求和
            similarity += confidences[:, k:k+1] * sim_k
            
        return similarity
    
    def forward(self, text_ids, text_mask, video, video_mask, video_ids=None, captions=None):
        """前向传播"""
        # 检查视频形状并调整
        if len(video.shape) == 4:  # [batch_size, num_frames, height, width]
            # 调整为DiCoSA期望的形状 [b, pair, bs, ts, channel, h, w]
            b = video.size(0)
            video = video.unsqueeze(1).unsqueeze(1)  # [b, 1, 1, num_frames, height, width]
            video = video.permute(0, 1, 2, 3, 6, 4, 5)  # 调整通道维度
        
        # 首先调用父类的get_text_video_feat方法获取基本特征
        text_feat, video_feat, cls = self.get_text_video_feat(text_ids, text_mask, video, video_mask)
        
        # 获取辅助视觉和文本标签特征
        if video_ids is not None and captions is not None:
            aux_video_feats = []
            aux_text_feats = []
            
            for vid, cap in zip(video_ids, captions):
                aux_video_feats.append(self.get_visual_tag_feat(vid))
                aux_text_feats.append(self.get_textual_tag_feat(cap))
                
            aux_video_feat = torch.stack(aux_video_feats)
            aux_text_feat = torch.stack(aux_text_feats)
        else:
            # 如果没有提供ID和标题，使用零向量
            batch_size = text_feat.size(0)
            aux_video_feat = torch.zeros_like(video_feat)
            aux_text_feat = torch.zeros_like(text_feat)
        
        # 分解为潜在概念
        video_concepts = self.disentangle_concepts(video_feat, self.W_v)
        text_concepts = self.disentangle_concepts(text_feat, self.W_t)
        aux_video_concepts = self.disentangle_concepts(aux_video_feat, self.W_av)
        aux_text_concepts = self.disentangle_concepts(aux_text_feat, self.W_at)
        
        # 计算对比损失
        contrastive_loss = self.compute_contrastive_loss(video_concepts, text_concepts)
        
        # 计算对齐损失
        alignment_loss = self.compute_alignment_loss(
            video_concepts, text_concepts, aux_video_concepts, aux_text_concepts
        )
        
        # 总损失 = 对比损失 + alpha * 对齐损失
        total_loss = contrastive_loss + self.alpha * alignment_loss
        
        # 返回与DiCoSA相同的格式：(text_feat, video_feat, cls)，以及额外的损失
        return text_feat, video_feat, cls, total_loss
    
    def get_text_video_feat(self, text_ids, text_mask, video, video_mask, shaped=False):
        """获取文本和视频特征"""
        # 直接调用父类的get_text_video_feat方法，而不是forward方法
        return super().get_text_video_feat(text_ids, text_mask, video, video_mask, shaped=shaped)
    
    def compute_alignment_loss(self, video_concepts, text_concepts, aux_video_concepts, aux_text_concepts):
        """计算对齐损失 (使用数值稳定性技巧)"""
        alignment_loss = 0
        
        for k in range(self.K):
            # 确保我们得到的是2D张量，第一维是批次大小
            if len(video_concepts[k].shape) > 2:
                v_reshaped = video_concepts[k].reshape(video_concepts[k].shape[0], -1)
            else:
                v_reshaped = video_concepts[k]
            
            if len(text_concepts[k].shape) > 2:
                t_reshaped = text_concepts[k].reshape(text_concepts[k].shape[0], -1)
            else:
                t_reshaped = text_concepts[k]
            
            if len(aux_video_concepts[k].shape) > 2:
                av_reshaped = aux_video_concepts[k].reshape(aux_video_concepts[k].shape[0], -1)
            else:
                av_reshaped = aux_video_concepts[k]
            
            if len(aux_text_concepts[k].shape) > 2:
                at_reshaped = aux_text_concepts[k].reshape(aux_text_concepts[k].shape[0], -1)
            else:
                at_reshaped = aux_text_concepts[k]
            
            # 确保张量的第二维相同
            if v_reshaped.shape[1] != av_reshaped.shape[1]:
                min_dim = min(v_reshaped.shape[1], av_reshaped.shape[1])
                v_reshaped = v_reshaped[:, :min_dim]
                av_reshaped = av_reshaped[:, :min_dim]
            
            if t_reshaped.shape[1] != at_reshaped.shape[1]:
                min_dim = min(t_reshaped.shape[1], at_reshaped.shape[1])
                t_reshaped = t_reshaped[:, :min_dim]
                at_reshaped = at_reshaped[:, :min_dim]
            
            # 视觉概念与辅助视觉概念对齐
            v_norm = F.normalize(v_reshaped, p=2, dim=1)
            av_norm = F.normalize(av_reshaped, p=2, dim=1)
            
            # 计算相似度矩阵
            sim_v_av = torch.matmul(v_norm, av_norm.t())
            
            # 对角线上的元素应该最大（正样本）
            pos_v_av = torch.diag(sim_v_av)
            
            # 使用log_sum_exp技巧增加数值稳定性
            max_val_v_av, _ = torch.max(sim_v_av, dim=1, keepdim=True)
            exp_sim_v_av = torch.exp(sim_v_av - max_val_v_av)
            log_sum_exp_v_av = torch.log(torch.sum(exp_sim_v_av, dim=1)) + max_val_v_av.squeeze(1)
            loss_v_av = -torch.mean(pos_v_av - log_sum_exp_v_av)
            
            # 文本概念与辅助文本概念对齐
            t_norm = F.normalize(t_reshaped, p=2, dim=1)
            at_norm = F.normalize(at_reshaped, p=2, dim=1)
            
            sim_t_at = torch.matmul(t_norm, at_norm.t())
            pos_t_at = torch.diag(sim_t_at)
            
            # 使用log_sum_exp技巧增加数值稳定性
            max_val_t_at, _ = torch.max(sim_t_at, dim=1, keepdim=True)
            exp_sim_t_at = torch.exp(sim_t_at - max_val_t_at)
            log_sum_exp_t_at = torch.log(torch.sum(exp_sim_t_at, dim=1)) + max_val_t_at.squeeze(1)
            loss_t_at = -torch.mean(pos_t_at - log_sum_exp_t_at)
            
            alignment_loss += (loss_v_av + loss_t_at)
        
        return alignment_loss / self.K
    
    def compute_contrastive_loss(self, video_concepts, text_concepts):
        """计算对比损失 (使用数值稳定性技巧)"""
        contrastive_loss = 0
        
        for k in range(self.K):
            # 确保我们得到的是2D张量，第一维是批次大小
            if len(video_concepts[k].shape) > 2:
                v_reshaped = video_concepts[k].reshape(video_concepts[k].shape[0], -1)
            else:
                v_reshaped = video_concepts[k]
            
            if len(text_concepts[k].shape) > 2:
                t_reshaped = text_concepts[k].reshape(text_concepts[k].shape[0], -1)
            else:
                t_reshaped = text_concepts[k]
            
            # 确保两个张量的第二维相同
            if v_reshaped.shape[1] != t_reshaped.shape[1]:
                min_dim = min(v_reshaped.shape[1], t_reshaped.shape[1])
                v_reshaped = v_reshaped[:, :min_dim]
                t_reshaped = t_reshaped[:, :min_dim]
            
            # 归一化概念向量
            v_norm = F.normalize(v_reshaped, p=2, dim=1)
            t_norm = F.normalize(t_reshaped, p=2, dim=1)
            
            # 计算相似度矩阵
            sim_matrix = torch.matmul(t_norm, v_norm.t())
            
            # 对角线上的元素应该最大（正样本）
            pos_samples = torch.diag(sim_matrix)
            
            # 使用log_sum_exp技巧增加数值稳定性
            # t2v方向
            max_val_t2v, _ = torch.max(sim_matrix, dim=1, keepdim=True)
            exp_sim_t2v = torch.exp(sim_matrix - max_val_t2v)
            log_sum_exp_t2v = torch.log(torch.sum(exp_sim_t2v, dim=1)) + max_val_t2v.squeeze(1)
            loss_t2v = -torch.mean(pos_samples - log_sum_exp_t2v)
            
            # v2t方向
            sim_matrix_t = sim_matrix.t()
            max_val_v2t, _ = torch.max(sim_matrix_t, dim=1, keepdim=True)
            exp_sim_v2t = torch.exp(sim_matrix_t - max_val_v2t)
            log_sum_exp_v2t = torch.log(torch.sum(exp_sim_v2t, dim=1)) + max_val_v2t.squeeze(1)
            loss_v2t = -torch.mean(pos_samples - log_sum_exp_v2t)
            
            contrastive_loss += (loss_t2v + loss_v2t) / 2
        
        return contrastive_loss / self.K
    
    def get_similarity_loss(self, text_ids, text_mask, video, video_mask, video_ids=None, captions=None):
        """计算相似度损失"""
        # 调用forward方法获取特征和损失
        text_feat, video_feat, cls, loss = self.forward(text_ids, text_mask, video, video_mask, video_ids, captions)
        return loss 

    def get_similarity_matrix(self, text_feat, video_feat, text_mask=None, video_mask=None):
        """
        计算文本和视频之间的相似度矩阵，按照论文公式(4)实现
        S(v_i, t_i) = ∑_{k=1}^K α_k * sim(e^v_{i,k}, e^t_{i,k})
        其中 α_k 是由MLP计算的置信度
        """
        # 分解为潜在概念
        video_concepts = self.disentangle_concepts(video_feat, self.W_v)  # E^v
        text_concepts = self.disentangle_concepts(text_feat, self.W_t)    # E^t
        
        # 获取批次大小
        batch_size_t = text_feat.size(0)
        batch_size_v = video_feat.size(0)
        
        # 获取辅助模态特征 (在推理阶段，我们可以使用零向量或者从标签中获取)
        # 这里简化处理，使用零向量
        aux_video_feat = torch.zeros_like(video_feat)  # A^v
        aux_text_feat = torch.zeros_like(text_feat)    # A^t
        
        # 分解辅助模态特征为潜在概念
        aux_video_concepts = self.disentangle_concepts(aux_video_feat, self.W_av)  # E^av
        aux_text_concepts = self.disentangle_concepts(aux_text_feat, self.W_at)    # E^at
        
        # 创建相似度矩阵
        similarity_matrix = torch.zeros(batch_size_t, batch_size_v).to(text_feat.device)
        
        # 计算每个概念的特征维度
        concept_dim = self.clip.transformer.width // self.K
        
        # 对每个概念计算相似度并加权求和
        for k in range(self.K):
            # 获取第k个潜在概念
            v_k = video_concepts[k]       # e^v_{i,k}
            t_k = text_concepts[k]        # e^t_{i,k}
            av_k = aux_video_concepts[k]  # e^av_{i,k}
            at_k = aux_text_concepts[k]   # e^at_{i,k}
            
            # 确保所有特征都是2D张量
            if len(v_k.shape) > 2:
                v_k = v_k.reshape(v_k.shape[0], -1)
            if len(t_k.shape) > 2:
                t_k = t_k.reshape(t_k.shape[0], -1)
            if len(av_k.shape) > 2:
                av_k = av_k.reshape(av_k.shape[0], -1)
            if len(at_k.shape) > 2:
                at_k = at_k.reshape(at_k.shape[0], -1)
            
            # 使用线性插值调整特征维度，确保所有特征维度一致
            if v_k.shape[1] != concept_dim:
                v_k_resized = torch.nn.functional.interpolate(
                    v_k.unsqueeze(1),  # [B, 1, D]
                    size=concept_dim,
                    mode='linear',
                    align_corners=False
                ).squeeze(1)  # [B, concept_dim]
            else:
                v_k_resized = v_k
            
            if t_k.shape[1] != concept_dim:
                t_k_resized = torch.nn.functional.interpolate(
                    t_k.unsqueeze(1),
                    size=concept_dim,
                    mode='linear',
                    align_corners=False
                ).squeeze(1)
            else:
                t_k_resized = t_k
            
            if av_k.shape[1] != concept_dim:
                av_k_resized = torch.nn.functional.interpolate(
                    av_k.unsqueeze(1),
                    size=concept_dim,
                    mode='linear',
                    align_corners=False
                ).squeeze(1)
            else:
                av_k_resized = av_k
            
            if at_k.shape[1] != concept_dim:
                at_k_resized = torch.nn.functional.interpolate(
                    at_k.unsqueeze(1),
                    size=concept_dim,
                    mode='linear',
                    align_corners=False
                ).squeeze(1)
            else:
                at_k_resized = at_k
            
            # 归一化特征向量
            v_k_norm = F.normalize(v_k_resized, p=2, dim=1)
            t_k_norm = F.normalize(t_k_resized, p=2, dim=1)
            
            # 计算第k个概念的相似度矩阵 sim(e^v_{i,k}, e^t_{i,k})
            sim_k = torch.matmul(t_k_norm, v_k_norm.t())  # [batch_t, batch_v]
            
            # 计算每对文本-视频的置信度 α_k
            for i in range(batch_size_t):
                for j in range(batch_size_v):
                    # 连接四个概念特征 [e^v_{j,k}, e^t_{i,k}, e^av_{j,k}, e^at_{i,k}]
                    concat_features = torch.cat([
                        v_k_resized[j:j+1], 
                        t_k_resized[i:i+1], 
                        av_k_resized[j:j+1], 
                        at_k_resized[i:i+1]
                    ], dim=1)
                    
                    # 通过MLP计算置信度 α_k
                    confidence_k = self.confidence_mlp(concat_features).item()
                    
                    # 加权相似度 α_k * sim(e^v_{j,k}, e^t_{i,k})
                    similarity_matrix[i, j] += confidence_k * sim_k[i, j].item()
        
        return similarity_matrix

    def get_similarity_logits(self, text_feat, cls, video_feat, text_mask, video_mask, shaped=False):
        """
        重写父类的方法，使用我们的相似度计算方法，但保持接口一致
        """
        if shaped is False:
            text_mask = text_mask.view(-1, text_mask.shape[-1])
            video_mask = video_mask.view(-1, video_mask.shape[-1])
        
        # 使用我们的相似度计算方法
        similarity_matrix = self.get_similarity_matrix(text_feat, video_feat, text_mask, video_mask)
        
        # 为了兼容DiCoSA的接口，我们返回相同格式的结果
        # DiCoSA返回的是(t2v_logits, v2t_logits, logits)
        return similarity_matrix, similarity_matrix.t(), similarity_matrix 