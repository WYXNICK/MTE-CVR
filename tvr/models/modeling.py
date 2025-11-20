import os
from collections import OrderedDict
from types import SimpleNamespace
import torch
import math
from torch import nn
from torch.nn.utils.rnn import pad_packed_sequence, pack_padded_sequence
import torch.nn.functional as F
from .module_clip import CLIP, convert_weights, _PT_NAME
from .module_cross import CrossModel, Transformer as TransformerClip
from .until_module import LayerNorm, AllGather, AllGather2, CrossEn, MSE, ArcCrossEn, KL
import numpy as np
allgather = AllGather.apply
allgather2 = AllGather2.apply


class ResidualLinear(nn.Module):
    def __init__(self, d_int: int):
        super(ResidualLinear, self).__init__()

        self.fc_relu = nn.Sequential(nn.Linear(d_int, d_int),
                                     nn.ReLU(inplace=True))

    def forward(self, x):
        x = x + self.fc_relu(x)
        return x


class DiCoSA(nn.Module):
    def __init__(self, config):
        super(DiCoSA, self).__init__()

        self.config = config
        self.interaction = config.interaction
        self.agg_module = getattr(config, 'agg_module', 'meanP')
        backbone = getattr(config, 'base_encoder', "ViT-B/32")

        assert backbone in _PT_NAME
        model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), _PT_NAME[backbone])
        if os.path.exists(model_path):
            FileNotFoundError
        try:
            # loading JIT archive
            model = torch.jit.load(model_path, map_location="cpu").eval()
            state_dict = model.state_dict()
        except RuntimeError:
            state_dict = torch.load(model_path, map_location="cpu")

        vision_width = state_dict["visual.conv1.weight"].shape[0]
        vision_layers = len(
            [k for k in state_dict.keys() if k.startswith("visual.") and k.endswith(".attn.in_proj_weight")])
        vision_patch_size = state_dict["visual.conv1.weight"].shape[-1]
        grid_size = round((state_dict["visual.positional_embedding"].shape[0] - 1) ** 0.5)
        image_resolution = vision_patch_size * grid_size

        embed_dim = state_dict["text_projection"].shape[1]
        context_length = state_dict["positional_embedding"].shape[0]
        vocab_size = state_dict["token_embedding.weight"].shape[0]
        transformer_width = state_dict["ln_final.weight"].shape[0]
        transformer_heads = transformer_width // 64
        transformer_layers = len(set(k.split(".")[2] for k in state_dict if k.startswith(f"transformer.resblocks")))

        self.clip = CLIP(embed_dim, image_resolution, vision_layers, vision_width, vision_patch_size,
                         context_length, vocab_size, transformer_width, transformer_heads, transformer_layers)

        if torch.cuda.is_available():
            convert_weights(self.clip)  # fp16

        cross_config = SimpleNamespace(**{
            "attention_probs_dropout_prob": 0.1,
            "hidden_act": "gelu",
            "hidden_dropout_prob": 0.1,
            "hidden_size": 512,
            "initializer_range": 0.02,
            "intermediate_size": 2048,
            "max_position_embeddings": 128,
            "num_attention_heads": 8,
            "num_hidden_layers": 4,
            "vocab_size": 512,
            "soft_t": 0.07,
        })
        cross_config.max_position_embeddings = context_length
        cross_config.hidden_size = transformer_width
        self.cross_config = cross_config
        
        width = int(transformer_width // self.config.center)
        self.weight_fc = nn.Sequential(
                    nn.Linear(2*width, 4*width), nn.ReLU(inplace=True),
                    nn.Linear(4*width, 1))
            
        if self.agg_module in ["seqLSTM", "seqTransf"]:
            self.frame_position_embeddings = nn.Embedding(cross_config.max_position_embeddings,
                                                          cross_config.hidden_size)
            if self.agg_module == "seqTransf":
                self.transformerClip = TransformerClip(width=transformer_width,
                                                       layers=config.num_hidden_layers,
                                                       heads=transformer_heads)
            if self.agg_module == "seqLSTM":
                self.lstm_visual = nn.LSTM(input_size=cross_config.hidden_size, hidden_size=cross_config.hidden_size,
                                           batch_first=True, bidirectional=False, num_layers=1)

        self.loss_fct = CrossEn(config)
        
        self.apply(self.init_weights)  # random init must before loading pretrain
        self.clip.load_state_dict(state_dict, strict=False)

        ## ===> Initialization trick [HARD CODE]
        new_state_dict = OrderedDict()
                
        if self.agg_module in ["seqLSTM", "seqTransf"]:
            contain_frame_position = False
            for key in state_dict.keys():
                if key.find("frame_position_embeddings") > -1:
                    contain_frame_position = True
                    break
            if contain_frame_position is False:
                for key, val in state_dict.items():
                    if key == "positional_embedding":
                        new_state_dict["frame_position_embeddings.weight"] = val.clone()
                        continue
                    if self.agg_module in ["seqTransf"] and key.find("transformer.resblocks") == 0:
                        num_layer = int(key.split(".")[2])
                        # cut from beginning
                        if num_layer < config.num_hidden_layers:
                            new_state_dict[key.replace("transformer.", "transformerClip.")] = val.clone()
                            continue

        self.load_state_dict(new_state_dict, strict=False)  # only update new state (seqTransf/seqLSTM/tightTransf)
        ## <=== End of initialization trick

    def forward(self, text_ids, text_mask, video, video_mask=None, idx=None, visual_tag_ids=None, visual_tag_mask=None, textual_tag_ids=None, textual_tag_mask=None, global_step=0):
        # 获取基本特征
        text_ids = text_ids.view(-1, text_ids.shape[-1])
        text_mask = text_mask.view(-1, text_mask.shape[-1])
        video_mask = video_mask.view(-1, video_mask.shape[-1])
        
        video = torch.as_tensor(video).float()
        if len(video.shape) == 5:
            b, n_v, d, h, w = video.shape
            video = video.view(b * n_v, d, h, w)
        else:
            b, pair, bs, ts, channel, h, w = video.shape
            video = video.view(b * pair * bs * ts, channel, h, w)

        text_feat, video_feat, cls = self.get_text_video_feat(text_ids, text_mask, video, video_mask, shaped=True)

        if self.training:
            if torch.cuda.is_available():  # batch merge here
                idx = allgather(idx, self.config)
                text_feat = allgather(text_feat, self.config)
                video_feat = allgather(video_feat, self.config)
                text_mask = allgather(text_mask, self.config)
                video_mask = allgather(video_mask, self.config)
                cls = allgather(cls, self.config)
                # torch.distributed.barrier()  # force sync

            idx = idx.view(-1, 1)
            idx_all = idx.t()
            pos_idx = torch.eq(idx, idx_all).float()
            sim_targets = pos_idx / pos_idx.sum(1, keepdim=True)
            logit_scale = self.clip.logit_scale.exp()
            loss = 0.

            M_t2v_logits, M_v2t_logits, d_loss = self.get_similarity_logits(text_feat, cls, video_feat,
                                                                    text_mask, video_mask, shaped=True)
            
            M_loss_t2v = self.loss_fct(M_t2v_logits * logit_scale)
            M_loss_v2t = self.loss_fct(M_v2t_logits * logit_scale)
            M_loss = (M_loss_t2v + M_loss_v2t) / 2
            
            loss = M_loss + d_loss
            return loss, M_loss, d_loss
        else:
            return None

    def similarity(self, text_feat, cls, video_feat, text_mask, video_mask):
        v_weight = torch.einsum('ad,bvd->abv', [cls, video_feat])
        v_weight = torch.softmax(v_weight / self.config.temp, dim=-1)
        v_weight = torch.einsum('abv,bv->abv', [v_weight, video_mask])
        video_feat = torch.einsum('abv,bvd->abd', [v_weight, video_feat])
            
        a, b = cls.size(0), video_feat.size(1)
        cls, video_feat = cls.contiguous(), video_feat.contiguous()
        t_feat = cls.view(a, self.config.center, -1)
        v_feat = video_feat.view(a, b, self.config.center, -1)
        d = t_feat.size(2)
            
        temp = torch.cat([t_feat.unsqueeze(1).repeat(1, b, 1, 1), v_feat], dim=-1) # a b c 2d
        weight = self.weight_fc(temp).squeeze(3)  # a b c 2d-> a b c
            
        _t_feat = t_feat / t_feat.norm(dim=-1, keepdim=True)
        _v_feat = v_feat / v_feat.norm(dim=-1, keepdim=True)
            
        retrieve_logits = torch.einsum('acd,abcd->abc', [_t_feat, _v_feat])
        retrieve_logits = torch.einsum('abc,abc->ab', [retrieve_logits, weight])

        if self.training:
            _t = t_feat.permute(0,2,1).contiguous()
            _v = torch.diagonal(v_feat, dim1=0, dim2=1).permute(2,1,0).contiguous()
            z_a_norm = (_t - _t.mean(1).unsqueeze(1)) / _t.std(1).unsqueeze(1)  # BxDxC
            z_b_norm = (_v - _v.mean(1).unsqueeze(1)) / _v.std(1).unsqueeze(1)  # BxDxC

            # cross-correlation matrix
            D = z_a_norm.shape[2]
            c = torch.einsum("adb,adc->abc", [z_a_norm, z_b_norm])   # BxCxC
            c = c.mean(0) / text_feat.shape[1]                       # CxC
            # loss
            on_diag = torch.diagonal(c).add_(-1).pow_(2).sum()
            off_diag = c.flatten()[1:].view(D - 1, D + 1)[:, :-1].pow_(2).sum()
            d_loss = (on_diag * self.config.alpha + off_diag * self.config.beta)
        else:
            d_loss = 0

        return retrieve_logits, retrieve_logits.T, d_loss

    def get_text_feat(self, text_ids, text_mask, shaped=False):
        if shaped is False:
            text_ids = text_ids.view(-1, text_ids.shape[-1])
            text_mask = text_mask.view(-1, text_mask.shape[-1])

        bs_pair = text_ids.size(0)
        cls, text_feat = self.clip.encode_text(text_ids, return_hidden=True, mask=text_mask)
        cls, text_feat = cls.float(), text_feat.float()
        text_feat = text_feat.view(bs_pair, -1, text_feat.size(-1))
        cls = cls.view(bs_pair, -1, cls.size(-1)).squeeze(1)
        return text_feat, cls

    def get_video_feat(self, video, video_mask, shaped=False):
        if shaped is False:
            video_mask = video_mask.view(-1, video_mask.shape[-1])
            video = torch.as_tensor(video).float()
            if len(video.size()) == 5:
                b, n_v, d, h, w = video.shape
                video = video.view(b * n_v, d, h, w)
            else:
                b, pair, bs, ts, channel, h, w = video.shape
                video = video.view(b * pair * bs * ts, channel, h, w)

        bs_pair, n_v = video_mask.size()
        video_feat = self.clip.encode_image(video, return_hidden=True)[0].float()
        video_feat = video_feat.float().view(bs_pair, -1, video_feat.size(-1))
        video_feat = self.agg_video_feat(video_feat, video_mask, self.agg_module)
        return video_feat

    def get_text_video_feat(self, text_ids, text_mask, video, video_mask, shaped=False):
        if shaped is False:
            text_ids = text_ids.view(-1, text_ids.shape[-1])
            text_mask = text_mask.view(-1, text_mask.shape[-1])
            video_mask = video_mask.view(-1, video_mask.shape[-1])
            video = torch.as_tensor(video).float()
            if len(video.shape) == 5:
                b, n_v, d, h, w = video.shape
                video = video.view(b * n_v, d, h, w)
            else:
                b, pair, bs, ts, channel, h, w = video.shape
                video = video.view(b * pair * bs * ts, channel, h, w)

        text_feat, cls = self.get_text_feat(text_ids, text_mask, shaped=True)
        video_feat = self.get_video_feat(video, video_mask, shaped=True)

        return text_feat, video_feat, cls

    def get_video_avg_feat(self, video_feat, video_mask):
        video_mask_un = video_mask.to(dtype=torch.float).unsqueeze(-1)
        video_feat = video_feat * video_mask_un
        video_mask_un_sum = torch.sum(video_mask_un, dim=1, dtype=torch.float)
        video_mask_un_sum[video_mask_un_sum == 0.] = 1.
        video_feat = torch.sum(video_feat, dim=1) / video_mask_un_sum
        return video_feat

    def get_text_sep_feat(self, text_feat, text_mask):
        text_feat = text_feat.contiguous()
        text_feat = text_feat[torch.arange(text_feat.shape[0]), torch.sum(text_mask, dim=-1) - 1, :]
        text_feat = text_feat.unsqueeze(1).contiguous()
        return text_feat

    def agg_video_feat(self, video_feat, video_mask, agg_module):
        video_feat = video_feat.contiguous()
        if agg_module == "None":
            pass
        elif agg_module == "seqLSTM":
            # Sequential type: LSTM
            video_feat_original = video_feat
            video_feat = pack_padded_sequence(video_feat, torch.sum(video_mask, dim=-1).cpu(),
                                              batch_first=True, enforce_sorted=False)
            video_feat, _ = self.lstm_visual(video_feat)
            if self.training: self.lstm_visual.flatten_parameters()
            video_feat, _ = pad_packed_sequence(video_feat, batch_first=True)
            video_feat = torch.cat(
                (video_feat, video_feat_original[:, video_feat.size(1):, ...].contiguous()), dim=1)
            video_feat = video_feat + video_feat_original
        elif agg_module == "seqTransf":
            # Sequential type: Transformer Encoder
            video_feat_original = video_feat
            seq_length = video_feat.size(1)
            position_ids = torch.arange(seq_length, dtype=torch.long, device=video_feat.device)
            position_ids = position_ids.unsqueeze(0).expand(video_feat.size(0), -1)
            frame_position_embeddings = self.frame_position_embeddings(position_ids)
            video_feat = video_feat + frame_position_embeddings
            extended_video_mask = (1.0 - video_mask.unsqueeze(1)) * -1000000.0
            extended_video_mask = extended_video_mask.expand(-1, video_mask.size(1), -1)
            video_feat = video_feat.permute(1, 0, 2)  # NLD -> LND
            video_feat = self.transformerClip(video_feat, extended_video_mask)
            video_feat = video_feat.permute(1, 0, 2)  # LND -> NLD
            video_feat = video_feat + video_feat_original
        return video_feat


    def get_similarity_logits(self, text_feat, cls, video_feat, text_mask, video_mask, shaped=False):
        if shaped is False:
            text_mask = text_mask.view(-1, text_mask.shape[-1])
            video_mask = video_mask.view(-1, video_mask.shape[-1])

        M_t2v_logits, M_v2t_logits, logits = self.similarity(text_feat, cls, video_feat, text_mask, video_mask)
        
        return M_t2v_logits, M_v2t_logits, logits

    @property
    def dtype(self):
        """
        :obj:`torch.dtype`: The dtype of the module (assuming that all the module parameters have the same dtype).
        """
        try:
            return next(self.parameters()).dtype
        except StopIteration:
            # For nn.DataParallel compatibility in PyTorch 1.5
            def find_tensor_attributes(module: nn.Module):
                tuples = [(k, v) for k, v in module.__dict__.items() if torch.is_tensor(v)]
                return tuples

            gen = self._named_members(get_members_fn=find_tensor_attributes)
            first_tuple = next(gen)
            return first_tuple[1].dtype

    def init_weights(self, module):
        """ Initialize the weights.
        """
        if isinstance(module, (nn.Linear, nn.Embedding)):
            # Slightly different from the TF version which uses truncated_normal for initialization
            # cf https://github.com/pytorch/pytorch/pull/5617
            module.weight.data.normal_(mean=0.0, std=0.02)
        elif isinstance(module, LayerNorm):
            if 'beta' in dir(module) and 'gamma' in dir(module):
                module.beta.data.zero_()
                module.gamma.data.fill_(1.0)
            else:
                module.bias.data.zero_()
                module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()


class MTECVR(DiCoSA):
    """
    MTE-CVR: 多模态对齐概念的视频检索模型
    基于DiCoSA架构，添加了视觉标签(VT)和文本标签(TT)的处理
    """
    def __init__(self, config):
        super(MTECVR, self).__init__(config)
        
        # 导入SimpleTokenizer和TagLoader
        from tvr.models.tokenization_clip import SimpleTokenizer
        from tvr.dataloaders.tag_loader import TagLoader
        
        self.tokenizer = SimpleTokenizer()
        
        # # 标签加载器
        # if hasattr(config, 'visual_tags_path') and hasattr(config, 'textual_tags_path'):
        #     self.tag_loader = TagLoader(config.visual_tags_path, config.textual_tags_path)
        #     self.visual_tags = self.tag_loader.get_visual_tags_dict()
        #     self.textual_tags = self.tag_loader.get_textual_tags_dict()
        # else:
        #     self.tag_loader = None
        #     self.visual_tags = None
        #     self.textual_tags = None
        
        # # 获取hidden_size
        hidden_size = self.clip.transformer.width
        
        # 潜在概念的维度 - 根据论文设置为8
        self.K = config.K if hasattr(config, 'K') else 8
        
        # 计算每个概念的特征维度
        self.concept_dim = hidden_size // self.K
        
        # 为每个模态创建K个独立的投影矩阵
        self.W_v = nn.ModuleList([nn.Linear(hidden_size, self.concept_dim) for _ in range(self.K)])
        self.W_t = nn.ModuleList([nn.Linear(hidden_size, self.concept_dim) for _ in range(self.K)])
        self.W_av = nn.ModuleList([nn.Linear(hidden_size, self.concept_dim) for _ in range(self.K)])
        self.W_at = nn.ModuleList([nn.Linear(hidden_size, self.concept_dim) for _ in range(self.K)])
        
        # 自适应池化的MLP，用于计算每个概念的置信度
        mlp_input_size = 4 * self.concept_dim  # 四个概念向量连接
        print("mlp_input_size为：", mlp_input_size)
        self.confidence_mlp = nn.Sequential(
            nn.Linear(mlp_input_size, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )

        
        # 对齐损失的权重
        self.alpha = 1.0
        
        # 温度参数，用于计算注意力权重
        self.tau_a = config.tau_a if hasattr(config, 'tau_a') else 3.0
        
        # 设置最大词数
        self.max_words = config.max_words if hasattr(config, 'max_words') else 32
        
        # 在MTECVR类的__init__方法中添加以下代码
        self.use_visual_tags = getattr(config, 'use_visual_tags', True)  
        self.use_textual_tags = getattr(config, 'use_textual_tags', True)
        
        # 不需要重复初始化权重
        # self.apply(self.init_weights)

    def disentangle_concepts(self, features, W_projections):
        """
        将特征分解为K个独立的潜在概念
        
        Args:
            features: 输入特征 [batch_size, hidden_size] 或 [batch_size, seq_len, hidden_size]
            W_projections: K个投影矩阵的列表
            
        Returns:
            concepts: K个潜在概念的列表，每个概念形状为 [batch_size, concept_dim]
        """
        # 处理输入特征维度
        if len(features.shape) == 3:
            # 如果是序列特征，先进行平均池化
            features = torch.mean(features, dim=1)
        
        concepts = []
        for k in range(self.K):
            # 使用第k个投影矩阵计算第k个潜在概念
            concept_k = W_projections[k](features)
            
            # 归一化潜在概念向量
            concept_k = F.normalize(concept_k, p=2, dim=-1)
            concepts.append(concept_k)
        return concepts
    
    def forward(self, text_ids, text_mask, video, video_mask=None, idx=None, visual_tag_ids=None, visual_tag_mask=None, textual_tag_ids=None, textual_tag_mask=None, global_step=0):
        # 获取基本特征
        text_ids = text_ids.view(-1, text_ids.shape[-1])
        text_mask = text_mask.view(-1, text_mask.shape[-1])
        video_mask = video_mask.view(-1, video_mask.shape[-1])
        
        video = torch.as_tensor(video).float()
        if len(video.shape) == 5:
            b, n_v, d, h, w = video.shape
            video = video.view(b * n_v, d, h, w)
        else:
            b, pair, bs, ts, channel, h, w = video.shape
            video = video.view(b * pair * bs * ts, channel, h, w)

        text_feat, video_feat, cls = self.get_text_video_feat(text_ids, text_mask, video, video_mask, shaped=True)

        # 处理标签特征 - 使用与主要特征相同的方式获取特征表示
        if visual_tag_ids is not None and visual_tag_mask is not None and textual_tag_ids is not None and textual_tag_mask is not None:
             # 确保标签数据在正确的设备上
            visual_tag_ids = visual_tag_ids.to(text_ids.device)
            visual_tag_mask = visual_tag_mask.to(text_ids.device)
            textual_tag_ids = textual_tag_ids.to(text_ids.device)
            textual_tag_mask = textual_tag_mask.to(text_ids.device)
            # 根据标志位决定是否使用视觉标签
            if self.use_visual_tags:
                aux_video_feat = self.get_tag_feat(visual_tag_ids, visual_tag_mask)
            else:
                aux_video_feat = torch.zeros_like(cls)
            
            # 根据标志位决定是否使用文本标签
            if self.use_textual_tags:
                aux_text_feat = self.get_tag_feat(textual_tag_ids, textual_tag_mask)
            else:
                aux_text_feat = torch.zeros_like(cls)
        else:
            aux_video_feat = torch.zeros_like(cls)
            aux_text_feat = torch.zeros_like(cls)

        if self.training:
            if torch.cuda.is_available():
                idx = allgather(idx, self.config)
                text_feat = allgather(text_feat, self.config)
                video_feat = allgather(video_feat, self.config)
                text_mask = allgather(text_mask, self.config)
                video_mask = allgather(video_mask, self.config)
                cls = allgather(cls, self.config)
            
            # 同步标签数据
            if visual_tag_ids is not None and visual_tag_mask is not None and textual_tag_ids is not None and textual_tag_mask is not None:
                visual_tag_ids = allgather(visual_tag_ids, self.config)
                visual_tag_mask = allgather(visual_tag_mask, self.config)
                textual_tag_ids = allgather(textual_tag_ids, self.config)
                textual_tag_mask = allgather(textual_tag_mask, self.config)
                aux_video_feat = allgather(aux_video_feat, self.config)
                aux_text_feat = allgather(aux_text_feat, self.config)

            idx = idx.view(-1, 1)
            logit_scale = self.clip.logit_scale.exp()
                
            # 计算跨模态损失 L_S
            M_t2v_logits, M_v2t_logits, contrastive_loss, align_loss = self.get_similarity_logits(text_feat, cls, video_feat,
                                                                    text_mask, video_mask,aux_text_feat, aux_video_feat, shaped=True)
            
            cross_modal_loss = self.loss_fct(M_t2v_logits * logit_scale) + self.loss_fct(M_v2t_logits * logit_scale)
            cross_modal_loss = cross_modal_loss / 2
            
            # 总损失 = 跨模态损失 + 对比损失 + alpha * 对齐损失
            total_loss = cross_modal_loss + contrastive_loss + self.alpha * align_loss
            
            return total_loss, cross_modal_loss, contrastive_loss, align_loss
        else:
            # # 推理阶段
            # if not self.training and self.tag_loader is not None and idx is not None:
            #     # 获取视频ID
            #     video_ids = idx.cpu().numpy()
                
            #     # 从标签加载器获取对应的标签
            #     visual_tags_batch = []
            #     textual_tags_batch = []
                
            #     for vid in video_ids:
            #         # 获取视频对应的视觉标签和文本标签
            #         visual_tags = self.tag_loader.get_visual_tags(vid, N=10, is_training=False)
            #         textual_tags = self.tag_loader.get_textual_tags(vid, N=10, is_training=False)
                    
            #         visual_tags_batch.append(visual_tags)
            #         textual_tags_batch.append(textual_tags)
                
            #     # 将标签转换为token并编码
            #     visual_tag_tokens = []
            #     visual_tag_masks = []
            #     textual_tag_tokens = []
            #     textual_tag_masks = []
                
            #     for v_tags in visual_tags_batch:
            #         # 将视觉标签连接为一个字符串
            #         v_tags_text = f"A video of {', '.join(v_tags)}" if v_tags else "A video of"
            #         # 使用CLIP tokenizer处理
            #         tokens = self.tokenizer.encode(v_tags_text)
            #         # 填充到最大长度
            #         if len(tokens) > self.max_words:
            #             tokens = tokens[:self.max_words]
            #         mask = [1] * len(tokens)
            #         padding = [0] * (self.max_words - len(tokens))
            #         tokens = tokens + padding
            #         mask = mask + padding
            #         visual_tag_tokens.append(tokens)
            #         visual_tag_masks.append(mask)
                
            #     for t_tags in textual_tags_batch:
            #         # 将文本标签连接为一个字符串
            #         t_tags_text = f"A video of {', '.join(t_tags)}" if t_tags else "A video of"
            #         # 使用CLIP tokenizer处理
            #         tokens = self.tokenizer.encode(t_tags_text)
            #         # 填充到最大长度
            #         if len(tokens) > self.max_words:
            #             tokens = tokens[:self.max_words]
            #         mask = [1] * len(tokens)
            #         padding = [0] * (self.max_words - len(tokens))
            #         tokens = tokens + padding
            #         mask = mask + padding
            #         textual_tag_tokens.append(tokens)
            #         textual_tag_masks.append(mask)
                
            #     # 转换为tensor
            #     visual_tag_tokens = torch.tensor(visual_tag_tokens).to(text_feat.device)
            #     visual_tag_masks = torch.tensor(visual_tag_masks).to(text_feat.device)
            #     textual_tag_tokens = torch.tensor(textual_tag_tokens).to(text_feat.device)
            #     textual_tag_masks = torch.tensor(textual_tag_masks).to(text_feat.device)
                
            #     # 使用相同的get_text_feat方法获取标签特征
            #     _, aux_video_feat = self.get_text_feat(visual_tag_tokens, visual_tag_masks, shaped=True)
            #     _, aux_text_feat = self.get_text_feat(textual_tag_tokens, textual_tag_masks, shaped=True)
            # else:
            #     # 使用传入的标签
            #     if visual_tag_ids is not None and visual_tag_mask is not None and textual_tag_ids is not None and textual_tag_mask is not None:
            #         # 确保标签数据在正确的设备上
            #         visual_tag_ids = visual_tag_ids.to(text_ids.device)
            #         visual_tag_mask = visual_tag_mask.to(text_ids.device)
            #         textual_tag_ids = textual_tag_ids.to(text_ids.device)
            #         textual_tag_mask = textual_tag_mask.to(text_ids.device)
                    
            #         # 使用相同的get_text_feat方法获取标签特征
            #         _, aux_video_feat = self.get_text_feat(visual_tag_ids, visual_tag_mask, shaped=True)
            #         _, aux_text_feat = self.get_text_feat(textual_tag_ids, textual_tag_mask, shaped=True)
            #     else:
            #         # 没有标签输入，使用零向量
            #         aux_video_feat = torch.zeros_like(cls)
            #         aux_text_feat = torch.zeros_like(cls)
            
            return None
        # 如果不是训练模式，直接调用父类方法
        # if not self.training:
        # return super().get_similarity_logits(text_feat, cls, video_feat, text_mask, video_mask, shaped)
        # if shaped is False:
        #     text_mask = text_mask.view(-1, text_mask.shape[-1])
        #     video_mask = video_mask.view(-1, video_mask.shape[-1])
        
        # # 使用我们的相似度计算方法
        # similarity_matrix = self.get_similarity_matrix(text_feat, video_feat, text_mask, video_mask)
        
        # # 为了兼容DiCoSA的接口，返回相同格式的结果
        # return similarity_matrix, similarity_matrix.t(), 0.0

    def similarity(self, text_feat, cls, video_feat, text_mask, video_mask, aux_text_feat=None, aux_video_feat=None):
        # print("里面的video_feat:",video_feat.shape)
        # print("里面的text_feat:",text_feat.shape)
        # print("里面的cls:",cls.shape)
        # print("里面的aux_video_feat:",aux_video_feat.shape)
            
        # 处理视频特征的注意力权重
        v_weight = torch.einsum('ad,bvd->abv', [cls, video_feat])
        v_weight = torch.softmax(v_weight / self.config.temp, dim=-1)
        v_weight = torch.einsum('abv,bv->abv', [v_weight, video_mask])
        video_feat = torch.einsum('abv,bvd->abd', [v_weight, video_feat])

        # # 计算文本 cls 与辅助文本标签特征的相似度，并生成注意力权重
        # t_tag_weight = torch.einsum('ad,bd->ab', [cls, aux_text_feat])  # (A, B)
        # t_tag_weight = torch.softmax(t_tag_weight / self.config.temp, dim=-1)  # (A, B)

        # # 用注意力权重对辅助文本标签特征加权求和
        # aux_text_feat = torch.einsum('ab,bd->ad', [t_tag_weight, aux_text_feat])  # (A, D)

        # # 计算文本 cls 与辅助视频标签特征的相似度，并生成注意力权重
        # v_tag_weight = torch.einsum('ad,bd->ab', [cls, aux_video_feat])  # (A, B)
        # v_tag_weight = torch.softmax(v_tag_weight / self.config.temp, dim=-1)  # (A, B)

        # # 用注意力权重对辅助视频标签特征加权求和
        # aux_video_feat = torch.einsum('ab,bd->ad', [v_tag_weight, aux_video_feat])  # (A, D)

        # 1. 确保辅助文本标签特征形状为[A,D]
        # if aux_text_feat.dim() > 2:
        #     # 如果维度过多，进行平均池化
        #     aux_text_feat = aux_text_feat.mean(dim=1)  # 在序列维度上平均
        # elif aux_text_feat.size(0) != cls.size(0):
        #     # 如果批次大小不匹配，进行调整
        #     if aux_text_feat.size(0) < cls.size(0):
        #         # 重复以匹配批次大小
        #         repeat_factor = math.ceil(cls.size(0) / aux_text_feat.size(0))
        #         aux_text_feat = aux_text_feat.repeat(repeat_factor, 1)[:cls.size(0)]
        #     else:
        #         # 截断以匹配批次大小
        #         aux_text_feat = aux_text_feat[:cls.size(0)]

        # # 2. 确保辅助视频标签特征形状为[A,D]
        # if aux_video_feat.dim() > 2:
        #     # 如果维度过多，进行平均池化
        #     aux_video_feat = aux_video_feat.mean(dim=1)  # 在序列维度上平均
        # elif aux_video_feat.size(0) != cls.size(0):
        #     # 如果批次大小不匹配，进行调整
        #     if aux_video_feat.size(0) < cls.size(0):
        #         # 重复以匹配批次大小
        #         repeat_factor = math.ceil(cls.size(0) / aux_video_feat.size(0))
        #         aux_video_feat = aux_video_feat.repeat(repeat_factor, 1)[:cls.size(0)]
        #     else:
        #         # 截断以匹配批次大小
        #         aux_video_feat = aux_video_feat[:cls.size(0)]


        # print("里面处理过的的video_feat:",video_feat.shape)

        # 处理辅助视频特征，确保批次大小匹配
        # if aux_video_feat is not None:
        #     print("里面的aux_video_feat:", aux_video_feat.shape)
        #     print("里面的cls:", cls.shape)
            
        #     # 检查批次大小是否匹配
        #     if aux_video_feat.size(0) != cls.size(0):
        #         # 首先检查aux_video_feat.size(0)是否为0
        #         if aux_video_feat.size(0) == 0:
        #             # 如果为0，创建一个与cls相同批次大小的全零张量
        #             print("aux_video_feat.size(0)为0，创建一个与cls相同批次大小的全零张量")
        #             aux_video_feat = torch.zeros((cls.size(0), aux_video_feat.size(1)), 
        #                                         device=cls.device, 
        #                                         dtype=cls.dtype)
        #         elif cls.size(0) < aux_video_feat.size(0):
        #             # 如果cls的批次大小小于aux_video_feat，则截取前cls.size(0)个样本
        #             print(f"cls.size(0)={cls.size(0)} < aux_video_feat.size(0)={aux_video_feat.size(0)}，截取前{cls.size(0)}个样本")
        #             aux_video_feat = aux_video_feat[:cls.size(0)]
        #         else:
        #             # 如果cls的批次大小大于aux_video_feat，则重复aux_video_feat
        #             print(f"cls.size(0)={cls.size(0)} > aux_video_feat.size(0)={aux_video_feat.size(0)}，重复aux_video_feat")
        #             # 计算需要重复的完整次数
        #             repeat_times = cls.size(0) // aux_video_feat.size(0)
        #             if repeat_times > 0:
        #                 aux_video_feat = aux_video_feat.repeat(repeat_times, 1)
                    
        #             # 处理剩余部分
        #             remaining = cls.size(0) - aux_video_feat.size(0)
        #             if remaining > 0:
        #                 # 确保不越界
        #                 remaining_samples = min(remaining, aux_video_feat.size(0))
        #                 aux_video_feat = torch.cat([aux_video_feat, aux_video_feat[:remaining_samples]], dim=0)
                
        #         print("处理后的aux_video_feat:", aux_video_feat.shape)
            
        a, b = cls.size(0), video_feat.size(1)
        cls, video_feat = cls.contiguous(), video_feat.contiguous()

        # # 确保辅助特征与主特征具有相同的批次大小
        # if aux_text_feat is not None and aux_text_feat.size(0) != a:
        #     print(f"警告：aux_text_feat批次大小不匹配 ({aux_text_feat.size(0)} vs {a})，进行调整")
        #     # 如果批次大小较小，复制到匹配大小
        #     if aux_text_feat.size(0) < a:
        #         aux_text_feat = aux_text_feat.repeat(a // aux_text_feat.size(0), 1)
        #     # 如果批次大小较大，截断
        #     else:
        #         aux_text_feat = aux_text_feat[:a]
        
        # if aux_video_feat is not None and aux_video_feat.size(0) != a:
        #     print(f"警告：aux_video_feat批次大小不匹配 ({aux_video_feat.size(0)} vs {a})，进行调整")
        #     # 如果批次大小较小，复制到匹配大小
        #     if aux_video_feat.size(0) < a:
        #         aux_video_feat = aux_video_feat.repeat(a // aux_video_feat.size(0), 1)
        #     # 如果批次大小较大，截断
        #     else:
        #         aux_video_feat = aux_video_feat[:a]
        
        # 将特征分解为K个潜在概念
        t_feat = cls.view(a, self.config.center, -1)  # [batch, K, dim/K]
        v_feat = video_feat.view(a, b, self.config.center, -1)  # [batch_a, batch_b, K, dim/K]
        # print("cls.shape:", cls.shape)
        # print("t_feat.shape:", t_feat.shape)
        # print("video_feat.shape:", video_feat.shape)
        # print("v_feat.shape:", v_feat.shape)
        d = t_feat.size(2)
        
        # 处理辅助特征（标签特征）
        if aux_text_feat is not None and aux_video_feat is not None:
            aux_text_feat = aux_text_feat.contiguous()
            aux_video_feat = aux_video_feat.contiguous()
            
            # 将辅助特征也分解为K个潜在概念
            at_feat = aux_text_feat.view(b, self.config.center, -1)  # [batch, K, dim/K]
            av_feat = aux_video_feat.view(b, self.config.center, -1)  # [batch, K, dim/K]
            # print("aux_text_feat.shape:", aux_text_feat.shape)
            # print("aux_video_feat.shape:", aux_video_feat.shape)
            # print("at_feat.shape:", at_feat.shape)
            # print("av_feat.shape:", av_feat.shape)
        else:
            # 如果没有辅助特征，使用零向量
            at_feat = torch.zeros_like(t_feat)
            av_feat = torch.zeros_like(t_feat)
        
        # 归一化所有特征用于相似度计算
        _t_feat = t_feat / t_feat.norm(dim=-1, keepdim=True)
        _v_feat = v_feat / v_feat.norm(dim=-1, keepdim=True)
        _at_feat = at_feat / (at_feat.norm(dim=-1, keepdim=True) + 1e-8)
        _av_feat = av_feat / (av_feat.norm(dim=-1, keepdim=True) + 1e-8)

        # print("t_feat.shape:", t_feat.shape)
        # print("v_feat.shape:", v_feat.shape)
        
        # 首先将文本特征扩展到与视频特征相同的帧维度
        t_feat_expanded = t_feat.unsqueeze(1).repeat(1, b, 1, 1)  # [a, b, K, d]

        # 将辅助文本特征也扩展到相同维度
        # at_feat_expanded = at_feat.unsqueeze(1).repeat(1, b, 1, 1)  # [a, b, K, d]
        at_feat_expanded = at_feat.unsqueeze(0).repeat(a, 1, 1, 1)  # [a, b, K, d]

        # 将辅助视频特征扩展到相同维度
        # av_feat_expanded = av_feat.unsqueeze(1).repeat(1, b, 1, 1)  # [a, b, K, d]   
        av_feat_expanded = av_feat.unsqueeze(0).repeat(a, 1, 1, 1)  # [a, b, K, d]
        # print("t_feat_expanded.shape:", t_feat_expanded.shape)
        # print("at_feat_expanded.shape:", at_feat_expanded.shape)
        # print("av_feat_expanded.shape:", av_feat_expanded.shape)

        # 连接所有四种特征
        temp = torch.cat([t_feat_expanded, v_feat, at_feat_expanded, av_feat_expanded], dim=-1)  # [a, b, K, 4d]
        
        # 实现论文中的公式(4)：加权相似度计算

        # 计算权重
        weight = self.confidence_mlp(temp).squeeze(3)  # [a, b, K]

        # 计算文本-视频相似度
        t_v_sim = torch.einsum('acd,abcd->abc', [_t_feat, _v_feat])

        # 应用权重并求和
        retrieve_logits = torch.einsum('abc,abc->ab', [t_v_sim, weight])
        

        if self.training:
            # 计算L_C：模态概念之间的对比损失 (Jin et al. 2023b)

            _t = t_feat.permute(0,2,1).contiguous()
            _v = torch.diagonal(v_feat, dim1=0, dim2=1).permute(2,1,0).contiguous()
            z_a_norm = (_t - _t.mean(1).unsqueeze(1)) / _t.std(1).unsqueeze(1)  # BxDxC
            z_b_norm = (_v - _v.mean(1).unsqueeze(1)) / _v.std(1).unsqueeze(1)  # BxDxC

            # cross-correlation matrix
            D = z_a_norm.shape[2]
            c = torch.einsum("adb,adc->abc", [z_a_norm, z_b_norm])   # BxCxC
            c = c.mean(0) / text_feat.shape[1]                       # CxC
            # loss
            on_diag = torch.diagonal(c).add_(-1).pow_(2).sum()
            off_diag = c.flatten()[1:].view(D - 1, D + 1)[:, :-1].pow_(2).sum()
            contrastive_loss = (on_diag * self.config.alpha + off_diag * self.config.beta)
            
            # 计算对齐损失 (L_A)
            if aux_text_feat is not None and aux_video_feat is not None:
                align_loss = self.compute_alignment_loss(t_feat,v_feat,at_feat,av_feat,self.config.alpha,self.config.beta)
                
                # 总损失 = 跨模态损失 + 对比损失 + 对齐损失*alpha
                # 对应论文公式(5): L = L_S(S(v_i, t_i)) + L_C(E^v_i, E^t_i) + αL_A(E^v_i, E^t_i, E^av_i, E^at_i)
                # 注意：L_S 在调用此函数的地方计算
                # d_loss = contrastive_loss + self.config.align_weight * align_loss
            else:
                # 如果没有辅助特征，只计算对比损失
                align_loss = 0
        else:
            contrastive_loss = 0
            align_loss = 0

        return retrieve_logits, retrieve_logits.T, contrastive_loss , align_loss

    def get_similarity_logits(self, text_feat, cls, video_feat, text_mask, video_mask,aux_text_feat=None, aux_video_feat=None, shaped=False):
        """
        重写父类的方法，使用我们的相似度计算方法，但保持接口一致
        """
        if shaped is False:
            text_mask = text_mask.view(-1, text_mask.shape[-1])
            video_mask = video_mask.view(-1, video_mask.shape[-1])

        M_t2v_logits, M_v2t_logits, contrastive_loss, align_loss  = self.similarity(text_feat, cls, video_feat, text_mask, video_mask,aux_text_feat, aux_video_feat)
        
        return M_t2v_logits, M_v2t_logits, contrastive_loss, align_loss

    def compute_alignment_loss(self, t_feat, v_feat, at_feat, av_feat, alpha=0.01, beta=0.005):
        """
        计算对齐损失 L_A，将潜在概念与辅助模态特定概念对齐
        
        参数:
        - t_feat: 文本特征 (Et_i)
        - v_feat: 视频特征 (Ev_i)
        - at_feat: 辅助文本特征 (Eat_i)
        - av_feat: 辅助视频特征 (Eav_i)
        - alpha: 对角线损失权重
        - beta: 非对角线损失权重
        
        返回:
        - 总对齐损失 L_A
        """
        # 计算文本与辅助文本的对齐损失
        t_at_loss = self._compute_alignment_matrix(t_feat, at_feat, alpha, beta)
        
        # 计算视频与辅助视频的对齐损失
        v_av_loss = self._compute_alignment_matrix(v_feat, av_feat, alpha, beta)
        
        # 总对齐损失
        alignment_loss = t_at_loss + v_av_loss
        
        return alignment_loss

    def _compute_alignment_matrix(self, feat_a, feat_b, alpha, beta):
        """
        使用与DiCoSA相同的方式计算对齐矩阵和损失
        """
        # 准备特征
        if len(feat_a.shape) == 3:
            _a = feat_a.permute(0, 2, 1).contiguous()
        else:
            _a = torch.diagonal(feat_a, dim1=0, dim2=1).permute(2,1,0).contiguous()
        _b = feat_b.permute(0, 2, 1).contiguous()
        
        # 特征归一化
        z_a_norm = (_a - _a.mean(1).unsqueeze(1)) / (_a.std(1).unsqueeze(1) + 1e-6)  # BxDxC
        z_b_norm = (_b - _b.mean(1).unsqueeze(1)) / (_b.std(1).unsqueeze(1) + 1e-6)  # BxDxC
        
        # 计算跨相关矩阵
        D = z_a_norm.shape[2]
        c = torch.einsum("adb,adc->abc", [z_a_norm, z_b_norm])  # BxCxC
        c = c.mean(0) / feat_a.shape[1]  # CxC
        
        # 计算损失
        on_diag = torch.diagonal(c).add_(-1).pow_(2).sum()  # 对角线元素应接近1
        off_diag = c.flatten()[1:].view(D-1, D+1)[:, :-1].pow_(2).sum()  # 非对角线元素应接近0
        
        loss = (on_diag * alpha + off_diag * beta)
        
        return loss

    def get_tag_feat(self, tag_ids, tag_mask, shaped=False):
        if shaped is False:
            tag_ids = tag_ids.view(-1, tag_ids.shape[-1])
            tag_mask = tag_mask.view(-1, tag_mask.shape[-1])

        _, cls = self.get_text_feat(tag_ids, tag_mask, shaped=True)

        return cls