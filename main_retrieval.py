from __future__ import absolute_import
from __future__ import division
from __future__ import unicode_literals
from __future__ import print_function

import os
import time
import random
import argparse
import numpy as np
from tqdm import tqdm
import datetime
import json  # 导入json模块用于保存检索结果
from os.path import join, exists

import torch
import torch.nn.functional as F
from tvr.models.tokenization_clip import SimpleTokenizer as ClipTokenizer
from tvr.dataloaders.data_dataloaders import DATALOADER_DICT
from tvr.dataloaders.dataloader_msrvtt_retrieval import MSRVTTDataset
from tvr.models.modeling import DiCoSA, AllGather, MTECVR
from tvr.models.optimization import BertAdam
from tvr.utils.metrics import compute_metrics, tensor_text_to_video_metrics, tensor_video_to_text_sim

from tvr.utils.comm import is_main_process, synchronize
from tvr.utils.logger import setup_logger
from tvr.utils.metric_logger import MetricLogger
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import umap.umap_ as umap # Use umap.umap_ to avoid naming conflict if any

allgather = AllGather.apply

global logger
# 全局变量用于跟踪最高指标
best_t2v_orig_r1 = 0.0  # 跟踪t2v原始R@1最高值
best_t2v_qb_r1 = 0.0    # 跟踪t2v QB R@1最高值
best_t2v_dsl_r1 = 0.0   # 跟踪t2v DSL R@1最高值
best_v2t_orig_r1 = 0.0  # 跟踪v2t原始R@1最高值
best_v2t_qb_r1 = 0.0    # 跟踪v2t QB R@1最高值
best_v2t_dsl_r1 = 0.0   # 跟踪v2t DSL R@1最高值

# 在文件顶部添加全局变量
global logger
# 全局变量用于跟踪最高指标
best_t2v_orig_r1 = 0.0
best_t2v_qb_r1 = 0.0
best_t2v_dsl_r1 = 0.0
best_v2t_orig_r1 = 0.0
best_v2t_qb_r1 = 0.0
best_v2t_dsl_r1 = 0.0

def get_args(description='Disentangled Representation Learning for Text-Video Retrieval'):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--do_train", type=int, default=0, help="Whether to run training.")
    parser.add_argument("--do_eval", type=int, default=0, help="Whether to run evaluation.")

    parser.add_argument("--datatype", default="msrvtt", type=str, help="Point the dataset to finetune.")
    parser.add_argument('--anno_path', type=str, default='data/MSR-VTT/anns', help='annotation path')
    parser.add_argument('--video_path', type=str, default='data/MSR-VTT/videos', help='video path')

    parser.add_argument('--seed', type=int, default=42, help='random seed')
    parser.add_argument('--workers', default=4, type=int, help='number of data loading workers (default: 4)')
    parser.add_argument('--lr', type=float, default=1e-4, help='initial learning rate')
    parser.add_argument('--coef_lr', type=float, default=1e-3, help='coefficient for bert branch.')
    parser.add_argument("--warmup_proportion", default=0.1, type=float,
                        help="Proportion of training to perform linear learning rate warmup for. E.g., 0.1 = 10% of training.")
    parser.add_argument('--weight_decay', type=float, default=0.2, help='weight decay')
    parser.add_argument('--epochs', type=int, default=5, help='upper epoch limit')
    parser.add_argument('--batch_size', type=int, default=128, help='batch size')
    parser.add_argument('--batch_size_val', type=int, default=128, help='batch size eval')

    parser.add_argument('--max_words', type=int, default=32, help='max text token number')
    parser.add_argument('--max_frames', type=int, default=12, help='max key frames')
    parser.add_argument('--video_framerate', type=int, default=1, help='framerate to sample video frame')

    parser.add_argument("--device", default='cpu', type=str, help="cpu/cuda")
    parser.add_argument("--world_size", default=1, type=int, help="distribted training")
    parser.add_argument("--local_rank", default=0, type=int, help="distribted training")
    parser.add_argument("--distributed", default=0, type=int, help="multi machine DDP")

    parser.add_argument('--n_display', type=int, default=100, help='Information display frequence')
    parser.add_argument("--output_dir", default=None, type=str, required=True,
                        help="The output directory where the model predictions and checkpoints will be written.")

    parser.add_argument("--base_encoder", default="ViT-B/32", type=str, help="Choose a CLIP version")
    parser.add_argument('--agg_module', type=str, default="seqTransf", choices=["None", "seqLSTM", "seqTransf"],
                        help="choice a feature aggregation module for video.")
    parser.add_argument('--interaction', type=str, default='wti', help="interaction type for retrieval.")
    parser.add_argument('--num_hidden_layers', type=int, default=4)
    
    parser.add_argument('--temp', type=float, default=5)

    parser.add_argument('--center', type=int, default=8)
    
    parser.add_argument('--alpha', type=float, default=0.01)
    parser.add_argument('--beta', type=float, default=0.005)
    
    parser.add_argument("--t2v_k", default=1, type=int)
    parser.add_argument("--t2v_beta", default=70, type=float)
    parser.add_argument("--t2v_theta", default=3, type=float)
    parser.add_argument("--v2t_k", default=1, type=int)
    parser.add_argument("--v2t_beta", default=70, type=float)
    parser.add_argument("--v2t_theta", default=5, type=float)
    
    parser.add_argument("--model_name", default="MTECVR", type=str, choices=["DiCoSA", "MTECVR"], help="选择模型类型")
    parser.add_argument("--use_visual_tags", action='store_true', help="是否使用视觉标签")
    parser.add_argument("--use_textual_tags", action='store_true', help="是否使用文本标签")
    
    parser.add_argument("--init_model", default=None, type=str, required=False, help="Initial model.")
    parser.add_argument("--visual_tags_path", default="../MSRVTT/msrvtt_video_tags_new.json", type=str, required=False, help="Visual tags path.")
    parser.add_argument("--textual_tags_path", default="../MSRVTT/msrvtt_text_tags_new.json", type=str, required=False, help="Textual tags path.")

    parser.add_argument("--generate_umap", action='store_true', help="是否生成UMAP图")

    args = parser.parse_args()
    
    # 如果未指定，则根据model_name设置默认值（MTECVR默认两个都使用，DiCoSA默认都不使用）
    if args.model_name == "MTECVR":
        if not hasattr(args, 'use_visual_tags'):
            args.use_visual_tags = True
        if not hasattr(args, 'use_textual_tags'):
            args.use_textual_tags = True
    else:  # DiCoSA
        if not hasattr(args, 'use_visual_tags'):
            args.use_visual_tags = False
        if not hasattr(args, 'use_textual_tags'):
            args.use_textual_tags = False

    return args


def set_seed_logger(args):
    global logger
    # predefining random initial seeds
    random.seed(args.seed)
    os.environ['PYTHONHASHSEED'] = str(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)  # if you are using multi-GPU.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    # 检查是否使用分布式训练
    if args.distributed:
        if torch.cuda.is_available():
            torch.distributed.init_process_group(backend="nccl")
            torch.cuda.set_device(args.local_rank)
            args.device = torch.device("cuda", args.local_rank)
            args.world_size = int(os.environ["WORLD_SIZE"]) if "WORLD_SIZE" in os.environ else 1
            if torch.cuda.is_available():
                torch.distributed.barrier()
            logger.info("local_rank: {} world_size: {}".format(args.local_rank, args.world_size))
    else:
        # 单GPU模式
        args.local_rank = 0
        args.world_size = 1
        if torch.cuda.is_available():
            args.device = torch.device("cuda:0")
        else:
            args.device = torch.device("cpu")

    if args.batch_size % args.world_size != 0 or args.batch_size_val % args.world_size != 0:
        raise ValueError(
            "Invalid batch_size/batch_size_val and world_size parameter: {}%{} and {}%{}, should be == 0".format(
                args.batch_size, args.world_size, args.batch_size_val, args.world_size))

    logger.info("Effective parameters:")
    for key in sorted(args.__dict__):
        logger.info("  <<< {}: {}".format(key, args.__dict__[key]))

    return args


def build_model(args):
    if args.model_name == "DiCoSA":
        model = DiCoSA(args)
    else:  # MTECVR
        # 将标签使用标志传递给MTECVR模型
        model = MTECVR(args)
        
    if args.init_model:
        if not exists(args.init_model):
            raise FileNotFoundError
        model_state_dict = torch.load(args.init_model, map_location='cpu')
        model.load_state_dict(model_state_dict, strict=False)

    model.to(args.device)
    return model


def build_dataloader(args):
    ## ####################################
    # dataloader loading
    ## ####################################
    tokenizer = ClipTokenizer()
    assert args.datatype in DATALOADER_DICT

    assert DATALOADER_DICT[args.datatype]["test"] is not None or DATALOADER_DICT[args.datatype]["val"] is not None

    test_dataloader, test_length = None, 0
    if DATALOADER_DICT[args.datatype]["test"] is not None:
        test_dataloader, test_length = DATALOADER_DICT[args.datatype]["test"](args, tokenizer)

    if DATALOADER_DICT[args.datatype]["val"] is not None:
        val_dataloader, val_length = DATALOADER_DICT[args.datatype]["val"](args, tokenizer, subset="val")
    else:
        val_dataloader, val_length = test_dataloader, test_length

    ## report validation results if the ["test"] is None
    if test_dataloader is None:
        test_dataloader, test_length = val_dataloader, val_length

    if isinstance(test_length, int):
        logger.info("***** Running test *****")
        logger.info("  Num examples = %d", test_length)
        logger.info("  Batch size = %d", args.batch_size_val)
        logger.info("  Num steps = %d", len(test_dataloader))
        logger.info("***** Running val *****")
        logger.info("  Num examples = %d", val_length)
    elif len(test_length) == 2:
        logger.info("***** Running test *****")
        logger.info("  Num examples = %dt %dv", test_length[0], test_length[1])
        logger.info("  Batch size = %d", args.batch_size_val)
        logger.info("  Num steps = %d %d", len(test_dataloader[0]), len(test_dataloader[1]))
        logger.info("***** Running val *****")
        logger.info("  Num examples = %dt %dv", val_length[0], val_length[1])

    if args.do_train:
        train_dataloader, train_length, train_sampler = DATALOADER_DICT[args.datatype]["train"](args, tokenizer)
        logger.info("***** Running training *****")
        logger.info("  Num examples = %d", train_length)
        logger.info("  Batch size = %d", args.batch_size)
        logger.info("  Num steps = %d", len(train_dataloader) * args.epochs)
    else:
        train_dataloader, train_sampler = None, None
        
    train_dataloader0, train_length, train_sampler0 = DATALOADER_DICT[args.datatype]["train_test"](args, tokenizer)

    # 确保数据加载器提供标签数据
    if hasattr(args, 'visual_tags_path') and hasattr(args, 'textual_tags_path'):
        print(f"加载标签数据: {args.visual_tags_path}, {args.textual_tags_path}")
        # 检查文件是否存在
        if not os.path.exists(args.visual_tags_path):
            print(f"警告: 视觉标签文件不存在: {args.visual_tags_path}")
        if not os.path.exists(args.textual_tags_path):
            print(f"警告: 文本标签文件不存在: {args.textual_tags_path}")

    return test_dataloader, val_dataloader, train_dataloader, train_sampler, train_dataloader0, train_sampler0


def prep_optimizer(args, model, num_train_optimization_steps, local_rank):
    if hasattr(model, 'module'):
        model = model.module
    
    lr = args.lr  # 0.0001
    coef_lr = args.coef_lr  # 0.001
    weight_decay = args.weight_decay  # 0.2
    warmup_proportion = args.warmup_proportion
    param_optimizer = list(model.named_parameters())
    no_decay = ['bias', 'LayerNorm.bias', 'LayerNorm.weight']

    decay_param_tp = [(n, p) for n, p in param_optimizer if not any(nd in n for nd in no_decay)]
    no_decay_param_tp = [(n, p) for n, p in param_optimizer if any(nd in n for nd in no_decay)]

    decay_clip_param_tp = [(n, p) for n, p in decay_param_tp if "clip." in n]
    decay_noclip_param_tp = [(n, p) for n, p in decay_param_tp if "clip." not in n]

    no_decay_clip_param_tp = [(n, p) for n, p in no_decay_param_tp if "clip." in n]
    no_decay_noclip_param_tp = [(n, p) for n, p in no_decay_param_tp if "clip." not in n]

    optimizer_grouped_parameters = [
        {'params': [p for n, p in decay_clip_param_tp], 'weight_decay': weight_decay, 'lr': lr * coef_lr},
        {'params': [p for n, p in decay_noclip_param_tp], 'weight_decay': weight_decay},
        {'params': [p for n, p in no_decay_clip_param_tp], 'weight_decay': 0.0, 'lr': lr * coef_lr},
        {'params': [p for n, p in no_decay_noclip_param_tp], 'weight_decay': 0.0}
    ]

    scheduler = None
    
    optimizer = BertAdam(optimizer_grouped_parameters, lr=args.lr, warmup=warmup_proportion,
                            schedule='warmup_cosine', b1=0.9, b2=0.98, e=1e-6,
                            t_total=num_train_optimization_steps, weight_decay=weight_decay,
                            max_grad_norm=1.0)

    # if torch.cuda.is_available():
    #     model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank], output_device=local_rank,
    #                                                       find_unused_parameters=True)

    # 修改
    if args.distributed == 0:  # 单GPU训练
        model = model.to(args.device)
    else:  # 分布式训练
        torch.distributed.init_process_group(backend="nccl")
        model = torch.nn.parallel.DistributedDataParallel(
            model, 
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=True
        )
    return optimizer, scheduler, model


def save_model(epoch, args, model, type_name=""):
    # Only save the model it-self
    model_to_save = model.module if hasattr(model, 'module') else model
    output_model_file = join(
        args.output_dir, "pytorch_model.bin.{}{}".format("" if type_name == "" else type_name + ".", epoch))
    torch.save(model_to_save.state_dict(), output_model_file)
    logger.info("Model saved to %s", output_model_file)
    return output_model_file


def reduce_loss(loss, args):
    world_size = args.world_size
    if world_size < 2:
        return loss
    with torch.no_grad():
        torch.distributed.reduce(loss, dst=0)
        if torch.distributed.get_rank() == 0:
            # only main process gets accumulated, so only divide by
            # world_size in this case
            loss /= world_size
    return loss


def train_epoch(epoch, args, model, train_dataloader, device, n_gpu, optimizer,
                scheduler, global_step, max_steps, val_dataloader):
    global logger
    global best_score
    global meters

    torch.cuda.empty_cache()
    model.train()
    log_step = args.n_display
    total_loss = 0
    # 检查模型类型
    is_mte_cvr = isinstance(model, MTECVR) or (hasattr(model, 'module') and isinstance(model.module, MTECVR))
    print("is_mte_cvr:",is_mte_cvr)

    end = time.time()
    logit_scale = 0
    for step, batch in enumerate(train_dataloader, start=1):
        global_step += 1
        data_time = time.time() - end

        # 将所有张量移动到设备上
        batch = tuple(t.to(device=device, non_blocking=True) if isinstance(t, torch.Tensor) else t for t in batch)
        
        is_mte_cvr = isinstance(model, MTECVR) or (hasattr(model, 'module') and isinstance(model.module, MTECVR))
        
        # with torch.autograd.detect_anomaly():
        if is_mte_cvr:
            # MTECVR模型需要标签输入
            if len(batch) >= 7:  # 有标签输入
                text_ids, text_mask, video, video_mask, inds, visual_tag_ids, visual_tag_mask, textual_tag_ids, textual_tag_mask = batch
                loss, cross_modal_loss, contrastive_loss, alignment_loss = model(text_ids, text_mask, video, video_mask, inds, visual_tag_ids, visual_tag_mask, textual_tag_ids, textual_tag_mask)
            else:  # 没有标签输入
                text_ids, text_mask, video, video_mask, inds = batch[:5]
                loss, cross_modal_loss, contrastive_loss, alignment_loss = model(text_ids, text_mask, video, video_mask, inds)
            
            # 更新损失记录器
            meters.update(loss=loss.item())
            meters.update(L_S=cross_modal_loss.item())  # 跨模态损失
            meters.update(L_C=contrastive_loss.item())  # 对比损失
            meters.update(L_A=alignment_loss.item())    # 对齐损失
        else:
            # DiCoSA模型不需要标签输入
            text_ids, text_mask, video, video_mask, inds, idx = batch
            loss, uniformity_loss, alignment_loss = model(text_ids, text_mask, video, video_mask, idx, global_step)
            
            # 更新损失记录器
            meters.update(loss=loss.item())
            meters.update(E_loss=uniformity_loss.item())
            meters.update(M_loss=alignment_loss.item())
        
        if n_gpu > 1:
            # print(loss.shape)
            loss = loss.mean()  # mean() to average on multi-gpu.
            uniformity_loss = uniformity_loss.mean()
            alignment_loss = alignment_loss.mean()

        # with torch.autograd.detect_anomaly():
        loss.backward()
            
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        optimizer.step()
        
        if scheduler is not None:
            scheduler.step()  # Update learning rate schedule
        
        optimizer.zero_grad()

        # https://github.com/openai/CLIP/issues/46
        if hasattr(model, 'module'):
            torch.clamp_(model.module.clip.logit_scale.data, max=np.log(100))
            logit_scale = model.module.clip.logit_scale.exp().item()
        else:
            torch.clamp_(model.clip.logit_scale.data, max=np.log(100))
            logit_scale = model.clip.logit_scale.exp().item()

        batch_time = time.time() - end
        end = time.time()

        if is_mte_cvr:
            reduced_l = reduce_loss(loss, args)
            reduce_cross_modal_loss = reduce_loss(cross_modal_loss, args)
            reduce_contrastive_loss = reduce_loss(contrastive_loss, args)
            reduce_alignment_loss = reduce_loss(alignment_loss, args)
            meters.update(time=batch_time, data=data_time, loss=float(reduced_l),
                      L_S=float(reduce_cross_modal_loss), L_C=float(reduce_contrastive_loss), L_A=float(reduce_alignment_loss))
        else:
            reduced_l = reduce_loss(loss, args)
            reduced_uniformity_loss = reduce_loss(uniformity_loss, args)
            reduced_alignment_loss = reduce_loss(alignment_loss, args)
            meters.update(time=batch_time, data=data_time, loss=float(reduced_l),
                      E_loss=float(reduced_uniformity_loss), M_loss=float(reduced_alignment_loss))

        eta_seconds = meters.time.global_avg * (max_steps - global_step)
        eta_string = str(datetime.timedelta(seconds=int(eta_seconds)))

        if (global_step % log_step == 0 or global_step == 1) and is_main_process():
            # 修改日志格式
            log_format = [
                "eta: {eta}",
                "epoch: {epoch}/{max_epoch}",
                "iteration: {iteration}/{max_iteration}",
                "time: {time:.4f} ({time_avg:.4f})",
                "data: {data:.4f} ({data_avg:.4f})",
            ]

            if is_mte_cvr:
                # MTECVR模型的损失格式
                log_format.extend([
                    "loss: {loss:.4f} ({loss_avg:.4f})",
                    "L_S: {L_S:.4f} ({L_S_avg:.4f})",
                    "L_C: {L_C:.4f} ({L_C_avg:.4f})",
                    "L_A: {L_A:.4f} ({L_A_avg:.4f})",
                ])
            else:
                # DiCoSA模型的损失格式
                log_format.extend([
                    "loss: {loss:.4f} ({loss_avg:.4f})",
                    "E_loss: {E_loss:.4f} ({E_loss_avg:.4f})",
                    "M_loss: {M_loss:.4f} ({M_loss_avg:.4f})",
                ])

            log_format.extend([
                "lr: {lr}",
                "logit_scale: {logit_scale:.2f}",
                "max mem: {memory:.0f}",
            ])

            log_str = meters.delimiter.join(log_format)
            if(is_mte_cvr):
                logger.info(
                    log_str.format(
                        eta=eta_string,
                        epoch=epoch,
                        max_epoch=args.epochs,
                        iteration=global_step,
                        max_iteration=max_steps,
                        time=batch_time,
                        time_avg=meters.time.global_avg,
                        data=data_time,
                        data_avg=meters.data.global_avg,
                        loss=float(reduced_l),
                        loss_avg=meters.loss.global_avg,
                        L_S=float(reduce_cross_modal_loss),
                        L_S_avg=meters.L_S.global_avg,
                        L_C=float(reduce_contrastive_loss),
                        L_C_avg=meters.L_C.global_avg,
                        L_A=float(reduce_alignment_loss),
                        L_A_avg=meters.L_A.global_avg,
                        lr="/".join([str('%.9f' % itm) for itm in sorted(list(set(optimizer.get_lr())))]),
                        logit_scale=logit_scale,
                        memory=torch.cuda.max_memory_allocated() / 1024.0 / 1024.0,
                    )
                )
            else:
                logger.info(
                    log_str.format(
                        eta=eta_string,
                        epoch=epoch,
                        max_epoch=args.epochs,
                        iteration=global_step,
                        max_iteration=max_steps,
                        time=batch_time,
                        time_avg=meters.time.global_avg,
                        data=data_time,
                        data_avg=meters.data.global_avg,
                        loss=float(reduced_l),
                        loss_avg=meters.loss.global_avg,
                        E_loss=float(reduced_uniformity_loss),
                        E_loss_avg=meters.E_loss.global_avg,
                        M_loss=float(reduced_alignment_loss),
                        M_loss_avg=meters.M_loss.global_avg,
                        lr="/".join([str('%.9f' % itm) for itm in sorted(list(set(optimizer.get_lr())))]),
                        logit_scale=logit_scale,
                        memory=torch.cuda.max_memory_allocated() / 1024.0 / 1024.0,
                    )
                )

        #if global_step % (log_step * 3) == 0 or global_step == 1:
        # if global_step % (log_step * 10) == 0 or global_step == 1 :
        # if global_step % (log_step * 10) == 0 :
        # if global_step > 1250 and global_step % 125 == 0 and (global_step // 125) % 2 == 1:
        # if global_step > 5000 and global_step % 703 == 0 and global_step % 2812 !=0:
        if global_step == 1 or (global_step > 5000 and global_step % 1406 == 0 and global_step % 2812 !=0):
            R1 = eval_epoch(args, model, val_dataloader, args.device)
            if args.local_rank == 0:
                # output_model_file = save_model(epoch, args, model, type_name="step{}".format(global_step))
                if best_score <= R1:
                    best_score = R1
                    output_model_file = save_model(epoch, args, model, type_name="best")
            model.train()

    total_loss = total_loss / len(train_dataloader)
    return total_loss, global_step


def _run_on_single_gpu(args, model, t_mask_list, v_mask_list, t_feat_list, v_feat_list, cls_list,
                       train_t_mask_list, train_v_mask_list, train_t_feat_list, train_v_feat_list,
                       train_cls_list,visual_tag_feat_list=None, textual_tag_feat_list=None, 
                       train_visual_tag_feat_list=None, train_textual_tag_feat_list=None, mini_batch=16):
    # Returns list of retrieved top k videos based on the sims matrix
    def get_retrieved_videos(sims, k, theta):
        argm = np.argsort(-sims, axis=1)
        topk = argm[:,:k].reshape(-1)
        retrieved_videos, occurrence_count = np.unique(topk, return_counts=True)
        return retrieved_videos[occurrence_count>=theta]

    # Returns list of indices to normalize from sims based on videos
    def get_index_to_normalize(sims, videos):
        argm = np.argsort(-sims, axis=1)[:,0]
        result = np.array(list(map(lambda x: x in videos, argm)))
        result = np.nonzero(result)
        return result

    def qb_norm(train_test, test_test, k, beta, theta):
        retrieved_videos = get_retrieved_videos(train_test, k, theta)
        test_test_normalized = test_test
        train_test = np.exp(train_test*beta)
        test_test = np.exp(test_test*beta)

        normalizing_sum = np.sum(train_test, axis=0)
        index_for_normalizing = get_index_to_normalize(test_test, retrieved_videos)
        test_test_normalized[index_for_normalizing, :] = \
            np.divide(test_test[index_for_normalizing, :], normalizing_sum)
        return test_test_normalized
    
    # DSL策略实现函数，根据论文中描述添加
    def apply_dsl(similarity_matrix, tau_r=0.4):
        # 计算文本-视频方向的先验(沿行)
        # exp_sim_t2v = np.exp(tau_r * similarity_matrix)
        # row_sums = np.sum(exp_sim_t2v, axis=1, keepdims=True)
        # r_prior_t2v = exp_sim_t2v / row_sums
        
        # # 计算视频-文本方向的先验(沿列)
        # exp_sim_v2t = np.exp(tau_r * similarity_matrix.T)
        # col_sums = np.sum(exp_sim_v2t, axis=1, keepdims=True)
        # r_prior_v2t = exp_sim_v2t / col_sums

        # # 应用先验得到新相似度矩阵
        # t2v_dsl_matrix = r_prior_t2v * similarity_matrix
        # v2t_dsl_matrix = r_prior_v2t * similarity_matrix.T

        # return t2v_dsl_matrix, v2t_dsl_matrix
        
        # # 双向应用先验
        # corrected_matrix = np.sqrt(r_prior_t2v * (r_prior_v2t.T * similarity_matrix))

        # 官方代码
        sim_tensor_t2v = torch.from_numpy(sim_matrix).float()
        sim_tensor_t2v = sim_tensor_t2v * F.softmax(sim_tensor_t2v * tau_r, dim=0)*len(sim_tensor_t2v)
        t2v_dsl_matrix = sim_tensor_t2v.numpy()
        
        sim_tensor_v2t = torch.from_numpy(sim_matrix.T).float()
        sim_tensor_v2t = sim_tensor_v2t * F.softmax(sim_tensor_v2t * tau_r, dim=0)*len(sim_tensor_v2t)
        v2t_dsl_matrix = sim_tensor_v2t.numpy()
        return t2v_dsl_matrix, v2t_dsl_matrix
        # return corrected_matrix
    
    sim_matrix = []
    logger.info('[finish] map to main gpu')

    # 检查是否有辅助特征
    has_aux_features = (visual_tag_feat_list is not None and textual_tag_feat_list is not None)
    if has_aux_features:
        logger.info('[info] 使用辅助特征进行评估')

    batch_t_mask = torch.split(t_mask_list, mini_batch)
    batch_v_mask = torch.split(v_mask_list, mini_batch)
    batch_t_feat = torch.split(t_feat_list, mini_batch)
    batch_v_feat = torch.split(v_feat_list, mini_batch)
    batch_cls_feat = torch.split(cls_list, mini_batch)

    # 如果有辅助特征，也进行批次划分
    if has_aux_features:
        batch_visual_tag = torch.split(visual_tag_feat_list, mini_batch)
        batch_textual_tag = torch.split(textual_tag_feat_list, mini_batch)

    train_batch_t_mask = torch.split(train_t_mask_list, mini_batch)
    train_batch_v_mask = torch.split(train_v_mask_list, mini_batch)
    train_batch_t_feat = torch.split(train_t_feat_list, mini_batch)
    train_batch_v_feat = torch.split(train_v_feat_list, mini_batch)
    train_batch_cls_feat = torch.split(train_cls_list, mini_batch)

     # 如果有训练集辅助特征，也进行批次划分
    if has_aux_features and train_visual_tag_feat_list is not None and train_textual_tag_feat_list is not None:
        train_batch_visual_tag = torch.split(train_visual_tag_feat_list, mini_batch)
        train_batch_textual_tag = torch.split(train_textual_tag_feat_list, mini_batch)


    logger.info('[finish] map to main gpu')
    with torch.no_grad():        
        for idx1, (t_mask, t_feat, cls) in enumerate(zip(batch_t_mask, batch_t_feat, batch_cls_feat)):
            each_row = []

            # 获取当前批次的辅助特征（如果有）
            # if has_aux_features:
            #     # visual_tag = batch_visual_tag[idx1]
            #     textual_tag = batch_textual_tag[idx1]

            for idx2, (v_mask, v_feat,textual_tag,visual_tag) in enumerate(zip(batch_v_mask, batch_v_feat,batch_textual_tag,batch_visual_tag)):
                if has_aux_features:
                    # visual_tag = batch_visual_tag[idx1]
                    logits, _,*_tmp = model.get_similarity_logits(t_feat, cls, v_feat, t_mask, v_mask,
                    aux_text_feat=textual_tag if has_aux_features else None,
                    aux_video_feat=visual_tag if has_aux_features else None)
                else:
                    logits, _, *_tmp = model.get_similarity_logits(t_feat, cls, v_feat, t_mask, v_mask)
                each_row.append(logits.cpu().detach().numpy())
            
            each_row = np.concatenate(tuple(each_row), axis=-1)
            sim_matrix.append(each_row)
            
    sim_matrix = np.concatenate(tuple(sim_matrix), axis=0)
    
    train_test_t2v, train_test_v2t = [], []
    
    with torch.no_grad():
        for idx1, (t_mask, t_feat, cls) in enumerate(zip(train_batch_t_mask, train_batch_t_feat, train_batch_cls_feat)):
            each_row = []

            # # 获取训练集当前批次的辅助特征（如果有）
            # if has_aux_features and train_textual_tag_feat_list is not None:
            #     # train_visual_tag = train_batch_visual_tag[idx1]
            #     train_textual_tag = train_batch_textual_tag[idx1]

            for idx2, (v_mask, v_feat,textual_tag,visual_tag) in enumerate(zip(batch_v_mask, batch_v_feat,batch_textual_tag,batch_visual_tag)):
                # 使用辅助特征计算相似度（如果有）
                if has_aux_features:
                    # visual_tag = batch_visual_tag[idx1]
                    logits,_, *_tmp = model.get_similarity_logits(t_feat, cls, v_feat, t_mask, v_mask,
                    aux_text_feat=textual_tag if has_aux_features else None,
                    aux_video_feat=visual_tag if has_aux_features else None)
                else:
                    logits, _, *_tmp = model.get_similarity_logits(t_feat, cls, v_feat, t_mask, v_mask)
                
                logits = logits.cpu().detach().numpy()
                each_row.append(logits)
            each_row = np.concatenate(tuple(each_row), axis=-1)
            train_test_t2v.append(each_row)
    train_test_t2v = np.concatenate(tuple(train_test_t2v), axis=0)
    
    with torch.no_grad():
        for idx1, (t_mask, t_feat, cls) in enumerate(zip(batch_t_mask, batch_t_feat, batch_cls_feat)):
            each_row = []

            # # 获取测试集当前批次的辅助特征（如果有）
            # if has_aux_features:
            #     # visual_tag = batch_visual_tag[idx1]
            #     textual_tag = batch_textual_tag[idx1]

            for idx2, (v_mask, v_feat,textual_tag,visual_tag) in enumerate(zip(train_batch_v_mask, train_batch_v_feat,train_batch_textual_tag,train_batch_visual_tag)):
                if has_aux_features:
                    # train_visual_tag = train_batch_visual_tag[idx1]
                    logits, _,*_tmp = model.get_similarity_logits(t_feat, cls, v_feat, t_mask, v_mask,
                    aux_text_feat=textual_tag if has_aux_features else None,
                    aux_video_feat=visual_tag if has_aux_features else None)
                else:
                    logits, _, *_tmp = model.get_similarity_logits(t_feat, cls, v_feat, t_mask, v_mask)

                logits = logits.cpu().detach().numpy()
                each_row.append(logits)
            each_row = np.concatenate(tuple(each_row), axis=-1)
            train_test_v2t.append(each_row)
    train_test_v2t = np.concatenate(tuple(train_test_v2t), axis=0)

    # 应用DSL策略
    # dsl_sim_matrix = apply_dsl(sim_matrix.copy(), tau_r=args.temp)
    t2v_dsl_matrix , v2t_dsl_matrix = apply_dsl(sim_matrix.copy())
    
    t2v_normalized = qb_norm(train_test_t2v.copy(), sim_matrix.copy(), args.t2v_k, args.t2v_beta, args.t2v_theta)
    v2t_normalized = qb_norm(train_test_v2t.T.copy(), sim_matrix.T.copy(), args.v2t_k, args.v2t_beta, args.v2t_theta)
    
    return sim_matrix, t2v_dsl_matrix, v2t_dsl_matrix, t2v_normalized, v2t_normalized

def _run_on_single_gpu_DiCoSA(args, model, t_mask_list, v_mask_list, t_feat_list, v_feat_list, cls_list,
                       train_t_mask_list, train_v_mask_list, train_t_feat_list, train_v_feat_list,
                       train_cls_list, mini_batch=16):
    # Returns list of retrieved top k videos based on the sims matrix
    def get_retrieved_videos(sims, k, theta):
        argm = np.argsort(-sims, axis=1)
        topk = argm[:,:k].reshape(-1)
        retrieved_videos, occurrence_count = np.unique(topk, return_counts=True)
        return retrieved_videos[occurrence_count>=theta]

    # Returns list of indices to normalize from sims based on videos
    def get_index_to_normalize(sims, videos):
        argm = np.argsort(-sims, axis=1)[:,0]
        result = np.array(list(map(lambda x: x in videos, argm)))
        result = np.nonzero(result)
        return result

    def qb_norm(train_test, test_test, k, beta, theta):
        retrieved_videos = get_retrieved_videos(train_test, k, theta)
        test_test_normalized = test_test
        train_test = np.exp(train_test*beta)
        test_test = np.exp(test_test*beta)

        normalizing_sum = np.sum(train_test, axis=0)
        index_for_normalizing = get_index_to_normalize(test_test, retrieved_videos)
        test_test_normalized[index_for_normalizing, :] = \
            np.divide(test_test[index_for_normalizing, :], normalizing_sum)
        return test_test_normalized
    
    # DSL策略实现函数，根据论文中描述添加
    def apply_dsl(similarity_matrix, tau_r=0.4):
        """
        应用DSL策略来纠正相似度矩阵
        Args:
            similarity_matrix: 原始相似度矩阵
            tau_r: 温度超参数，用于平滑梯度，默认为5.0
        
        Returns:
            corrected_matrix: 经过DSL策略修正的相似度矩阵
        """
        # # 计算先验ri,j
        # # ri,j = exp(τr·S(vi,tj)) / sum_j exp(τr·S(vi,tj))
        # exp_sim = np.exp(tau_r * similarity_matrix)
        # row_sums = np.sum(exp_sim, axis=1, keepdims=True)
        # r_prior = exp_sim / row_sums
        
        # # 应用先验来修正相似度矩阵
        # # Ŝ(vj,ti) = ri,j·S(vj,ti)
        # corrected_matrix = r_prior * similarity_matrix
        
        # return corrected_matrix
        sim_tensor_t2v = torch.from_numpy(sim_matrix).float()
        sim_tensor_t2v = sim_tensor_t2v * F.softmax(sim_tensor_t2v * tau_r, dim=0)*len(sim_tensor_t2v)
        t2v_dsl_matrix = sim_tensor_t2v.numpy()
        
        sim_tensor_v2t = torch.from_numpy(sim_matrix.T).float()
        sim_tensor_v2t = sim_tensor_v2t * F.softmax(sim_tensor_v2t * tau_r, dim=0)*len(sim_tensor_v2t)
        v2t_dsl_matrix = sim_tensor_v2t.numpy()
        return t2v_dsl_matrix, v2t_dsl_matrix
    
    sim_matrix = []
    logger.info('[finish] map to main gpu')

    batch_t_mask = torch.split(t_mask_list, mini_batch)
    batch_v_mask = torch.split(v_mask_list, mini_batch)
    batch_t_feat = torch.split(t_feat_list, mini_batch)
    batch_v_feat = torch.split(v_feat_list, mini_batch)
    batch_cls_feat = torch.split(cls_list, mini_batch)
    
    train_batch_t_mask = torch.split(train_t_mask_list, mini_batch)
    train_batch_v_mask = torch.split(train_v_mask_list, mini_batch)
    train_batch_t_feat = torch.split(train_t_feat_list, mini_batch)
    train_batch_v_feat = torch.split(train_v_feat_list, mini_batch)
    train_batch_cls_feat = torch.split(train_cls_list, mini_batch)

    logger.info('[finish] map to main gpu')
    with torch.no_grad():        
        for idx1, (t_mask, t_feat, cls) in enumerate(zip(batch_t_mask, batch_t_feat, batch_cls_feat)):
            each_row = []
            for idx2, (v_mask, v_feat) in enumerate(zip(batch_v_mask, batch_v_feat)):
                logits, *_tmp = model.get_similarity_logits(t_feat, cls, v_feat, t_mask, v_mask)
                each_row.append(logits.cpu().detach().numpy())
            each_row = np.concatenate(tuple(each_row), axis=-1)
            sim_matrix.append(each_row)
            
    sim_matrix = np.concatenate(tuple(sim_matrix), axis=0)
    
    train_test_t2v, train_test_v2t = [], []
    
    with torch.no_grad():
        for idx1, (t_mask, t_feat, cls) in enumerate(zip(train_batch_t_mask, train_batch_t_feat, train_batch_cls_feat)):
            each_row = []
            for idx2, (v_mask, v_feat) in enumerate(zip(batch_v_mask, batch_v_feat)):
                logits, _, *_tmp = model.get_similarity_logits(t_feat, cls, v_feat, t_mask, v_mask)
                logits = logits.cpu().detach().numpy()
                each_row.append(logits)
            each_row = np.concatenate(tuple(each_row), axis=-1)
            train_test_t2v.append(each_row)
    train_test_t2v = np.concatenate(tuple(train_test_t2v), axis=0)
    
    with torch.no_grad():
        for idx1, (t_mask, t_feat, cls) in enumerate(zip(batch_t_mask, batch_t_feat, batch_cls_feat)):
            each_row = []
            for idx2, (v_mask, v_feat) in enumerate(zip(train_batch_v_mask, train_batch_v_feat)):
                logits, _, *_tmp = model.get_similarity_logits(t_feat, cls, v_feat, t_mask, v_mask)
                logits = logits.cpu().detach().numpy()
                each_row.append(logits)
            each_row = np.concatenate(tuple(each_row), axis=-1)
            train_test_v2t.append(each_row)
    train_test_v2t = np.concatenate(tuple(train_test_v2t), axis=0)
    
    # 应用DSL策略
    # dsl_sim_matrix = apply_dsl(sim_matrix.copy(), tau_r=args.temp)
    t2v_dsl_matrix, v2t_dsl_matrix = apply_dsl(sim_matrix.copy())
    
    # 应用QB归一化策略
    t2v_normalized = qb_norm(train_test_t2v.copy(), sim_matrix.copy(), args.t2v_k, args.t2v_beta, args.t2v_theta)
    v2t_normalized = qb_norm(train_test_v2t.T.copy(), sim_matrix.T.copy(), args.v2t_k, args.v2t_beta, args.v2t_theta)
    
    # 返回原始矩阵、DSL修正矩阵以及QB归一化矩阵
    # return sim_matrix, dsl_sim_matrix, t2v_normalized, v2t_normalized
    return sim_matrix,t2v_dsl_matrix, v2t_dsl_matrix, t2v_normalized, v2t_normalized


def eval_epoch(args, model, test_dataloader, device):
    global train_dataloader0
    global train_sampler0
    global best_t2v_orig_r1, best_v2t_orig_r1, best_t2v_qb_r1, best_v2t_qb_r1, best_t2v_dsl_r1, best_v2t_dsl_r1
    # logger.info(f"开始评估,参数为: {args}")
    
    if hasattr(model, 'module'):
        model = model.module.to(device)
    else:
        model = model.to(device)

    # #################################################################
    ## below variables are used to multi-sentences retrieval
    # multi_sentence_: important tag for eval
    # cut_off_points: used to tag the label when calculate the metric
    # sentence_num: used to cut the sentence representation
    # video_num: used to cut the video representation
    # #################################################################
    multi_sentence_ = False
    cut_off_points_, sentence_num_, video_num_ = [], -1, -1
    if hasattr(test_dataloader.dataset, 'multi_sentence_per_video') \
            and test_dataloader.dataset.multi_sentence_per_video:
        multi_sentence_ = True
        cut_off_points_ = test_dataloader.dataset.cut_off_points
        sentence_num_ = test_dataloader.dataset.sentence_num
        video_num_ = test_dataloader.dataset.video_num
        cut_off_points_ = [itm - 1 for itm in cut_off_points_]
        
    if multi_sentence_:
        logger.warning("Eval under the multi-sentence per video clip setting.")
        logger.warning("sentence num: {}, video num: {}".format(sentence_num_, video_num_))

    model.eval()
    # ----------------------------
    # 1. cache the features
    # ----------------------------
    batch_mask_t, batch_mask_v, batch_feat_t, batch_feat_v, ids_t, ids_v = [], [], [], [], [], []
    batch_cls = []
    tran_cls, train_t, train_v, train_mask_t, train_mask_v = [], [], [], [], []

    batch_mask_train_t, batch_mask_train_v, batch_feat_train_t, batch_feat_train_v, ids_train_t, ids_train_v = [], [], [], [], [], []
    batch_train_cls = []

    # 辅助特征列表
    batch_visual_tag_feat, batch_textual_tag_feat = [], []
    # 训练集辅助特征
    batch_train_visual_tag_feat, batch_train_textual_tag_feat = [], []

    # 检查模型类型并相应处理
    is_mte_cvr = isinstance(model, MTECVR) or (hasattr(model, 'module') and isinstance(model.module, MTECVR))
    
    # 存储查询文本与视频ID的映射
    query_info = []
    video_id_mapping = {}
    dataset_info = {}
    
    # 如果处于独立评估模式，则提前获取数据集信息
    if args.do_eval == 1:
        # 记录数据集信息
        dataset_info = {
            "dataset_name": args.datatype,
            "multi_sentence": multi_sentence_,
            "total_items": len(test_dataloader.dataset)
        }
        
        # 获取更详细的数据集信息
        try:
            test_dataset_info = extract_dataset_info(test_dataloader.dataset)
            dataset_info["detailed_info"] = test_dataset_info
        except Exception as e:
            logger.warning(f"Failed to extract detailed dataset info: {e}")
        
        # 尝试从不同的数据集类型中获取数据
        try:
            # 收集测试数据集中的视频ID和文本
            if hasattr(test_dataloader.dataset, 'sentences_dict'):
                # 对于MSRVTT和类似数据集
                sentences_dict = test_dataloader.dataset.sentences_dict
                video_dict = test_dataloader.dataset.video_dict if hasattr(test_dataloader.dataset, 'video_dict') else {}
                
                # 记录视频ID映射
                for vid in video_dict:
                    video_id_mapping[vid] = {
                        "path": video_dict[vid],
                        "id": vid
                    }
                
                # 记录查询信息
                for idx in range(len(test_dataloader.dataset)):
                    if idx in sentences_dict:
                        video_id, caption = sentences_dict[idx]
                        # 对于不同格式的caption进行处理
                        if isinstance(caption, tuple) and len(caption) > 0:
                            caption_text = caption[0]  # 假设第一个元素是文本
                        else:
                            caption_text = str(caption)
                        
                        query_info.append({
                            "idx": idx,
                            "video_id": video_id,
                            "caption": caption_text
                        })
            # 如果有iter2video_pairs_dict属性（如DiDeMo数据集）
            elif hasattr(test_dataloader.dataset, 'iter2video_pairs_dict'):
                pairs_dict = test_dataloader.dataset.iter2video_pairs_dict
                video_dict = test_dataloader.dataset.video_dict if hasattr(test_dataloader.dataset, 'video_dict') else {}
                
                # 记录视频ID映射
                for vid in video_dict:
                    video_id_mapping[vid] = {
                        "path": video_dict[vid],
                        "id": vid
                    }
                
                # 记录查询信息
                for idx in range(len(test_dataloader.dataset)):
                    if idx in pairs_dict:
                        video_id, sub_id = pairs_dict[idx]
                        query_info.append({
                            "idx": idx,
                            "video_id": video_id,
                            "sub_id": sub_id,
                            "caption": f"Segment_{sub_id}_of_{video_id}"
                        })
            # 只有video_dict属性
            elif hasattr(test_dataloader.dataset, 'video_dict'):
                video_dict = test_dataloader.dataset.video_dict
                # 记录视频ID映射
                for vid in video_dict:
                    video_id_mapping[vid] = {
                        "path": video_dict[vid],
                        "id": vid
                    }
                
                # 直接使用视频ID列表创建查询信息
                video_ids = list(video_dict.keys())
                for idx, vid in enumerate(video_ids):
                    if idx < len(test_dataloader.dataset):
                        query_info.append({
                            "idx": idx,
                            "video_id": vid,
                            "caption": f"Video_{vid}"
                        })
        except Exception as e:
            logger.warning(f"Error getting dataset info: {e}")
        
        # 如果未能获取到足够的查询信息，创建默认映射
        if len(query_info) < len(test_dataloader.dataset):
            for i in range(len(query_info), len(test_dataloader.dataset)):
                query_info.append({
                    "idx": i,
                    "video_id": f"video_{i}",
                    "caption": f"Query_{i}"
                })
    
    with torch.no_grad():
        logger.info('[start] extract train feature')
        # 尝试从训练数据加载器中获取视频ID信息
        if args.do_eval == 1 and train_dataloader0 is not None:
            try:
                if hasattr(train_dataloader0.dataset, 'video_dict'):
                    train_video_dict = train_dataloader0.dataset.video_dict
                    # 记录训练集视频ID映射
                    for vid in train_video_dict:
                        if vid not in video_id_mapping:
                            video_id_mapping[vid] = {
                                "path": train_video_dict[vid],
                                "id": vid,
                                "is_train": True
                            }
            except Exception as e:
                logger.warning(f"Error getting train dataset info: {e}")
        
        for bid, batch in enumerate(train_dataloader0):
            batch = tuple(t.to(device) for t in batch)
            
            
            if is_mte_cvr and len(batch) >= 7:
                text_ids, text_mask, video, video_mask, inds, visual_tag_ids, visual_tag_mask, textual_tag_ids, textual_tag_mask = batch
                aux_video_feat = model.get_tag_feat(visual_tag_ids, visual_tag_mask)
                aux_text_feat = model.get_tag_feat(textual_tag_ids, textual_tag_mask)
                batch_train_visual_tag_feat.append(aux_video_feat)
                batch_train_textual_tag_feat.append(aux_text_feat)
                # text_ids, text_mask, video, video_mask, inds, _, _, _, _ = batch
            else:
                text_ids, text_mask, video, video_mask, inds, _ = batch
            
            video_mask = video_mask.view(-1, video_mask.shape[-1])
            text_feat, video_feat, cls = model.get_text_video_feat(text_ids, text_mask, video, video_mask)

            ids_train_t.append(inds)
            batch_mask_train_t.append(text_mask)
            batch_mask_train_v.append(video_mask)
            batch_feat_train_t.append(text_feat)
            batch_feat_train_v.append(video_feat)
            batch_train_cls.append(cls)
            print("{}/{}\r".format(bid, len(train_dataloader0)), end="")

        ids_train_t = allgather(torch.cat(ids_train_t, dim=0), args).squeeze()
        batch_mask_train_t = allgather(torch.cat(batch_mask_train_t, dim=0), args)
        batch_mask_train_v = allgather(torch.cat(batch_mask_train_v, dim=0), args)
        batch_feat_train_t = allgather(torch.cat(batch_feat_train_t, dim=0), args)
        batch_feat_train_v = allgather(torch.cat(batch_feat_train_v, dim=0), args)
        batch_train_cls = allgather(torch.cat(batch_train_cls, dim=0), args)

        # 收集辅助特征（如果有）
        if batch_train_visual_tag_feat and batch_train_textual_tag_feat:
            batch_train_visual_tag_feat = allgather(torch.cat(batch_train_visual_tag_feat, dim=0), args)
            batch_train_textual_tag_feat = allgather(torch.cat(batch_train_textual_tag_feat, dim=0), args)
        else:
            batch_train_visual_tag_feat = None
            batch_train_textual_tag_feat = None
    

        logger.info('[finish] extract train feature')
                
        tic = time.time()
        if multi_sentence_:  # multi-sentences retrieval means: one clip has two or more descriptions.
            total_video_num = 0
            logger.info('[start] extract text+video feature')
            for batch in tqdm(test_dataloader):
                batch = tuple(t.to(device) for t in batch)
                
                # 检查模型类型并相应处理
                is_mte_cvr = isinstance(model, MTECVR) or (hasattr(model, 'module') and isinstance(model.module, MTECVR))
                
                if is_mte_cvr and len(batch) >= 7:
                    text_ids, text_mask, video, video_mask, inds, visual_tag_ids, visual_tag_mask, textual_tag_ids, textual_tag_mask= batch
                    # text_ids, text_mask, video, video_mask, inds, _, _, _, _ = batch
                    aux_video_feat = model.get_tag_feat(visual_tag_ids, visual_tag_mask)
                    aux_text_feat = model.get_tag_feat(textual_tag_ids, textual_tag_mask)
                    # 保存标签特征
                    batch_visual_tag_feat.append(aux_video_feat)
                    batch_textual_tag_feat.append(aux_text_feat)
                else:
                    text_ids, text_mask, video, video_mask, inds, _ = batch
                
                text_feat, video_feat, cls = model.get_text_video_feat(text_ids, text_mask, video, video_mask)
                ids_t.append(inds)
                batch_mask_t.append(text_mask)
                batch_feat_t.append(text_feat)
                batch_cls.append(cls)

                video_feat = model.get_video_feat(video, video_mask)
                batch_mask_v.append(video_mask)
                batch_feat_v.append(video_feat)

                total_video_num += video.shape[0]

            ids_t = torch.cat(ids_t, dim=0).squeeze()
            batch_mask_t = torch.cat(batch_mask_t, dim=0)
            batch_mask_v = torch.cat(batch_mask_v, dim=0)
            batch_feat_t = torch.cat(batch_feat_t, dim=0)
            batch_feat_v = torch.cat(batch_feat_v, dim=0)
            batch_cls = torch.cat(batch_cls, dim=0)

            # 连接辅助特征（如果有）
            if batch_visual_tag_feat and batch_textual_tag_feat:
                batch_visual_tag_feat = torch.cat(batch_visual_tag_feat, dim=0)
                batch_textual_tag_feat = torch.cat(batch_textual_tag_feat, dim=0)

            _batch_feat_v, _batch_mask_v = [], []
            _batch_visual_tag_feat, _batch_textual_tag_feat = [], []
            for i in range(len(ids_t)):
                if ids_t[i] in cut_off_points_:
                    _batch_feat_v.append(batch_feat_v[i])
                    _batch_mask_v.append(batch_mask_v[i])

                    # 处理辅助特征
                    if batch_visual_tag_feat and batch_textual_tag_feat:
                        _batch_visual_tag_feat.append(batch_visual_tag_feat[i])
                        _batch_textual_tag_feat.append(batch_textual_tag_feat[i])

            batch_feat_v = torch.stack(_batch_feat_v, dim=0)
            batch_mask_v = torch.stack(_batch_mask_v, dim=0)

            # 处理辅助特征
            if _batch_visual_tag_feat and _batch_textual_tag_feat:
                batch_visual_tag_feat = torch.stack(_batch_visual_tag_feat, dim=0)
                batch_textual_tag_feat = torch.stack(_batch_textual_tag_feat, dim=0)

            logger.info('[finish] extract text+video feature')
        else:
            logger.info('[start] extract text+video feature')
            for batch in tqdm(test_dataloader):
                batch = tuple(t.to(device) for t in batch)
                
                # 检查模型类型并相应处理
                is_mte_cvr = isinstance(model, MTECVR) or (hasattr(model, 'module') and isinstance(model.module, MTECVR))
                
                if is_mte_cvr and len(batch) >= 7:
                    text_ids, text_mask, video, video_mask, inds, visual_tag_ids, visual_tag_mask, textual_tag_ids, textual_tag_mask = batch
                    aux_video_feat = model.get_tag_feat(visual_tag_ids, visual_tag_mask)
                    aux_text_feat = model.get_tag_feat(textual_tag_ids, textual_tag_mask)
                    # 保存标签特征
                    batch_visual_tag_feat.append(aux_video_feat)
                    batch_textual_tag_feat.append(aux_text_feat)
                    # text_ids, text_mask, video, video_mask, inds, _, _, _, _ = batch
                else:
                    text_ids, text_mask, video, video_mask, inds, _ = batch
                
                text_feat, video_feat, cls = model.get_text_video_feat(text_ids, text_mask, video, video_mask)
                ids_t.append(inds)
                batch_mask_t.append(text_mask)
                batch_mask_v.append(video_mask)
                batch_feat_t.append(text_feat)
                batch_feat_v.append(video_feat)
                batch_cls.append(cls)
            ids_t = allgather(torch.cat(ids_t, dim=0), args).squeeze()
            batch_mask_t = allgather(torch.cat(batch_mask_t, dim=0), args)
            batch_mask_v = allgather(torch.cat(batch_mask_v, dim=0), args)
            batch_feat_t = allgather(torch.cat(batch_feat_t, dim=0), args)
            batch_feat_v = allgather(torch.cat(batch_feat_v, dim=0), args)
            batch_cls = allgather(torch.cat(batch_cls, dim=0), args)

            # 收集辅助特征（如果有）
            if is_mte_cvr:
                batch_visual_tag_feat = allgather(torch.cat(batch_visual_tag_feat, dim=0), args)
                batch_textual_tag_feat = allgather(torch.cat(batch_textual_tag_feat, dim=0), args)

            batch_mask_t[ids_t] = batch_mask_t.clone()
            batch_mask_v[ids_t] = batch_mask_v.clone()
            batch_feat_t[ids_t] = batch_feat_t.clone()
            batch_feat_v[ids_t] = batch_feat_v.clone()
            batch_cls[ids_t] = batch_cls.clone()

            # 重新排序辅助特征
            if is_mte_cvr:
                batch_visual_tag_feat[ids_t] = batch_visual_tag_feat.clone()
                batch_textual_tag_feat[ids_t] = batch_textual_tag_feat.clone()

            batch_mask_t = batch_mask_t[:ids_t.max() + 1, ...]
            batch_mask_v = batch_mask_v[:ids_t.max() + 1, ...]
            batch_feat_t = batch_feat_t[:ids_t.max() + 1, ...]
            batch_feat_v = batch_feat_v[:ids_t.max() + 1, ...]
            batch_cls = batch_cls[:ids_t.max() + 1, ...]

            # 截断辅助特征
            if is_mte_cvr:
                batch_visual_tag_feat = batch_visual_tag_feat[:ids_t.max() + 1, ...]
                batch_textual_tag_feat = batch_textual_tag_feat[:ids_t.max() + 1, ...]
                

            logger.info('[finish] extract text+video feature')

    toc1 = time.time()

    logger.info('{} {} {} {}'.format(len(batch_mask_t), len(batch_mask_v), len(batch_feat_t), len(batch_feat_v)))
    # ----------------------------------
    # 2. calculate the similarity
    # ----------------------------------
    logger.info('[start] calculate the similarity')
    logger.info('[debug] 打印变量详细信息')
    logger.info(f'batch_mask_t 形状: {batch_mask_t.shape}, 类型: {batch_mask_t.dtype}, 设备: {batch_mask_t.device}')
    logger.info(f'batch_mask_v 形状: {batch_mask_v.shape}, 类型: {batch_mask_v.dtype}, 设备: {batch_mask_v.device}')
    logger.info(f'batch_feat_t 形状: {batch_feat_t.shape}, 类型: {batch_feat_t.dtype}, 设备: {batch_feat_t.device}')
    logger.info(f'batch_feat_v 形状: {batch_feat_v.shape}, 类型: {batch_feat_v.dtype}, 设备: {batch_feat_v.device}')
    logger.info(f'batch_cls 形状: {batch_cls.shape}, 类型: {batch_cls.dtype}, 设备: {batch_cls.device}')

    # 打印辅助特征信息（如果有）
    if is_mte_cvr:
        logger.info(f'batch_visual_tag_feat 形状: {batch_visual_tag_feat.shape}, 类型: {batch_visual_tag_feat.dtype}, 设备: {batch_visual_tag_feat.device}')
        logger.info(f'batch_textual_tag_feat 形状: {batch_textual_tag_feat.shape}, 类型: {batch_textual_tag_feat.dtype}, 设备: {batch_textual_tag_feat.device}')

    logger.info(f'batch_mask_train_t 形状: {batch_mask_train_t.shape}, 类型: {batch_mask_train_t.dtype}, 设备: {batch_mask_train_t.device}')
    logger.info(f'batch_mask_train_v 形状: {batch_mask_train_v.shape}, 类型: {batch_mask_train_v.dtype}, 设备: {batch_mask_train_v.device}')
    logger.info(f'batch_feat_train_t 形状: {batch_feat_train_t.shape}, 类型: {batch_feat_train_t.dtype}, 设备: {batch_feat_train_t.device}')
    logger.info(f'batch_feat_train_v 形状: {batch_feat_train_v.shape}, 类型: {batch_feat_train_v.dtype}, 设备: {batch_feat_train_v.device}')
    logger.info(f'batch_train_cls 形状: {batch_train_cls.shape}, 类型: {batch_train_cls.dtype}, 设备: {batch_train_cls.device}')

    # 打印训练集辅助特征信息（如果有）
    if is_mte_cvr:
        logger.info(f'batch_train_visual_tag_feat 形状: {batch_train_visual_tag_feat.shape}, 类型: {batch_train_visual_tag_feat.dtype}, 设备: {batch_train_visual_tag_feat.device}')
        logger.info(f'batch_train_textual_tag_feat 形状: {batch_train_textual_tag_feat.shape}, 类型: {batch_train_textual_tag_feat.dtype}, 设备: {batch_train_textual_tag_feat.device}')

    # 打印一些样本值
    logger.info(f'batch_mask_t 样本: {batch_mask_t[0, :5]}')
    logger.info(f'batch_mask_v 样本: {batch_mask_v[0, :5]}')
    logger.info(f'batch_feat_t 样本: {batch_feat_t[0, 0, :5]}')
    logger.info(f'batch_feat_v 样本: {batch_feat_v[0, 0, :5]}')
    logger.info(f'batch_cls 样本: {batch_cls[0, :5]}')

    # 检查是否有NaN或无穷大值
    logger.info(f'batch_feat_t 是否有NaN: {torch.isnan(batch_feat_t).any()}')
    logger.info(f'batch_feat_v 是否有NaN: {torch.isnan(batch_feat_v).any()}')
    logger.info(f'batch_cls 是否有NaN: {torch.isnan(batch_cls).any()}')
    with torch.no_grad():     
        if is_mte_cvr:   
            sim_matrix0, t2v_dsl_matrix, v2t_dsl_matrix, t2v_sim_matrix, v2t_sim_matrix = _run_on_single_gpu(args, model, batch_mask_t, batch_mask_v, batch_feat_t, batch_feat_v, batch_cls, batch_mask_train_t, batch_mask_train_v, batch_feat_train_t, batch_feat_train_v, batch_train_cls, batch_visual_tag_feat, batch_textual_tag_feat, 
                batch_train_visual_tag_feat, batch_train_textual_tag_feat)
        else:
            sim_matrix0, t2v_dsl_matrix, v2t_dsl_matrix, t2v_sim_matrix, v2t_sim_matrix = _run_on_single_gpu_DiCoSA(args, model, batch_mask_t, batch_mask_v, batch_feat_t, batch_feat_v, batch_cls, batch_mask_train_t, batch_mask_train_v, batch_feat_train_t, batch_feat_train_v, batch_train_cls)
        logger.info('[end] calculate the similarity')

        toc2 = time.time()
        logger.info('[start] compute_metrics')
        if multi_sentence_:  
            logger.info("before reshape, sim matrix size: {} x {}".format(t2v_sim_matrix.shape[0], t2v_sim_matrix.shape[1]))
            cut_off_points2len_ = [itm + 1 for itm in cut_off_points_]
            max_length = max([e_ - s_ for s_, e_ in zip([0] + cut_off_points2len_[:-1], cut_off_points2len_)])
            
            # 处理原始相似度矩阵
            sim_matrix0_new = []
            for s_, e_ in zip([0] + cut_off_points2len_[:-1], cut_off_points2len_):
                sim_matrix0_new.append(np.concatenate((sim_matrix0[s_:e_],
                                                    np.full((max_length - e_ + s_, sim_matrix0.shape[1]), -np.inf)),
                                                    axis=0))
            sim_matrix0_new = np.stack(tuple(sim_matrix0_new), axis=0)
            
            # 处理DSL相似度矩阵
            dsl_sim_matrix_new = []
            for s_, e_ in zip([0] + cut_off_points2len_[:-1], cut_off_points2len_):
                dsl_sim_matrix_new.append(np.concatenate((dsl_sim_matrix[s_:e_],
                                                    np.full((max_length - e_ + s_, dsl_sim_matrix.shape[1]), -np.inf)),
                                                    axis=0))
            dsl_sim_matrix_new = np.stack(tuple(dsl_sim_matrix_new), axis=0)
            
            # 处理t2v相似度矩阵
            t2v_sim_matrix_new = []
            for s_, e_ in zip([0] + cut_off_points2len_[:-1], cut_off_points2len_):
                t2v_sim_matrix_new.append(np.concatenate((t2v_sim_matrix[s_:e_],
                                                    np.full((max_length - e_ + s_, t2v_sim_matrix.shape[1]), -np.inf)),
                                                    axis=0))
            t2v_sim_matrix_new = np.stack(tuple(t2v_sim_matrix_new), axis=0)

            # 处理v2t相似度矩阵
            v2t_sim_matrix = v2t_sim_matrix.T
            v2t_sim_matrix_new = []
            for s_, e_ in zip([0] + cut_off_points2len_[:-1], cut_off_points2len_):
                v2t_sim_matrix_new.append(np.concatenate((v2t_sim_matrix[s_:e_],
                                                    np.full((max_length - e_ + s_, v2t_sim_matrix.shape[1]), -np.inf)),
                                                    axis=0))
            v2t_sim_matrix_new = np.stack(tuple(v2t_sim_matrix_new), axis=0)

            logger.info("after reshape, sim matrix size: {} x {} x {}".
                        format(t2v_sim_matrix_new.shape[0], t2v_sim_matrix_new.shape[1], t2v_sim_matrix_new.shape[2]))

            # 计算原始相似度矩阵的指标
            tv_metrics_orig = compute_metrics(sim_matrix0_new)
            vt_metrics_orig = compute_metrics(sim_matrix0_new.transpose(0, 2, 1))
            
            # 计算DSL矩阵的指标 
            tv_metrics_dsl = compute_metrics(dsl_sim_matrix_new)
            vt_metrics_dsl = compute_metrics(dsl_sim_matrix_new.transpose(0, 2, 1))
            
            # 计算QB归一化后的指标
            tv_metrics = compute_metrics(t2v_sim_matrix_new)
            vt_metrics = compute_metrics(v2t_sim_matrix_new.T)
        else:
            logger.info("sim matrix size: {}, {}".format(sim_matrix0.shape[0], sim_matrix0.shape[1]))
            
            # 计算原始相似度矩阵的指标
            tv_metrics_orig = compute_metrics(sim_matrix0)
            vt_metrics_orig = compute_metrics(sim_matrix0.T)
            
            # 计算DSL矩阵的指标 
            tv_metrics_dsl = compute_metrics(t2v_dsl_matrix)
            vt_metrics_dsl = compute_metrics(v2t_dsl_matrix)
       
            

            
            # 计算QB归一化后的指标
            tv_metrics = compute_metrics(t2v_sim_matrix)
            vt_metrics = compute_metrics(v2t_sim_matrix)
            
            logger.info('\t Length-T: {}, Length-V:{}'.format(len(sim_matrix0), len(sim_matrix0[0])))

            # 如果是独立评估模式(do_eval=1)，记录并保存查询-结果对及其排名
            if args.do_eval == 1:
                # 创建保存结果的目录
                results_dir = os.path.join(args.output_dir, "retrieval_results") 
                os.makedirs(results_dir, exist_ok=True)
                
                # 准备简化的评估结果
                simple_results = {
                    "dataset": args.datatype,
                    "queries": []
                }
                
                # 为每种方法创建单独的结果对象
                detailed_results = {
                    "original": {"dataset": args.datatype, "queries": []},
                    "dsl": {"dataset": args.datatype, "queries": []},
                    "qb": {"dataset": args.datatype, "queries": []}
                }
                
                # 处理评估结果
                if multi_sentence_:
                    # 多句子评估场景下的处理
                    for i, sim_matrix in enumerate([sim_matrix0_new, dsl_sim_matrix_new, t2v_sim_matrix_new]):
                        result_type = ["original", "dsl", "qb"][i]
                        logger.info(f"Processing {result_type} multi-sentence results")
                        
                        # 遍历视频和句子
                        for vid_idx in range(sim_matrix.shape[0]):  # 视频索引
                            # 获取视频ID
                            video_id = f"video_{vid_idx}"
                            if vid_idx < len(query_info):
                                video_id = query_info[vid_idx]["video_id"]
                            
                            for sent_idx in range(sim_matrix.shape[1]):  # 句子索引
                                # 检查是否是填充的无效句子
                                if np.isinf(sim_matrix[vid_idx, sent_idx, 0]):
                                    continue
                                    
                                # 计算当前句子对所有视频的相似度排名
                                sim_scores = sim_matrix[vid_idx, sent_idx]
                                ranked_indices = np.argsort(-sim_scores)
                                
                                # 找到正确视频的排名（对角线元素）
                                correct_rank = np.where(ranked_indices == vid_idx)[0][0] + 1  # +1使排名从1开始
                                
                                # 获取句子描述
                                caption = f"Sentence_{sent_idx}_for_Video_{video_id}"
                                
                                # 保存简化结果
                                simple_results["queries"].append({
                                    "type": result_type,
                                    "caption": caption,
                                    "video_id": video_id,
                                    "rank": int(correct_rank)
                                })
                                
                                # 获取排名前十的视频ID和分数
                                top10_indices = ranked_indices[:10]
                                top10_videos = []
                                for idx in top10_indices:
                                    vid = f"video_{idx}"
                                    if idx < len(query_info):
                                        vid = query_info[idx]["video_id"]
                                    top10_videos.append({
                                        "video_id": vid,
                                        "similarity": float(sim_scores[idx])
                                    })
                                
                                # 保存详细结果
                                detailed_results[result_type]["queries"].append({
                                    "caption": caption,
                                    "video_id": video_id,
                                    "correct_rank": int(correct_rank),
                                    "top10_videos": top10_videos
                                })
                else:
                    # 常规评估场景下的处理
                    for i, sim_matrix in enumerate([sim_matrix0, t2v_dsl_matrix, t2v_sim_matrix]):
                        result_type = ["original", "dsl", "qb"][i]
                        logger.info(f"Processing {result_type} results")
                        
                        # 对于每个查询，获取所有视频的相似度排名
                        for query_idx in range(sim_matrix.shape[0]):
                            # 计算当前查询的排名情况
                            sim_scores = sim_matrix[query_idx]
                            # 对相似度分数进行排序，获取索引
                            ranked_indices = np.argsort(-sim_scores)
                            
                            # 获取正确视频的排名
                            correct_idx = query_idx  # 对角线元素通常是正确匹配
                            correct_rank = np.where(ranked_indices == correct_idx)[0][0] + 1  # +1使排名从1开始
                            
                            # 获取查询信息
                            video_id = f"video_{query_idx}"
                            caption = f"Query_{query_idx}"
                            if query_idx < len(query_info):
                                video_id = query_info[query_idx]["video_id"]
                                caption = query_info[query_idx]["caption"]
                            
                            # 将结果添加到列表中
                            simple_results["queries"].append({
                                "type": result_type,
                                "caption": caption,
                                "video_id": video_id,
                                "rank": int(correct_rank)
                            })
                            
                            # 获取排名前十的视频ID和分数
                            top10_indices = ranked_indices[:10]
                            top10_videos = []
                            for idx in top10_indices:
                                vid = f"video_{idx}"
                                if idx < len(query_info):
                                    vid = query_info[idx]["video_id"]
                                top10_videos.append({
                                    "video_id": vid,
                                    "similarity": float(sim_scores[idx])
                                })
                            
                            # 保存详细结果
                            detailed_results[result_type]["queries"].append({
                                "caption": caption,
                                "video_id": video_id,
                                "correct_rank": int(correct_rank),
                                "top10_videos": top10_videos
                            })
                
                # 保存结果到JSON文件
                timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                output_file = os.path.join(results_dir, f"retrieval_results_{timestamp}.json")
                
                # 保存原始简化结果文件
                try:
                    with open(output_file, 'w') as f:
                        json.dump(simple_results, f, indent=2)
                    logger.info(f"简化检索结果保存到 {output_file}")
                except Exception as e:
                    logger.error(f"Error saving results: {e}")
                
                # 保存每种方法的详细结果到单独文件
                for method, results in detailed_results.items():
                    method_output_file = os.path.join(results_dir, f"retrieval_results_{method}_{timestamp}.json")
                    try:
                        with open(method_output_file, 'w') as f:
                            json.dump(results, f, indent=2)
                        logger.info(f"{method.upper()} 方法详细检索结果保存到 {method_output_file}")
                    except Exception as e:
                        logger.error(f"Error saving {method} results: {e}")

        logger.info('[end] compute_metrics')

        toc3 = time.time()
        logger.info("time profile: feat {:.1f}s match {:.5f}s metrics {:.5f}s".format(toc1 - tic, toc2 - toc1, toc3 - toc2))

        # <<<<---- 添加 UMAP 生成调用 ---->>>>
        if args.generate_umap and is_main_process(): # 只在主进程生成UMAP图
            try:
                # 注意：确保传递正确的特征变量
                # batch_cls 是文本的CLS特征
                # batch_feat_v 是视频的序列特征
                # batch_textual_tag_feat 和 batch_visual_tag_feat 是标签特征 (如果存在)
                # 根据 is_mte_cvr 决定传递哪些特征
                _textual_tag_feat = batch_textual_tag_feat if is_mte_cvr and args.use_textual_tags and batch_textual_tag_feat is not None else None
                _visual_tag_feat = batch_visual_tag_feat if is_mte_cvr and args.use_visual_tags and batch_visual_tag_feat is not None else None

                # 获取训练集特征
                _train_textual_tag_feat = batch_train_textual_tag_feat if is_mte_cvr and args.use_textual_tags and batch_train_textual_tag_feat is not None else None
                _train_visual_tag_feat = batch_train_visual_tag_feat if is_mte_cvr and args.use_visual_tags and batch_train_visual_tag_feat is not None else None

                # 为测试集和训练集生成UMAP图
                generate_umap_plots(
                    model,                  # 传递模型实例
                    batch_cls,              # 测试集文本特征 (CLS)
                    batch_feat_v,           # 测试集视频特征 (序列)
                    batch_mask_v,           # 测试集视频掩码 (用于聚合)
                    _textual_tag_feat,      # 测试集文本标签特征 (如果有且使用)
                    _visual_tag_feat,       # 测试集视觉标签特征 (如果有且使用)
                    batch_train_cls,        # 训练集文本特征 (CLS)
                    batch_feat_train_v,     # 训练集视频特征 (序列)
                    batch_mask_train_v,     # 训练集视频掩码 (用于聚合)
                    _train_textual_tag_feat,# 训练集文本标签特征 (如果有且使用)
                    _train_visual_tag_feat, # 训练集视觉标签特征 (如果有且使用)
                    args.center,            # K 值 (概念数量)
                    args.output_dir,        # 输出目录
                    args.use_visual_tags if hasattr(args, 'use_visual_tags') else False, # 传递标签使用标志
                    args.use_textual_tags if hasattr(args, 'use_textual_tags') else False
                )
            except Exception as e:
                logger.error(f"生成 UMAP 图时出错: {e}")
                import traceback
                traceback.print_exc() # 打印详细错误信息

        # <<<<---- 结束添加 ---->>>>

        # 输出原始相似度矩阵的指标
        logger.info("原始相似度矩阵指标 (不使用任何策略):")
        logger.info("Text-to-Video: R@1: {:.1f} - R@5: {:.1f} - R@10: {:.1f} - R@50: {:.1f} - Median R: {:.1f} - Mean R: {:.1f}".
                    format(tv_metrics_orig['R1'], tv_metrics_orig['R5'], tv_metrics_orig['R10'], tv_metrics_orig['R50'], tv_metrics_orig['MR'], tv_metrics_orig['MeanR']))
        logger.info("Video-to-Text: R@1: {:.1f} - R@5: {:.1f} - R@10: {:.1f} - R@50: {:.1f} - Median R: {:.1f} - Mean R: {:.1f}".
                    format(vt_metrics_orig['R1'], vt_metrics_orig['R5'], vt_metrics_orig['R10'], vt_metrics_orig['R50'], vt_metrics_orig['MR'], vt_metrics_orig['MeanR']))

        # 输出QB归一化后的指标
        logger.info("QB归一化后的指标:")
        logger.info("Text-to-Video: R@1: {:.1f} - R@5: {:.1f} - R@10: {:.1f} - R@50: {:.1f} - Median R: {:.1f} - Mean R: {:.1f}".
                    format(tv_metrics['R1'], tv_metrics['R5'], tv_metrics['R10'], tv_metrics['R50'], tv_metrics['MR'], tv_metrics['MeanR']))
        logger.info("Video-to-Text: R@1: {:.1f} - R@5: {:.1f} - R@10: {:.1f} - R@50: {:.1f} - Median R: {:.1f} - Mean R: {:.1f}".
                    format(vt_metrics['R1'], vt_metrics['R5'], vt_metrics['R10'], vt_metrics['R50'], vt_metrics['MR'], vt_metrics['MeanR']))

        # 输出DSL矩阵的指标
        logger.info("DSL策略的指标:")
        logger.info("Text-to-Video: R@1: {:.1f} - R@5: {:.1f} - R@10: {:.1f} - R@50: {:.1f} - Median R: {:.1f} - Mean R: {:.1f}".
                    format(tv_metrics_dsl['R1'], tv_metrics_dsl['R5'], tv_metrics_dsl['R10'], tv_metrics_dsl['R50'], tv_metrics_dsl['MR'], tv_metrics_dsl['MeanR']))
        logger.info("Video-to-Text: R@1: {:.1f} - R@5: {:.1f} - R@10: {:.1f} - R@50: {:.1f} - Median R: {:.1f} - Mean R: {:.1f}".
                    format(vt_metrics_dsl['R1'], vt_metrics_dsl['R5'], vt_metrics_dsl['R10'], vt_metrics_dsl['R50'], vt_metrics_dsl['MR'], vt_metrics_dsl['MeanR']))
        
        # 更新最高指标值
        best_t2v_orig_r1 = max(best_t2v_orig_r1, tv_metrics_orig['R1'])
        best_v2t_orig_r1 = max(best_v2t_orig_r1, vt_metrics_orig['R1'])
        best_t2v_qb_r1 = max(best_t2v_qb_r1, tv_metrics['R1'])
        best_v2t_qb_r1 = max(best_v2t_qb_r1, vt_metrics['R1'])
        best_t2v_dsl_r1 = max(best_t2v_dsl_r1, tv_metrics_dsl['R1'])
        best_v2t_dsl_r1 = max(best_v2t_dsl_r1, vt_metrics_dsl['R1'])

        # 打印当前最高指标
        logger.info("=" * 50)
        logger.info("当前最高 R@1 指标:")
        logger.info("Text-to-Video: 原始 R@1: {:.1f}, QB R@1: {:.1f}, DSL R@1: {:.1f}".format(
            best_t2v_orig_r1, best_t2v_qb_r1, best_t2v_dsl_r1))
        logger.info("Video-to-Text: 原始 R@1: {:.1f}, QB R@1: {:.1f}, DSL R@1: {:.1f}".format(
            best_v2t_orig_r1, best_v2t_qb_r1, best_v2t_dsl_r1))
        logger.info("=" * 50)

        # 返回原始相似度矩阵的R1指标作为主要评估指标
        return tv_metrics_orig['R1']


def generate_umap_plots(model, test_cls_feat, test_video_feat, test_video_mask, 
                    test_textual_tag_feat, test_visual_tag_feat, 
                    train_cls_feat, train_video_feat, train_video_mask,
                    train_textual_tag_feat, train_visual_tag_feat,
                    K, output_dir, use_visual_tags, use_textual_tags):
    """
    生成并保存文本和视频概念的UMAP图，同时处理训练集和测试集数据。
    
    对于MTECVR模型：生成4张图（2张训练集 + 2张测试集）
    - 训练集基本概念图（只有文本和视觉）
    - 训练集全部概念图（包含文本、视觉、文本标签、视觉标签）
    - 测试集基本概念图（只有文本和视觉）
    - 测试集全部概念图（包含文本、视觉、文本标签、视觉标签）
    
    对于DiCoSA模型：生成2张图（1张训练集 + 1张测试集）
    - 训练集概念图
    - 测试集概念图

    Args:
        model: MTECVR或DiCoSA模型实例。
        test_cls_feat: 测试集文本的CLS特征 [N, D]。
        test_video_feat: 测试集视频帧特征 [N, S, D]。
        test_video_mask: 测试集视频掩码 [N, S]。
        test_textual_tag_feat: 测试集文本标签特征 [N, D]，仅MTECVR使用。
        test_visual_tag_feat: 测试集视觉标签特征 [N, D]，仅MTECVR使用。
        train_cls_feat: 训练集文本的CLS特征 [N, D]。
        train_video_feat: 训练集视频帧特征 [N, S, D]。
        train_video_mask: 训练集视频掩码 [N, S]。
        train_textual_tag_feat: 训练集文本标签特征 [N, D]，仅MTECVR使用。
        train_visual_tag_feat: 训练集视觉标签特征 [N, D]，仅MTECVR使用。
        K: 概念数量。
        output_dir: 保存UMAP图的目录。
        use_visual_tags: 是否使用视觉标签，仅MTECVR使用。
        use_textual_tags: 是否使用文本标签，仅MTECVR使用。
    """
    logger.info("开始生成 UMAP 图...")
    model_unwrapped = model.module if hasattr(model, 'module') else model

    # 检测模型类型
    is_mte_cvr = isinstance(model_unwrapped, MTECVR) 
    is_dicosa = isinstance(model_unwrapped, DiCoSA) and not is_mte_cvr

    if not (is_mte_cvr or is_dicosa):
        logger.warning(f"当前模型类型 {type(model_unwrapped).__name__} 不支持生成UMAP图，跳过。")
        return

    # 记录模型类型供日志使用
    model_type = "MTECVR" if is_mte_cvr else "DiCoSA"
    logger.info(f"检测到模型类型: {model_type}")

    # 确保模型在CPU上，并且是基础模型（非DDP包装）
    original_device = next(model_unwrapped.parameters()).device # 记录原始设备
    model_unwrapped.cpu() # 移动到CPU处理，避免显存问题

    # 处理测试集数据
    logger.info("处理测试集数据...")
    test_data = process_dataset_features(
        model_unwrapped, test_cls_feat, test_video_feat, test_video_mask,
        test_textual_tag_feat, test_visual_tag_feat, K,
        is_mte_cvr, is_dicosa, use_textual_tags, use_visual_tags
    )
    
    # 处理训练集数据
    logger.info("处理训练集数据...")
    train_data = process_dataset_features(
        model_unwrapped, train_cls_feat, train_video_feat, train_video_mask,
        train_textual_tag_feat, train_visual_tag_feat, K,
        is_mte_cvr, is_dicosa, use_textual_tags, use_visual_tags
    )

    # 为不同数据集生成UMAP图
    if is_mte_cvr:
        # MTECVR: 测试集和训练集各生成2张图
        
        # 测试集基本概念图
        generate_umap_figure(
            test_data['base_features_list'], 
            test_data['base_labels_list'], 
            test_data['base_modalities_list'], 
            K, 
            output_dir, 
            f"umap_{model_type}_test_base_concepts_{K}.png",
            ""  # 不显示标题
        )
        
        # 测试集全部概念图
        generate_umap_figure(
            test_data['all_features_list'], 
            test_data['all_labels_list'], 
            test_data['all_modalities_list'], 
            K, 
            output_dir, 
            f"umap_{model_type}_test_all_concepts_{K}.png",
            ""  # 不显示标题
        )
        
        # 训练集基本概念图
        generate_umap_figure(
            train_data['base_features_list'], 
            train_data['base_labels_list'], 
            train_data['base_modalities_list'], 
            K, 
            output_dir, 
            f"umap_{model_type}_train_base_concepts_{K}.png",
            ""  # 不显示标题
        )
        
        # 训练集全部概念图
        generate_umap_figure(
            train_data['all_features_list'], 
            train_data['all_labels_list'], 
            train_data['all_modalities_list'], 
            K, 
            output_dir, 
            f"umap_{model_type}_train_all_concepts_{K}.png",
            ""  # 不显示标题
        )
    
    elif is_dicosa:
        # DiCoSA: 测试集和训练集各生成1张图
        
        # 测试集概念图
        generate_umap_figure(
            test_data['all_features_list'], 
            test_data['all_labels_list'], 
            test_data['all_modalities_list'], 
            K, 
            output_dir, 
            f"umap_{model_type}_test_concepts_{K}.png",
            ""  # 不显示标题
        )
        
        # 训练集概念图
        generate_umap_figure(
            train_data['all_features_list'], 
            train_data['all_labels_list'], 
            train_data['all_modalities_list'], 
            K, 
            output_dir, 
            f"umap_{model_type}_train_concepts_{K}.png",
            ""  # 不显示标题
        )

    # 将模型移回原来的设备
    model_unwrapped.to(original_device)
    logger.info("UMAP图生成完成")

def process_dataset_features(model, cls_feat, video_feat, video_mask, textual_tag_feat, visual_tag_feat, K, 
                            is_mte_cvr, is_dicosa, use_textual_tags, use_visual_tags):
    """
    处理数据集特征，提取出用于绘制UMAP图的概念特征。
    
    Args:
        model: 模型实例
        cls_feat: 文本的CLS特征
        video_feat: 视频帧特征
        video_mask: 视频掩码
        textual_tag_feat: 文本标签特征
        visual_tag_feat: 视觉标签特征
        K: 概念数量
        is_mte_cvr: 是否为MTECVR模型
        is_dicosa: 是否为DiCoSA模型
        use_textual_tags: 是否使用文本标签
        use_visual_tags: 是否使用视觉标签
        
    Returns:
        包含所有提取特征的字典
    """
    # 将特征转为numpy
    cls_feat_np = cls_feat.cpu().numpy()
    video_feat_np = video_feat.cpu().numpy()
    video_mask_np = video_mask.cpu().numpy()
    
    # 仅对MTECVR处理标签特征
    if is_mte_cvr:
        if use_textual_tags and textual_tag_feat is not None:
            textual_tag_feat_np = textual_tag_feat.cpu().numpy()
        else:
            textual_tag_feat_np = None
        if use_visual_tags and visual_tag_feat is not None:
            visual_tag_feat_np = visual_tag_feat.cpu().numpy()
        else:
            visual_tag_feat_np = None
    
    # 聚合视频特征 (使用掩码进行平均池化)
    video_mask_expanded = np.expand_dims(video_mask_np, axis=-1)
    video_feat_masked = video_feat_np * video_mask_expanded
    video_feat_aggregated = np.sum(video_feat_masked, axis=1) / (np.sum(video_mask_np, axis=1, keepdims=True) + 1e-9)

    # 为MTECVR模型创建两个单独的特征列表
    # 1. 只包含文本和视觉概念
    base_features_list = []
    base_labels_list = []
    base_modalities_list = []
    
    # 2. 包含所有概念（文本、视觉、标签）
    all_features_list = []
    all_labels_list = []
    all_modalities_list = []

    with torch.no_grad(): # 确保在torch.no_grad()下操作
        if is_mte_cvr:
            # === MTECVR模型 ===
            # 1. 分解文本概念
            text_concepts_torch = model.disentangle_concepts(torch.from_numpy(cls_feat_np).float().cpu(), model.W_t)
            for k in range(K):
                concept_k_np = text_concepts_torch[k].numpy()
                # 同时添加到基本列表和全部列表
                base_features_list.append(concept_k_np)
                base_labels_list.extend([f"Concept {k+1}"] * concept_k_np.shape[0])
                base_modalities_list.extend(["Textual"] * concept_k_np.shape[0])
                
                all_features_list.append(concept_k_np)
                all_labels_list.extend([f"Concept {k+1}"] * concept_k_np.shape[0])
                all_modalities_list.extend(["Textual"] * concept_k_np.shape[0])

            # 2. 分解视频概念
            video_concepts_torch = model.disentangle_concepts(torch.from_numpy(video_feat_aggregated).float().cpu(), model.W_v)
            for k in range(K):
                concept_k_np = video_concepts_torch[k].numpy()
                # 同时添加到基本列表和全部列表
                base_features_list.append(concept_k_np)
                base_labels_list.extend([f"Concept {k+1}"] * concept_k_np.shape[0])
                base_modalities_list.extend(["Visual"] * concept_k_np.shape[0])
                
                all_features_list.append(concept_k_np)
                all_labels_list.extend([f"Concept {k+1}"] * concept_k_np.shape[0])
                all_modalities_list.extend(["Visual"] * concept_k_np.shape[0])

            # 3. 分解文本标签概念 (可选) - 只添加到全部列表
            if use_textual_tags and textual_tag_feat_np is not None:
                textual_tag_concepts_torch = model.disentangle_concepts(torch.from_numpy(textual_tag_feat_np).float().cpu(), model.W_at)
                for k in range(K):
                    concept_k_np = textual_tag_concepts_torch[k].numpy()
                    all_features_list.append(concept_k_np)
                    all_labels_list.extend([f"Concept {k+1}"] * concept_k_np.shape[0])
                    all_modalities_list.extend(["Textual Tag"] * concept_k_np.shape[0])

            # 4. 分解视觉标签概念 (可选) - 只添加到全部列表
            if use_visual_tags and visual_tag_feat_np is not None:
                visual_tag_concepts_torch = model.disentangle_concepts(torch.from_numpy(visual_tag_feat_np).float().cpu(), model.W_av)
                for k in range(K):
                    concept_k_np = visual_tag_concepts_torch[k].numpy()
                    all_features_list.append(concept_k_np)
                    all_labels_list.extend([f"Concept {k+1}"] * concept_k_np.shape[0])
                    all_modalities_list.extend(["Visual Tag"] * concept_k_np.shape[0])
        
        elif is_dicosa:
            # === DiCoSA模型 ===
            # DiCoSA模型没有显式的disentangle_concepts方法
            # 我们需要直接从视频和文本特征构建概念
            
            # 获取模型的center值（K值）
            center = model.config.center
            
            # 1. 处理文本CLS特征
            # 将文本特征reshape为[batch, K, dim/K]形式，每个K对应一个概念
            text_feat_torch = torch.from_numpy(cls_feat_np).float().cpu()
            text_feat_reshaped = text_feat_torch.view(text_feat_torch.size(0), center, -1)
            # 对每个概念分别处理
            for k in range(center):
                concept_k = text_feat_reshaped[:, k, :].numpy()
                all_features_list.append(concept_k)
                all_labels_list.extend([f"Concept {k+1}"] * concept_k.shape[0])
                all_modalities_list.extend(["Textual"] * concept_k.shape[0])
            
            # 2. 处理视频特征
            # 将聚合后的视频特征reshape为[batch, K, dim/K]形式
            video_feat_torch = torch.from_numpy(video_feat_aggregated).float().cpu()
            video_feat_reshaped = video_feat_torch.view(video_feat_torch.size(0), center, -1)
            # 对每个概念分别处理
            for k in range(center):
                concept_k = video_feat_reshaped[:, k, :].numpy()
                all_features_list.append(concept_k)
                all_labels_list.extend([f"Concept {k+1}"] * concept_k.shape[0])
                all_modalities_list.extend(["Visual"] * concept_k.shape[0])
    
    return {
        'base_features_list': base_features_list,
        'base_labels_list': base_labels_list,
        'base_modalities_list': base_modalities_list,
        'all_features_list': all_features_list,
        'all_labels_list': all_labels_list,
        'all_modalities_list': all_modalities_list
    }

def generate_umap_figure(features_list, labels_list, modalities_list, K, output_dir, filename, title):
    """
    根据提供的特征、标签和模态生成UMAP图并保存。
    
    Args:
        features_list: 特征列表，每个元素是一个numpy数组 [N, D]
        labels_list: 概念标签列表，长度与特征总数相同
        modalities_list: 模态标签列表，长度与特征总数相同
        K: 概念数量
        output_dir: 输出目录
        filename: 输出文件名
        title: 图表标题，为空字符串则不显示标题
    """
    # 将所有特征合并为一个大的Numpy数组
    if not features_list:
        logger.warning("没有可用于 UMAP 的特征，跳过绘图。")
        return

    features_np = np.concatenate(features_list, axis=0)
    logger.info(f"总特征数量: {features_np.shape[0]}, 特征维度: {features_np.shape[1]}")

    # 应用 UMAP，优化参数使结果更紧凑
    logger.info(f"应用 UMAP 降维 (用于{filename})...")
    reducer = umap.UMAP(
                        n_neighbors=200,    # 较大的邻居数量使全局结构更加保留
                        min_dist=0.4,      # 适中的最小距离使聚类之间更近
                        n_components=2,
                        metric='cosine',   # 余弦距离适合嵌入空间
                        spread=0.4,        # 较小的spread值使聚类间距离缩小
                        random_state=42,
                        verbose=True)
    embedding = reducer.fit_transform(features_np)
    logger.info("UMAP 降维完成.")

    # 创建 DataFrame 用于绘图
    df = pd.DataFrame({
        'UMAP Component 1': embedding[:, 0],
        'UMAP Component 2': embedding[:, 1],
        'Concept': labels_list,
        'Modality': modalities_list
    })

    # 使用 Seaborn 绘图
    logger.info(f"开始绘制图像 {filename}...")
    plt.style.use('seaborn-v0_8-whitegrid') # 使用一种不错的样式
    
    # 调整图形的高宽比为正方形(1:1)
    plt.figure(figsize=(10, 10))

    # 定义标记样式 (确保包含所有可能出现的Modality)
    possible_modalities = df['Modality'].unique()
    default_markers = ['o', 'X', '^', 's', 'p', '*', 'h', 'D']
    markers = {modality: default_markers[i % len(default_markers)] for i, modality in enumerate(possible_modalities)}

    # 使用更鲜艳的颜色方案和更大的点尺寸
    scatter_plot = sns.scatterplot(
        data=df,
        x='UMAP Component 1',
        y='UMAP Component 2',
        hue='Concept',          # 用颜色区分概念
        style='Modality',       # 用形状区分模态
        markers=markers,        # 指定形状
        palette=sns.color_palette("husl", K), # 使用更鲜艳的颜色
        s=60,                   # 增大标记大小提高可见性
        alpha=0.8               # 增加不透明度
    )

    # 如果有标题，才设置标题
    if title:
        plt.title(title, fontsize=16)
    
    plt.xlabel('UMAP Component 1', fontsize=12)
    plt.ylabel('UMAP Component 2', fontsize=12)

    # 确保坐标轴等比例，使图形不变形
    ax = plt.gca()
    ax.set_aspect('equal')
    
    # 计算数据范围并设置相等的横纵轴范围
    x_min, x_max = df['UMAP Component 1'].min(), df['UMAP Component 1'].max()
    y_min, y_max = df['UMAP Component 2'].min(), df['UMAP Component 2'].max()
    
    # 计算坐标轴范围
    x_range = x_max - x_min
    y_range = y_max - y_min
    max_range = max(x_range, y_range)
    
    # 确保X轴和Y轴范围一致（使用最大范围的1.1倍作为边界）
    x_center = (x_min + x_max) / 2
    y_center = (y_min + y_max) / 2
    plt.xlim(x_center - max_range * 0.55, x_center + max_range * 0.55)
    plt.ylim(y_center - max_range * 0.55, y_center + max_range * 0.55)

    # 改进图例显示，确保显示完整
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0.0, ncol=1)
    
    # 调整布局以适应图例和保持方形图形区域
    plt.tight_layout(rect=[0, 0, 0.85, 1])

    # 保存图像
    umap_output_path = os.path.join(output_dir, filename)
    plt.savefig(umap_output_path, dpi=300, bbox_inches='tight')
    logger.info(f"UMAP 图已保存到: {umap_output_path}")
    plt.close() # 关闭图形，释放内存

def main():
    global logger
    global best_score
    global meters
    global train_dataloader0
    global train_sampler0
    global best_t2v_orig_r1, best_v2t_orig_r1, best_t2v_qb_r1, best_v2t_qb_r1, best_t2v_dsl_r1, best_v2t_dsl_r1

    meters = MetricLogger(delimiter="  ")
    args = get_args()
    if not exists(args.output_dir):
        os.makedirs(args.output_dir, exist_ok=True)
    logger = setup_logger('tvr', args.output_dir, args.local_rank)

    args = set_seed_logger(args)

    model = build_model(args)

    test_dataloader, val_dataloader, train_dataloader, train_sampler, train_dataloader0, train_sampler0 = build_dataloader(args)
    ## ####################################
    # train and eval
    ## ####################################
    if args.do_train:
        tic = time.time()
        max_steps = len(train_dataloader) * args.epochs
        # _max_steps = len(train_dataloader) * 5
        # optimizer, scheduler, model = prep_optimizer(args, model, _max_steps, args.local_rank)
        optimizer, scheduler, model = prep_optimizer(args, model, max_steps, args.local_rank)

        best_score = 0.00001
        best_output_model_file = "None"
        global_step = 0
        for epoch in range(args.epochs):
            if train_sampler is not None: train_sampler.set_epoch(epoch)
            synchronize()
            torch.cuda.empty_cache()
            tr_loss, global_step = train_epoch(epoch, args, model, train_dataloader,
                                               args.device, args.world_size, optimizer,
                                               scheduler, global_step, max_steps, val_dataloader)
            torch.cuda.empty_cache()
            R1 = eval_epoch(args, model, val_dataloader, args.device)
            torch.cuda.empty_cache()
            synchronize()

            if args.local_rank == 0:
                output_model_file = save_model(epoch, args, model, type_name="")

                if best_score <= R1:
                    best_score = R1
                    best_output_model_file = output_model_file
                    torch.save(model.module.state_dict() if hasattr(model, 'module') else model.state_dict(),
                               'best.pth')
                logger.info("The best model is: {}, the R1 is: {:.4f}".format(best_output_model_file, best_score))
            synchronize()
        toc = time.time() - tic
        training_time = time.strftime("%Hh %Mmin %Ss", time.gmtime(toc))
        logger.info("*" * 20 + '\n' + f'training finished with {training_time}' + "*" * 20 + '\n')

        # test on the best checkpoint
        if hasattr(model, 'module'):
            model = model.module  # 只有在模型是DDP时才获取基础模型
            
        if args.local_rank == 0:
            # 加载最佳模型
            state_dict = torch.load('best.pth', map_location='cpu')
            model.load_state_dict(state_dict, strict=False)
            
        # 如果需要分布式评估
        if args.distributed:
            model = torch.nn.parallel.DistributedDataParallel(
                model, 
                device_ids=[args.local_rank],
                find_unused_parameters=True
            )

        torch.cuda.empty_cache()
        eval_epoch(args, model, test_dataloader, args.device)
        synchronize()

    elif args.do_eval:
        # 直接评估时不需要处理module
        eval_epoch(args, model, test_dataloader, args.device)


# 添加辅助函数，用于从数据集中提取文本和视频信息
def extract_dataset_info(dataset, max_items=1000):
    """
    从数据集中提取文本和视频信息
    
    Args:
        dataset: 数据集对象
        max_items: 最大提取数量，避免数据集过大导致内存问题
        
    Returns:
        dict: 包含数据集信息的字典
    """
    dataset_info = {
        "type": dataset.__class__.__name__,
        "size": len(dataset),
        "text_samples": [],
        "video_samples": []
    }
    
    # 提取文本样本
    try:
        if hasattr(dataset, 'sentences_dict'):
            # MSRVTT 类型数据集
            count = 0
            for idx, item in dataset.sentences_dict.items():
                if count >= max_items:
                    break
                video_id, caption = item
                if isinstance(caption, tuple) and len(caption) > 0:
                    caption = caption[0]
                dataset_info["text_samples"].append({
                    "idx": idx,
                    "video_id": video_id,
                    "text": str(caption)
                })
                count += 1
        elif hasattr(dataset, 'iter2video_pairs_dict'):
            # DiDeMo 类型数据集
            count = 0
            for idx, (video_id, sub_id) in dataset.iter2video_pairs_dict.items():
                if count >= max_items:
                    break
                dataset_info["text_samples"].append({
                    "idx": idx,
                    "video_id": video_id,
                    "sub_id": sub_id
                })
                count += 1
    except Exception as e:
        dataset_info["text_extraction_error"] = str(e)
    
    # 提取视频信息
    try:
        if hasattr(dataset, 'video_dict'):
            # 提取视频样本信息
            count = 0
            for video_id, path in dataset.video_dict.items():
                if count >= max_items:
                    break
                dataset_info["video_samples"].append({
                    "video_id": video_id,
                    "path": path
                })
                count += 1
    except Exception as e:
        dataset_info["video_extraction_error"] = str(e)
    
    return dataset_info


if __name__ == "__main__":
    main()
