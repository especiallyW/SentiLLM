import os
import json
import dataclasses

import torch
import torch.nn as nn
import torch.nn.functional as F

from datasets.create_dataset import MOSIDataset, MOSEIDataset, CHSIMSData, CHSIMSV2Data


# --- Utility functions ---
def print_trainable_params(model: nn.Module):
    """
    Print which parameters are frozen vs trainable and summary.
    """
    total = 0
    trainable = 0
    print("Parameter status:")
    for name, param in model.named_parameters():
        num = param.numel()
        total += num
        if param.requires_grad:
            trainable += num
            status = "trainable"
        else:
            status = "frozen"
        print(f"  {name}: {status}, shape={tuple(param.shape)}")
    print(f"Total params: {total}")
    print(f"Trainable params: {trainable} ({trainable / total:.2%})")


def init_logger(cfg):
    from loguru import logger
    if not os.path.exists(cfg.training.logging_dir):
        os.makedirs(cfg.training.logging_dir)
    logger.remove(handler_id=None)  # remove default logger
    logger.add(f"{cfg.training.logging_dir}/{cfg.data.data_name}.log", level="INFO")
    logger.info(cfg)
    return logger


def write_logging(logging_dir, cfg):
    """Saving config yaml to json file"""
    os.makedirs(logging_dir, exist_ok=True)
    with open(f"{logging_dir}/config.json", "w") as f:
        json.dump(dataclasses.asdict(cfg), f, indent=2)


def multimodal_collator(batch):
    """Collate function for multimodal batch processing"""
    name = batch[0]['name']

    if name in ['mosi', 'mosei']:
        audio = torch.stack([item['audio'].clone().detach() for item in batch])
        video = torch.stack([item['vision'].clone().detach() for item in batch])
        # Audio Mask: all is 1
        audio_attention_mask = torch.ones((audio.shape[0], audio.shape[1]), dtype=torch.long)  # (B, T)
        video_attention_mask = torch.ones((video.shape[0], video.shape[1]), dtype=torch.long)  # (B, T)

        return {
            'ids': [item['id'] for item in batch],
            'audio': audio,
            'video': video,
            'input_ids': torch.cat([item['input_ids'] for item in batch], dim=0),
            'audio_attention_mask': audio_attention_mask,
            'video_attention_mask': video_attention_mask,
            'attention_mask': torch.cat([item['attention_mask'] for item in batch], dim=0),
            'labels': torch.tensor([item['labels'] for item in batch])
        }

    elif name in ['iemocap']:
        # Video Mask: all is 1
        video = torch.stack([item['vision'].clone().detach() for item in batch])
        video_attention_mask = torch.ones((video.shape[0], video.shape[1]), dtype=torch.long)  # (B, T)

        target_len = 350
        audio_list = []
        mask_list = []

        for item in batch:
            a = item['audio'].clone().detach()
            cur_len = a.shape[0]

            if cur_len >= target_len:
                processed_a = a[:target_len]
                mask = torch.ones(target_len, dtype=torch.long)
            else:
                pad_len = target_len - cur_len
                processed_a = F.pad(a, (0, 0, 0, pad_len))
                mask = torch.zeros(target_len, dtype=torch.long)
                mask[:cur_len] = 1

            audio_list.append(processed_a)
            mask_list.append(mask)

        audio = torch.stack(audio_list)
        audio_attention_mask = torch.stack(mask_list)

        return {
            'ids': [item['id'] for item in batch],
            'audio': audio,
            'video': video,
            'input_ids': torch.cat([item['input_ids'] for item in batch], dim=0),
            'audio_attention_mask': audio_attention_mask,
            'video_attention_mask': video_attention_mask,
            'attention_mask': torch.cat([item['attention_mask'] for item in batch], dim=0),
            'labels': torch.tensor([item['labels'] for item in batch]).type(dtype=torch.long)
        }

    elif name in ['sims', 'simsv2']:
        audio = torch.stack([item['audio'].clone().detach() for item in batch])
        video = torch.stack([item['vision'].clone().detach() for item in batch])
        # Audio Mask: all is 1
        audio_attention_mask = torch.zeros((audio.shape[0], audio.shape[1]), dtype=torch.long)  # (B, T)
        video_attention_mask = torch.zeros((video.shape[0], video.shape[1]), dtype=torch.long)  # (B, T)

        for i, item in enumerate(batch):
            cur_a_len = item['audio_lengths']
            cur_v_len = item['vision_lengths']

            audio_attention_mask[i, :cur_a_len] = 1
            video_attention_mask[i, :cur_v_len] = 1

        return {
            'ids': [item['id'] for item in batch],
            'audio': audio,
            'video': video,
            'input_ids': torch.cat([item['input_ids'] for item in batch], dim=0),
            'audio_attention_mask': audio_attention_mask,
            'video_attention_mask': video_attention_mask,
            'attention_mask': torch.cat([item['attention_mask'] for item in batch], dim=0),
            'labels': torch.tensor([item['labels'] for item in batch])
        }


# Prepare datasets
def load_multimodal_dataset(cfg, split: str, tokenizer):
    data_name = cfg.data_name.lower()
    if data_name == "mosi":
        dataset = MOSIDataset(cfg, split, tokenizer)
    elif data_name == "mosei":
        dataset = MOSEIDataset(cfg, split, tokenizer)
    elif data_name == "sims":
        dataset = CHSIMSData(cfg, split, tokenizer)
    elif data_name == "simsv2":
        dataset = CHSIMSV2Data(cfg, split, tokenizer)
    else:
        assert "The dataset only supports mosi and mosei."

    return dataset
