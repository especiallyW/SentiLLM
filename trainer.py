import os
from typing import Optional

import torch
from torch import nn
from transformers import Trainer
from safetensors.torch import save_file


class SentiLLMTrainer(Trainer):
    """
    Custom Trainer for the SyMSA model, integrating multiple loss components:
        - Classification (CLS)
        - Sparsity Loss (SP)
    Loss weights are provided via `loss_weights` dict.
    """

    def __init__(self, *args, cfg, **kwargs):
        super().__init__(*args, **kwargs)

        self.cfg = cfg
        self.loss_weight = cfg.training.loss_weight
        self.data_name = cfg.data.data_name.lower()
        self.sp_k = cfg.training.sp_k

        if cfg.training.target == 'l1':
            self.cls = nn.L1Loss()
        else:
            self.cls = nn.CrossEntropyLoss()

    def loss_cls(self, preds, targets):
        """
        Standard L1 / cross-entropy classification loss.
        """
        if self.data_name in ['mosi', 'mosei', 'sims', 'simsv2']:
            preds = preds.view(-1)
        return self.cls(preds, targets)

    def loss_sp(self, scores, mask=None):
        """
        Sparsity loss.
        """
        if mask is not None:
            cur_mean = scores.sum(dim=1) / (mask.sum(dim=1, keepdim=True) + 1e-6)
        else:
            cur_mean = scores.mean(dim=1)

        loss_sparsity = torch.mean(torch.abs(cur_mean - self.sp_k))
        return loss_sparsity

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None, ):
        """
        Override compute_loss to combine multiple losses.
        total = w_cls * CLS + w_sp * SP_V + w_sp * SP_A
        """
        # Forward pass
        outputs = model(**inputs)

        labels = inputs.get('labels')
        logits = outputs.get('logits')
        # aux_logits = outputs.get('aux_logits')

        # loss_aux = F.l1_loss(aux_logits.view(-1), labels.view(-1))
        loss_reg = self.loss_cls(logits, labels)

        if self.cfg.model.method == "baseline":
            loss_video_sparsity = torch.tensor(0.0, dtype=torch.float, device=labels.device)
            loss_audio_sparsity = torch.tensor(0.0, dtype=torch.float, device=labels.device)
        else:
            video_scores = outputs.get('scores')['video_scores']
            audio_scores = outputs.get('scores')['audio_scores']
            video_attention_mask = outputs.get('masks')['video_attention_mask']
            audio_attention_mask = outputs.get('masks')['audio_attention_mask']
            loss_video_sparsity = self.loss_sp(video_scores, video_attention_mask)
            loss_audio_sparsity = self.loss_sp(audio_scores, audio_attention_mask)

        total_loss = (
                self.loss_weight['cls'] * loss_reg
                + self.loss_weight['sp'] * loss_video_sparsity
                + self.loss_weight['sp'] * loss_audio_sparsity
        )

        if return_outputs:
            return total_loss, outputs
        return total_loss

    def save_model(self, output_dir: Optional[str] = None, _internal_call: bool = False):
        if output_dir is None:
            output_dir = self.args.output_dir

        os.makedirs(output_dir, exist_ok=True)

        # get complete state_dict
        model_to_save = self.model
        if hasattr(model_to_save, 'module'):
            model_to_save = model_to_save.modules()

        state_dict = model_to_save.state_dict()

        # get trainable params to save
        trainable_state_dict = {}
        trainable_param_names = set()
        for name, param in model_to_save.named_parameters():
            if param.requires_grad:
                trainable_param_names.add(name)

        for key, tensor in state_dict.items():
            if key in trainable_param_names:
                trainable_state_dict[key] = tensor.cpu()

        save_path = os.path.join(output_dir, 'model.safetensors')
        save_file(trainable_state_dict, save_path)

        # save tokenizer
        if self.tokenizer is not None:
            self.tokenizer.save_pretrained(output_dir)
