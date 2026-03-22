import os
import torch
from torch import nn
from transformers import AutoModel
from typing import Optional, List, Tuple
from peft import get_peft_model, LoraConfig, TaskType

from utils.config import ModelConfig
from models.utils import init_linear, init_layernorm, get_prompts
from models.utils import MultiLayerCrossAttnBlock, PositionalEncoding, TASQModule


# -------------------------
# 1) Lightweight Temporal Encoder
# -------------------------
class TemporalEncoder(nn.Module):
    """
    Maps per-frame features (B, T, D_in) -> contextualized time features (B, T, d_model)
    Implementation: small TransformerEncoder (configurable layers/heads).
    Keeps time dimension (no compression).
    """

    def __init__(
            self,
            in_dim: int,
            d_model: int = 128,
            nhead: int = 4,
            num_layers: int = 2,
            dim_feedforward: int = 256,
            dropout: float = 0.1,
    ):
        super().__init__()
        self.input_ln = nn.LayerNorm(in_dim)
        self.input_proj = nn.Linear(in_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model, dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, activation='gelu', batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # init
        init_linear(self.input_proj)
        init_layernorm(self.input_ln)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x: (B, T, D_in)
        b, t, _ = x.shape
        x = self.input_ln(x)
        x = self.input_proj(x)  # (B, T, d_model)
        x = self.pos_encoder(x)

        # optional mask: (B, T) where 1 means valid token
        # transformer expects src_key_padding_mask with True for positions to ignore
        src_key_padding_mask = None
        if mask is not None:
            # mask dtype: 1 valid, 0 pad -> convert to True for pad
            src_key_padding_mask = (mask == 0)  # bool tensor shape (B, T)
        x = self.transformer(x, src_key_padding_mask=src_key_padding_mask)  # (B, T, d_model)
        return x


# -------------------------
# 2) Dual-Stream Salience-Context Calibration: Learnable Queries + Cross-Attention
# -------------------------
class SCCAStateAbstraction(nn.Module):
    """
    Implements Dual-Stream Salience-Context Calibration.
    Given time features (B, T, d_model), produce K learnable state tokens (B, K, d_model_out)

    Flow:
    1. Salience Scorer: Splits time_feats into Focus Stream (high score) and Ambient Stream (low score).
    2. Dual Extraction:
        - Focus Abstraction: Focus Queries extract from Focus Stream.
        - Ambient Abstraction: Ambient Queries extract from Ambient Stream.
    3. Calibration: Focus Tokens query Ambient Tokens to correct context.

    Optionally apply an MLP per token and layernorm.
    """

    def __init__(
            self,
            d_model: int,
            K: int = 6,
            nhead: int = 4,
            dropout: float = 0.1,
            state_layers: int = 2,
            mlp_hidden: int = None
    ):
        super().__init__()
        self.K = K
        self.d_model = d_model
        mlp_h = mlp_hidden or (d_model * 2)

        # --- A. Soft Salience Gating ---
        # Maps feature to a score [0, 1]. 1 = Focus, 0 = Ambient
        self.salience_scorer = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
            nn.Sigmoid(),
        )

        # --- B. Dual-Stream Queries ---
        # Maintain K queries for Focus and K for Ambient
        self.ambient_queries = nn.Parameter(torch.randn(K, d_model))
        nn.init.normal_(self.ambient_queries, std=0.02)

        # --- C. Extraction Layers (Cross-Attention) ---
        # cross-attention: queries attend to (keys=values=time_features)
        self.cross_attn_focus = nn.ModuleList([MultiLayerCrossAttnBlock(d_model, nhead) for _ in range(state_layers)])
        self.cross_attn_ambient = nn.MultiheadAttention(embed_dim=d_model, num_heads=nhead, dropout=dropout,
                                                        batch_first=True)

        # --- D. Calibration Layer (Focus queries Ambient) ---
        self.calib_proj = nn.Linear(d_model, 1)

        # --- E. Post-Processing Blocks (LN + MLP) ---
        self.ln1 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, mlp_h),
            nn.GELU(),
            nn.Linear(mlp_h, d_model)
        )
        self.ln2 = nn.LayerNorm(d_model)

        # Initialization
        for m in self.modules():
            if isinstance(m, nn.Linear):
                init_linear(m)
            elif isinstance(m, nn.LayerNorm):
                init_layernorm(m)

    def forward(
            self,
            time_feats: torch.Tensor,
            focus_queries: Optional[torch.Tensor] = None,
            mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        time_feats: (B, T, d_model) - output from TemporalEncoder
        mask: (B, T) - 1 valid, 0 pad
        returns: (B, K, d_model)
        """
        B, T, D = time_feats.shape

        # 1. Generate Salience Map
        # scores: (B, T, 1) represents importance probability
        scores = self.salience_scorer(time_feats)
        # Apply mask to scores if provided (force pad to 0 importance)
        if mask is not None:
            scores = scores * mask.unsqueeze(-1)

        # 2. Create Dual Streams via Soft Gating
        # Focus Stream: Emphasize high scores, Ambient Stream: Emphasize low scores (1 - score)
        if mask is not None:
            ambient_weights = (1 - scores) * mask.unsqueeze(-1)
        else:
            ambient_weights = (1 - scores)
        feat_focus = time_feats * scores
        feat_ambient = time_feats * ambient_weights

        # key_padding_mask True where to ignore -> mask==0 -> True
        key_padding_mask = None
        if mask is not None:
            key_padding_mask = (mask == 0)

        # 3. Stream 1: Abstract Focus Events
        # expand queries to batch
        q_focus = focus_queries.unsqueeze(0).expand(B, -1, -1)  # (B, K, D)
        for layer in self.cross_attn_focus:
            q_focus = layer(q_focus, feat_focus, key_padding_mask=key_padding_mask)
        focus_out = q_focus

        # # 4. Stream 2: Abstract Ambient Context
        q_ambient = self.ambient_queries.unsqueeze(0).expand(B, -1, -1)  # (B, K, D)
        ambient_out, _ = self.cross_attn_ambient(
            q_ambient, feat_ambient, feat_ambient,
            key_padding_mask=key_padding_mask)

        # 5. Calibration (Interaction)
        # Focus Tokens (Query) look at Ambient Tokens (Key/Value)
        # "Is my foreground emotion supported by the background?"
        alpha_raw = self.calib_proj(ambient_out).squeeze(-1)  # (B, Ka)
        alpha_raw = torch.sigmoid(alpha_raw)  # (B, Ka)
        alpha_k = alpha_raw.unsqueeze(-1)  # (B, Ka, 1) == (B, Kf, 1)
        calib_out = focus_out * alpha_k  # (B, Kf, D)

        # 6. Residual Connection & Final MLP
        # We reinforce the original focus with the calibrated context
        # calib_out = torch.cat((focus_out, ambient_out), dim=1)
        out = self.ln1(calib_out + focus_out)
        out = out + self.mlp(out)
        out = self.ln2(out)

        return out, scores  # (B, K, D)


# -------------------------
# 3) Semantic-Aligned Structural Abstraction Module (per modality)
# -------------------------
class TemporalAbstractionModule(nn.Module):
    """
    Per-modality pipeline:
    raw frames/features (B, T, D_in)
    -> LayerNorm + TemporalEncoder -> (B, T, d_model)
    -> SCCAStateAbstraction -> (B, K, d_model)
    -> projector to LLM hidden size
    Returns K tokens per modality.
    """

    def __init__(
            self,
            in_dim: int,
            d_model: int = 128,
            K: int = 8,
            temporal_heads: int = 4,
            temporal_layers: int = 2,
            state_heads: int = 4,
            state_layers: int = 2,
            llm_hidden_size: int = 1024,
            use_ln: bool = True
    ):
        super().__init__()
        # Temporal Encoder Module
        self.temporal = TemporalEncoder(in_dim, d_model=d_model, nhead=temporal_heads, num_layers=temporal_layers)

        # Salience-Context Contrastive Abstraction Module
        self.state_abstraction = SCCAStateAbstraction(
            d_model=d_model, K=K, nhead=state_heads,
            state_layers=state_layers)

        # Project to LLM hidden size
        self.to_llm = nn.Linear(d_model, llm_hidden_size)
        self.final_norm = nn.LayerNorm(llm_hidden_size)
        init_linear(self.to_llm)

    def forward(
            self, x: torch.Tensor,
            focus_queries: torch.Tensor,
            mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x: (B, T, D_in)
        returns: (B, K, llm_hidden_size)
        """
        # (B, T, d_model)
        time_feats = self.temporal(x, mask=mask)

        # (B, K, d_model)
        state_tokens, scores = self.state_abstraction(time_feats, focus_queries=focus_queries, mask=mask)

        # (B, K, llm_hidden_size)
        final_tokens = self.final_norm(self.to_llm(state_tokens))

        return final_tokens, scores


class SentiLLM(nn.Module):
    """
    Multimodal architecture combining LLM, spatial-temporal abstraction module and
    cross modal emotional reasoning using LLM for multimodal sentiment classification tasks.
    """

    def __init__(
            self,
            cfg: ModelConfig,
            data_name,
            tokenizer=None
    ):
        super().__init__()
        self.cfg = cfg
        self.data_name = data_name
        self.tokenizer = tokenizer

        # Initialize Qwen2.5 LLM model
        self.llm_model = AutoModel.from_pretrained(cfg.llm_path, trust_remote_code=True)
        self.hidden_size = self.llm_model.config.hidden_size
        if "llama" in cfg.llm_path:
            self.llm_model.resize_token_embeddings(len(tokenizer))

        if self.cfg.method == "baseline":
            # projection layers from pooled modality features -> hidden_size
            self.audio_ln = nn.LayerNorm(cfg.audio_dim)
            self.video_ln = nn.LayerNorm(cfg.video_dim)

            # project pooled features into LLM hidden dim
            self.modality_act = nn.GELU()
            self.audio_proj = nn.Linear(cfg.audio_dim, self.hidden_size)
            self.video_proj = nn.Linear(cfg.video_dim, self.hidden_size)
        else:
            # modules for audio/video
            self.tasq_video = TASQModule(K=cfg.video_K, hidden_size=self.hidden_size, d_model=cfg.temporal_d_model)
            self.tasq_audio = TASQModule(K=cfg.audio_K, hidden_size=self.hidden_size, d_model=cfg.temporal_d_model)

            self.video_abstr = TemporalAbstractionModule(
                in_dim=cfg.video_dim,
                d_model=cfg.temporal_d_model,
                K=cfg.video_K,
                llm_hidden_size=self.hidden_size,
                temporal_heads=cfg.temporal_heads,
                temporal_layers=cfg.temporal_layers,
                state_heads=cfg.state_heads,
                state_layers=cfg.state_layers)
            self.audio_abstr = TemporalAbstractionModule(
                in_dim=cfg.audio_dim,
                d_model=cfg.temporal_d_model,
                K=cfg.audio_K,
                llm_hidden_size=self.hidden_size,
                temporal_heads=cfg.temporal_heads,
                temporal_layers=cfg.temporal_layers,
                state_heads=cfg.state_heads,
                state_layers=cfg.state_layers)

            # optional classification token
            self.use_cls = getattr(cfg, "use_classification_token", True)

            if self.use_cls:
                # learnable cls vector in LLM hidden space
                self.cls_token = nn.Parameter(torch.randn(1, 1, self.hidden_size) * 0.02)

        # Initialize weights for all modules
        self._initialize()

    def _initialize(self):

        if self.cfg.method == "baseline":
            init_linear(self.audio_proj)
            init_linear(self.video_proj)
            init_linear(self.audio_ln)
            init_linear(self.video_ln)
        else:
            # optionally initialize tasq from prompts if tokenizer provided
            if self.cfg.use_tasq:
                tasq_prompts_video, tasq_prompts_audio = get_prompts(self.data_name)
                self.tasq_video.create_from_prompts(self.tokenizer, self.llm_model, tasq_prompts_video)
                self.tasq_audio.create_from_prompts(self.tokenizer, self.llm_model, tasq_prompts_audio)

        # freeze / unfreeze logic
        self._freeze_modules()

    def _freeze_modules(self):

        if self.cfg.freeze_llm_model:
            self.llm_model.requires_grad_(False)
        else:
            lora_config = LoraConfig(
                task_type=TaskType.FEATURE_EXTRACTION,
                inference_mode=False, r=4, lora_alpha=4, lora_dropout=0.10,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            )
            self.llm_model = get_peft_model(self.llm_model, lora_config)
            self.llm_model.print_trainable_parameters()

    def _forward_baseline(
            self,
            audio: Optional[torch.Tensor] = None,  # shape (B, T_audio, audio_dim)
            video: Optional[torch.Tensor] = None,  # shape (B, T_video, video_dim)
            input_ids: torch.LongTensor = None,  # (B, T_text)
            attention_mask: Optional[torch.Tensor] = None,  # (B, T_text)
            position_ids: Optional[torch.LongTensor] = None,
            past_key_values: Optional[List[torch.FloatTensor]] = None,
            use_cache: Optional[bool] = None,
            output_attentions: Optional[bool] = None,
            output_hidden_states: Optional[bool] = None,
            return_dict: Optional[bool] = None,
    ):
        """
        forward function for baseline method with just only using concat three modality,
        and combine them into llm to finish sentiment classification.
        """

        modality_tokens = []  # list of (B, 1, H)
        batch_size = None
        device = input_ids.device

        if audio is not None:
            # audio: (B, T_a, D_a)
            batch_size = audio.shape[0]
            x = self.audio_ln(audio)  # LN over feature dim
            # pool over time
            x = x.mean(dim=1)  # (B, D_a)
            x = self.audio_proj(x)  # (B, H)
            x = self.modality_act(x)
            x = x.unsqueeze(1)  # (B, 1, H)
            modality_tokens.append(x)

        if video is not None:
            batch_size = video.shape[0] if batch_size is None else batch_size
            y = self.video_ln(video)
            y = y.mean(dim=1)  # (B, D_v)
            y = self.video_proj(y)  # (B, H)
            y = self.modality_act(y)
            y = y.unsqueeze(1)
            modality_tokens.append(y)

        # get token embedding layer from LLM
        embed_layer = self.llm_model.get_input_embeddings()
        token_embeds = embed_layer(input_ids)  # (B, T_text, H)

        # concat along sequence dim
        if len(modality_tokens) > 0:
            mod_concat = torch.cat(modality_tokens, dim=1)  # (B, n_mod, H)
            inputs_embeds_out = torch.cat([token_embeds, mod_concat], dim=1)  # (B, T_text + n_mod, H)
        else:
            inputs_embeds_out = token_embeds

        # update attention mask: ones for modality tokens
        if attention_mask is None:
            attention_mask = torch.ones(token_embeds.shape[0], token_embeds.shape[1], dtype=torch.long, device=device)
        if len(modality_tokens) > 0:
            mod_mask = torch.ones(batch_size, mod_concat.shape[1], dtype=attention_mask.dtype, device=device)
            attention_mask = torch.cat([attention_mask, mod_mask], dim=1)
        else:
            attention_mask = attention_mask

        transformer_outputs = self.llm_model(
            input_ids=None,
            inputs_embeds=inputs_embeds_out,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        scores = {
            "video_scores": None,
            "audio_scores": None
        }

        return transformer_outputs, scores

    def _forward_sota(
            self,
            audio: Optional[torch.Tensor] = None,  # shape (B, T_audio, audio_dim)
            video: Optional[torch.Tensor] = None,  # shape (B, T_video, video_dim)
            input_ids: torch.LongTensor = None,  # (B, T_text)
            audio_attention_mask: Optional[torch.Tensor] = None,  # (B, T_audio)
            video_attention_mask: Optional[torch.Tensor] = None,  # (B, T_video)
            attention_mask: Optional[torch.Tensor] = None,  # (B, T_text)
            position_ids: Optional[torch.LongTensor] = None,
            past_key_values: Optional[List[torch.FloatTensor]] = None,
            use_cache: Optional[bool] = None,
            output_attentions: Optional[bool] = None,
            output_hidden_states: Optional[bool] = None,
            return_dict: Optional[bool] = True,
    ):

        device = next(self.llm_model.parameters()).device
        B = audio.shape[0] if audio is not None else input_ids.shape[0]

        # build emotion tokens
        focus_q_video = self.tasq_video()  # (Kv, H)
        focus_q_audio = self.tasq_audio()  # (Ka, H)

        # (B, K_v, H)
        if video is not None:
            v_tokens, v_scores = self.video_abstr(
                video, focus_queries=focus_q_video, mask=video_attention_mask)
        else:
            v_tokens, v_scores = None, None

        # (B, K_a, H)
        if audio is not None:
            a_tokens, a_scores = self.audio_abstr(audio, focus_queries=focus_q_audio, mask=audio_attention_mask)
        else:
            a_tokens, a_scores = None, None

        # concat modality tokens in order (video, audio) or other order
        modality_tokens = []
        if v_tokens is not None:
            modality_tokens.append(v_tokens)
        if a_tokens is not None:
            modality_tokens.append(a_tokens)
        if len(modality_tokens) > 0:
            modality_tokens = torch.cat(modality_tokens, dim=1)  # (B, K_total, H)
        else:
            modality_tokens = None

        # get text token embeddings
        embed = self.llm_model.get_input_embeddings()
        text_embeds = embed(input_ids)  # (B, T_text, H)

        # build sequence: possible options
        seq_parts = []
        if self.use_cls:
            cls = self.cls_token.expand(B, -1, -1).to(device)  # (B,1,H)
        else:
            cls = None

        if self.cfg.prepend_modality_tokens:
            # [CLS] + modality_tokens + text
            if modality_tokens is not None:
                seq_parts.append(modality_tokens)
            if text_embeds is not None:
                seq_parts.append(text_embeds)
            if cls is not None:
                seq_parts.append(cls)
        else:
            # text + modality_tokens + [CLS]
            if text_embeds is not None:
                seq_parts.append(text_embeds)
            if modality_tokens is not None:
                seq_parts.append(modality_tokens)
            if cls is not None:
                seq_parts.append(cls)

        inputs_embeds = torch.cat(seq_parts, dim=1)  # (B, L_total, H)

        # build attention_mask accordingly
        if attention_mask is None and input_ids is not None:
            # original text mask (B, T_text)
            text_mask = (input_ids != self.llm_model.config.eos_token_id).long()
        elif attention_mask is not None:
            text_mask = attention_mask
        else:
            text_mask = None

        # build combined attention mask
        masks = []
        if self.cfg.prepend_modality_tokens and modality_tokens is not None:
            masks.append(torch.ones(B, modality_tokens.size(1), dtype=torch.long, device=device))
        if text_mask is not None:
            masks.append(text_mask)
        if (not self.cfg.prepend_modality_tokens) and modality_tokens is not None:
            masks.append(torch.ones(B, modality_tokens.size(1), dtype=torch.long, device=device))
        if self.use_cls:
            masks.append(torch.ones(B, 1, dtype=torch.long, device=device))
        if len(masks) > 0:
            attention_mask_comb = torch.cat(masks, dim=1)  # (B, L_total)
        else:
            attention_mask_comb = None

        # feed into llm
        outputs = self.llm_model(
            input_ids=None,
            attention_mask=attention_mask_comb,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        scores = {
            "video_scores": v_scores,
            "audio_scores": a_scores
        }

        return outputs, scores

    def forward(
            self,
            audio: Optional[torch.Tensor] = None,  # shape (B, T_audio, audio_dim)
            video: Optional[torch.Tensor] = None,  # shape (B, T_video, video_dim)
            input_ids: torch.LongTensor = None,  # (B, T_text)
            audio_attention_mask: Optional[torch.Tensor] = None,  # (B, T_audio)
            video_attention_mask: Optional[torch.Tensor] = None,  # (B, T_video)
            attention_mask: Optional[torch.Tensor] = None,  # (B, T_text)
            position_ids: Optional[torch.LongTensor] = None,
            past_key_values: Optional[List[torch.FloatTensor]] = None,
            use_cache: Optional[bool] = None,
            output_attentions: Optional[bool] = None,
            output_hidden_states: Optional[bool] = None,
            return_dict: Optional[bool] = True,
    ):
        if self.cfg.method == "baseline":
            outputs, scores = self._forward_baseline(
                audio, video, input_ids, attention_mask,
                position_ids, past_key_values, use_cache,
                output_attentions, output_hidden_states, return_dict,
            )
        else:
            outputs, scores = self._forward_sota(
                audio, video, input_ids,
                audio_attention_mask, video_attention_mask, attention_mask,
                position_ids, past_key_values, use_cache,
                output_attentions, output_hidden_states, return_dict,
            )

        hidden_states = outputs[0]  # (B, T_text + n_mod, H)
        return hidden_states, scores


class SentiLLMForClassification(nn.Module):
    """
    Wrapper for multimodal sentiment model with classification head
    """

    def __init__(self, cfg: ModelConfig, data_name, tokenizer):
        super().__init__()
        self.cfg = cfg
        self.base_model = SentiLLM(cfg, data_name, tokenizer)

        # Classification head (multimodal sentiment analysis) -> num_labels
        self.reg_head = nn.Linear(self.base_model.hidden_size, cfg.num_labels, bias=False)
        self._keys_to_ignore_on_save = []

        init_linear(self.reg_head)

    def forward(
            self,
            ids=None,
            audio=None,
            video=None,
            input_ids: torch.Tensor = None,
            audio_attention_mask: torch.Tensor = None,
            video_attention_mask: torch.Tensor = None,
            attention_mask: torch.Tensor = None,
            labels: torch.Tensor = None,
    ):

        # Forward pass through base model
        masks = {
            "video_attention_mask": video_attention_mask,
            "audio_attention_mask": audio_attention_mask,
        }
        hidden_states, scores = self.base_model(
            audio=audio,
            video=video,
            input_ids=input_ids,
            audio_attention_mask=audio_attention_mask,
            video_attention_mask=video_attention_mask,
            attention_mask=attention_mask,
        )

        # classification strategy:
        batch_size = input_ids.shape[0] if input_ids is not None else hidden_states.shape[0]
        if self.cfg.method == 'baseline':
            # if no pad token found, use module instead of reverse indexing for ONNX compatibility
            eos_id = self.base_model.llm_model.config.eos_token_id
            sequence_lengths = torch.eq(input_ids, eos_id).int().argmax(-1) - 1
            sequence_lengths = sequence_lengths % input_ids.shape[1]
            sequence_lengths = sequence_lengths.to(hidden_states.device)
        else:
            if self.cfg.use_classification_token:
                sequence_lengths = -1
            else:
                sequence_lengths = -1

        cls_pooled = hidden_states[torch.arange(batch_size, device=hidden_states.device), sequence_lengths]
        logits_reg = self.reg_head(cls_pooled)  # (B, num_labels)

        if self.cfg.method == 'baseline':
            return {
                "logits_reg": logits_reg,
                "logits": logits_reg
            }
        else:
            return {
                "masks": masks,
                "scores": scores,
                "logits_reg": logits_reg,
                "logits": logits_reg
            }

    @classmethod
    def from_pretrained(cls, cfg: ModelConfig, data_name, tokenizer, save_directory: str):
        # cfg: your Config object to re-create base model
        print(f"Loading base model from {cfg.llm_path}...")
        model = cls(cfg, data_name, tokenizer)

        # check file path
        if os.path.isdir(save_directory):
            if os.path.exists(os.path.join(save_directory, "model.safetensors")):
                weight_path = os.path.join(save_directory, "model.safetensors")
            else:
                weight_path = os.path.join(save_directory, "pytorch_model.bin")
        else:
            weight_path = save_directory

        print(f"Loading trainable weights from {weight_path}...")

        # loading checkpoints dicts
        if save_directory.endswith('.safetensors'):
            from safetensors.torch import load_file
            state_dict = load_file(weight_path, device="cpu")
        else:
            state_dict = torch.load(weight_path, map_location="cpu")

        # missing key modules?
        missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
        if len(unexpected_keys) > 0:
            print(f"[Warning] Unexpected keys in weight file: {unexpected_keys}")

        # find names if missing key module
        important_prefixes = ["audio_proj", "video_proj", "tasq_", "video_abstr", "reg_head"]
        real_missing = []
        for key in missing_keys:
            for prefix in important_prefixes:
                if key.startswith(f"base_model.{prefix}") or key.startswith(prefix):
                    real_missing.append(key)

        if len(real_missing) > 0:
            raise ValueError(f"Critical weights missing from checkpoint: {real_missing}")
        else:
            print("Successfully loaded trainable modules. (Base LLM weights remained frozen)")

        return model
