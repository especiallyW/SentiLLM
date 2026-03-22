import math
import torch
from torch import nn
from typing import Optional, Sequence


# -------------------------
# Utilities: init helpers
# -------------------------
def init_linear(module: nn.Module):
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def init_layernorm(module: nn.Module):
    if isinstance(module, nn.LayerNorm):
        nn.init.constant_(module.weight, 1.0)
        nn.init.constant_(module.bias, 0.0)


def get_prompts(data_name: str):
    data_name = data_name.lower()
    if data_name in ['mosi', 'mosei', 'iemocap']:

        # Semantic Keywords
        # tasq_prompts_video = [
        #     "Highly Positive",
        #     "Positive",
        #     "Weak Positive",
        #     "Neutral",
        #     "Weakly Negative",
        #     "Negative",
        #     "Highly Negative",
        # ]
        #
        # # Audio TASQ prompts (K_audio = 8)
        # tasq_prompts_audio = [
        #     "Highly Positive",
        #     "Positive",
        #     "Weak Positive",
        #     "Neutral",
        #     "Weakly Negative",
        #     "Negative",
        #     "Highly Negative",
        # ]

        # Video TASQ prompts (K_video = 8)
        tasq_prompts_video = [
            "a face showing clear positive emotion (smile, joyful)",  # positive-valence facial expression
            ""
            "a face showing clear negative emotion (frown, sadness, anger)",
            # negative-valence facial expression
            "a facial expression with moderate intensity (subtle emotion)",  # low-intensity / subtle cues
            "a sudden change in facial expression or head movement",  # sudden event / transient cue
            "a speaker gesturing emphatically (strong body language)",  # strong gesture / emphasis
            "a speaker with restrained micro-expressions or tension",  # micro-expressions / tension (ambience)
            "a social interaction cue (eye contact, mutual gaze)",  # interpersonal/social cue
            "a neutral face or resting expression (no strong emotion)",  # neutral / baseline,
        ]

        # Audio TASQ prompts (K_audio = 8)
        tasq_prompts_audio = [
            "a voice with a warm, friendly tone (positive prosody)",  # positive prosody / warmth
            "a voice with a tense or harsh tone (angry or stressed)",  # negative prosody / tension
            "low-intensity prosodic variation (subtle change in pitch)",  # subtle prosodic cues
            "a sudden change in pitch or loudness (surge or exclamation)",  # transient acoustic event
            "vocal emphasis or strong stress on words (emphatic speech)",  # emphatic prosody
            "vocal micro-intonations like sighs, breathiness, or pauses",  # micro/paralinguistic signals
            "prosodic pattern of uncertainty or hesitation (uh, um)",  # uncertainty / hesitation cues
            "a neutral, flat prosodic contour (monotone)",  # neutral / baseline prosody
        ]
    elif data_name in ['sims', 'simsv2']:
        # Video TASQ prompts (K_video = 8)
        # 基于面部动作编码系统 (FACS) 的物理形态描述
        # 目的：确保无论是什么情绪，只要有相关动作，都能被 Query 捕获
        tasq_prompts_video = [
            "嘴角上扬、嘴唇张开或明显的嘴部肌肉运动",  # 对应：笑容、说话、嘲讽 (Action Unit 12/25/26)
            "眉毛皱起、紧锁或前额肌肉的剧烈收缩",  # 对应：愤怒、思考、痛苦 (Action Unit 4)
            "眼睛睁大、眉毛上挑或眼周肌肉的扩张",  # 对应：惊讶、恐惧、强调 (Action Unit 1/2/5)
            "面部肌肉松弛、平坦或缺乏明显的纹理变化",  # 对应：中性、发呆、冷漠 (Neutral)
            "头部的大幅度转动、点头或剧烈的晃动",  # 对应：否认、肯定、激动 (Head Pose)
            "单侧嘴角抽动、眼神斜视或不对称的面部表情",  # 对应：【反讽核心特征】、轻蔑、不屑 (Asymmetry)
            "明显的手部挥舞、指点或身体姿态的前后移动",  # 对应：肢体语言、情绪强度 (Body Language)
            "极短时间内发生的快速面部抽动或微表情",  # 对应：压抑、掩饰、紧张 (Micro-expression)
        ]

        # Audio TASQ prompts (K_audio = 8)
        # 基于声学特征 (Acoustic Features) 的物理描述
        # 目的：关注音高、响度、节奏，而不是“友好的语气”
        tasq_prompts_audio = [
            "音高较高、频率尖锐或上升的语调模式",  # High Pitch (对应兴奋、尖叫、质问)
            "音量巨大、能量爆发或带有冲击力的声音",  # High Energy (对应愤怒、强调、惊叹)
            "低沉、沙哑、微弱或频率较低的声音特质",  # Low Pitch/Energy (对应悲伤、疲惫、阴沉)
            "语速极快、连贯紧凑且没有停顿的说话方式",  # Fast Tempo (对应紧张、急切、激辩)
            "明显的长时间停顿、沉默或极慢的语速",  # Pauses/Silence (对应犹豫、尴尬、思考)
            "呼吸声、叹气声、笑声或非语言的喉音",  # Non-verbal (对应无奈、轻蔑、潜台词)
            "节奏平稳、单调且缺乏起伏的机械式发音",  # Monotone (对应中性、陈述、冷漠)
            "音调突然转折、断裂或不稳定的颤音",  # Jitter/Shimmer (对应哭腔、破音、极度激动)
        ]

    return tasq_prompts_video, tasq_prompts_audio


# -------------------------
# Utilities: SinCos Position Encoding
# -------------------------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: [, L, d_model]
        x = x + self.pe[:x.size(1), :].unsqueeze(0)
        return self.dropout(x)


class MultiLayerCrossAttnBlock(nn.Module):
    def __init__(self, d_model, nhead, dropout=0.1):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)

    def forward(self, x, context, key_padding_mask=None):
        # x: Queries (B, K, D)
        # context: Video/Audio Features (B, T, D)
        # Cross Attention: Queries to find Context

        out, _ = self.cross_attn(x, context, context, key_padding_mask=key_padding_mask)

        return x


class TASQModule(nn.Module):
    """
    Text Anchors Manager: initialize focus queries from text anchors
        Holds focus queries. Can initialize from text prompts via tokenizer + llm_model embeddings.
    """

    def __init__(
            self,
            K: int,
            hidden_size: int,
            d_model: int = 128,
            init_std: float = 0.02
    ):
        super().__init__()
        self.K = K
        self.hidden_size = hidden_size
        self.focus_queries = nn.Parameter(torch.randn(K, hidden_size) * init_std)  # (K, H)
        self.proj = nn.Linear(hidden_size, d_model)

    def create_from_prompts(
            self,
            tokenizer,
            llm_model,
            prompts: Sequence[str],
            device: Optional[torch.device] = None
    ):
        """
        Initialize TASQ queries from text prompts by averaging input embeddings for each prompt.
        - tokenizer: huggingface tokenizer that maps prompt->input_ids
        - llm_model: the same Qwen2Model (provides get_input_embeddings())
        - prompts: list of strings, length should equal K
        """
        if device is None:
            device = next(llm_model.parameters()).device
        embed_layer = llm_model.get_input_embeddings()

        init_vectors = []
        for p in prompts:
            ids = tokenizer(p, return_tensors='pt', truncation=True, padding=True)['input_ids'].to(device)
            with torch.no_grad():
                emb = embed_layer(ids)  # (1, L, H)
            # mean over tokens excluding padding (use tokenizer attention_mask)
            am = tokenizer(p, return_tensors='pt', truncation=True, padding=True)['attention_mask'].to(device)
            mask = am.unsqueeze(-1).float()  # (1, L, 1)
            mean_emb = (emb * mask).sum(dim=1) / (mask.sum(dim=1) + 1e-9)  # (1, H)
            init_vectors.append(mean_emb.squeeze(0))

        init = torch.stack(init_vectors, dim=0)  # (K, H)
        with torch.no_grad():
            self.focus_queries.data.copy_(init)

    def forward(self):
        return self.proj(self.focus_queries)  # (K, D)
