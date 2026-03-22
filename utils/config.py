from dataclasses import dataclass
from typing import Optional


# --- Configuration dataclasses ---
@dataclass
class LossWeightConfig:
    sp: float
    cls: float


@dataclass
class LRSchedulerConfig:
    llm_model: float = 5e-5
    # audio_abstr: float = 5e-4
    # video_abstr: float = 5e-4
    others: float = 1e-4


@dataclass
class ModelConfig:
    method: str
    llm_path: str  # e.g., "QWen2.5"
    temporal_d_model: int
    temporal_heads: int
    temporal_layers: int
    state_heads: int
    state_layers: int
    prepend_modality_tokens: bool
    num_labels: int  # number of sentiment classes
    freeze_llm_model: bool  # freeze llm weights
    use_tasq: bool
    video_K: int = 8
    audio_K: int = 8
    use_modality_ln: bool = True
    use_classification_token: bool = True


@dataclass
class DataConfig:
    data_name: str
    root_path: str


@dataclass
class TrainingConfig:
    target: str
    sp_k: float
    loss_weight: LossWeightConfig
    output_dir: str  # dir for saving outputs/checkpoints
    logging_dir: Optional[str] = None
    result_dir: Optional[str] = None
    num_epochs: int = 10  # total training epochs
    batch_size: int = 32  # batch size
    eval_batch_size: Optional[int] = None
    learning_rate_map: LRSchedulerConfig = None  # initial LR
    lr_scheduler_type: str = "cosine"  # scheduler
    warmup_ratio: float = 0.1  # warmup steps ratio
    weight_decay: float = 0.01  # weight decay
    gradient_accumulation: int = 2  # gradient accumulation steps
    max_grad_norm: float = 1.0  # gradient normalize
    logging_steps: int = 50  # steps between logs
    logging_strategy: str = "steps"
    eval_strategy: str = "steps"  # "steps" or "epoch"
    save_strategy: str = "steps"  # "steps" or "epoch"
    eval_steps: Optional[int] = None  # if evaluation_strategy is "steps"
    save_steps: Optional[int] = None  # if save_strategy is "steps"
    save_total_limit: int = 3
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "f1_weighted"
    greater_is_better: bool = True
    fp16: bool = True  # use half precision
    seed: int = 42  # random seed


@dataclass
class Config:
    model: ModelConfig
    data: DataConfig
    training: TrainingConfig
