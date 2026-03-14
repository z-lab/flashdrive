import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import nn
from transformers.generation.logits_process import LogitsProcessor

logger = logging.getLogger(__name__)


def build_target_layer_ids(num_target_layers: int, num_draft_layers: int) -> list[int]:
    if num_draft_layers == 1:
        return [(num_target_layers // 2)]
    start = 1
    end = num_target_layers - 3
    span = end - start
    target_layer_ids = [
        int(round(start + (i * span) / (num_draft_layers - 1)))
        for i in range(num_draft_layers)
    ]
    return target_layer_ids


def sample_tokens(
    logits: torch.Tensor,
    temperature: float = 0.0,
    logits_processor: LogitsProcessor | None = None,
) -> torch.Tensor:
    bsz, seq_len, vocab_size = logits.shape

    if logits_processor is not None:
        if isinstance(logits_processor, _TrajectoryTokenMask):
            offset = logits_processor.traj_token_offset
            size = logits_processor.traj_vocab_size
            logits[:, :, offset : offset + size] = float("-inf")
        else:
            processed_logits = []
            for pos in range(seq_len):
                pos_logits = logits_processor(None, logits[:, pos, :])
                processed_logits.append(pos_logits)
            logits = torch.stack(processed_logits, dim=1)

    if temperature < 1e-5:
        return torch.argmax(logits, dim=-1)
    logits = logits.view(-1, vocab_size)
    logits = logits / temperature
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1).view(bsz, seq_len)


class _TrajectoryTokenMask(LogitsProcessor):
    def __init__(self, traj_token_offset: int, traj_vocab_size: int):
        super().__init__()
        self.traj_token_offset = traj_token_offset
        self.traj_vocab_size = traj_vocab_size

    def __call__(
        self, input_ids: torch.LongTensor | None, scores: torch.FloatTensor
    ) -> torch.FloatTensor:
        scores[:, self.traj_token_offset : self.traj_token_offset + self.traj_vocab_size] = float(
            "-inf"
        )
        return scores


@dataclass
class GenerationStats:
    total_tokens: int = 0
    total_iterations: int = 0
    acceptance_lengths: list[int] = field(default_factory=list)
    draft_matches: list[int] = field(default_factory=list)
    tokens_verified: list[int] = field(default_factory=list)
    hit_stop: list[bool] = field(default_factory=list)
    drafting_iterations: int = 0
    prefill_time_ms: float = 0.0
    vit_time_ms: float = 0.0
    llm_prefill_time_ms: float = 0.0
    decode_time_ms: float = 0.0
    block_size: int = 8
    draft_time_ms: float = 0.0
    verify_time_ms: float = 0.0
    cache_time_ms: float = 0.0
    sample_time_ms: float = 0.0
    lm_head_time_ms: float = 0.0

    @property
    def mean_acceptance_length(self) -> float:
        if not self.acceptance_lengths:
            return 0.0
        return sum(self.acceptance_lengths) / len(self.acceptance_lengths)

    @property
    def mean_match_length(self) -> float:
        if not self.draft_matches:
            return 0.0
        return sum(self.draft_matches) / len(self.draft_matches)

    @property
    def acceptance_rate(self) -> float:
        if self.drafting_iterations == 0:
            return 0.0
        total_possible = self.drafting_iterations * self.block_size
        total_accepted = sum(self.acceptance_lengths)
        return total_accepted / total_possible if total_possible > 0 else 0.0

    @property
    def match_rate(self) -> float:
        total_verified = sum(self.tokens_verified)
        total_matched = sum(self.draft_matches)
        return total_matched / total_verified if total_verified > 0 else 0.0


def load_dflash_draft_model(
    draft_model_name_or_path: str = "FlashDriveVLA/Alpamayo-R1-10B-DFlash",
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    dflash_path: str | Path | None = None,
    local_files_only: bool = False,
):

    if dflash_path is None:
        dflash_path = Path(__file__).parent.parent.parent / "dflash"
    dflash_path = Path(dflash_path)

    if str(dflash_path) not in sys.path:
        sys.path.insert(0, str(dflash_path))

    from .dflash_model import DFlashDraftModel

    logger.info(f"Loading DFlash draft model from {draft_model_name_or_path}")

    draft_model = DFlashDraftModel.from_pretrained(
        draft_model_name_or_path,
        trust_remote_code=True,
        torch_dtype=dtype,
        local_files_only=local_files_only,
    ).to(device).eval()

    info_parts = [
        f"{draft_model.config.num_hidden_layers} layers",
        f"block_size={draft_model.block_size}",
    ]

    mask_token_id = getattr(draft_model.config, "mask_token_id", None)
    if mask_token_id is None:
        mask_token_id = getattr(draft_model, "mask_token_id", None)
    if mask_token_id is not None:
        draft_model.mask_token_id = mask_token_id  # Ensure it's accessible
        info_parts.append(f"mask_token_id={mask_token_id}")
        logger.info(
            f"[DFlash] Found mask_token_id={mask_token_id} in checkpoint. "
            "Use this value for DFlashConfig.mask_token_id_override for best results."
        )

    logger.info(f"DFlash model loaded: {', '.join(info_parts)}")

    return draft_model


def setup_dflash_for_model(
    model: nn.Module,
    draft_model_name_or_path: str,
    dflash_path: str | Path | None = None,
    local_files_only: bool = False,
):
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype

    draft_model = load_dflash_draft_model(
        draft_model_name_or_path,
        device=device,
        dtype=dtype,
        dflash_path=dflash_path,
        local_files_only=local_files_only,
    )

    mask_token_id = getattr(draft_model, "mask_token_id", None)
    if mask_token_id is None:
        mask_token_id = getattr(draft_model.config, "mask_token_id", None)

    if mask_token_id is not None:
        vocab_size = model.vlm.get_input_embeddings().weight.shape[0]
        if mask_token_id == vocab_size:
            logger.info(f"[DFlash] Resizing embeddings from {vocab_size} to {vocab_size + 1} for mask token")
            model.vlm.resize_token_embeddings(vocab_size + 1)
        elif mask_token_id > vocab_size:
            raise ValueError(
                f"mask_token_id={mask_token_id} is out of vocabulary range ({vocab_size})."
            )

    model.setup_dflash(
        draft_model=draft_model,
        mask_token_id=mask_token_id,
    )

    draft_path = Path(draft_model_name_or_path)
    mask_emb_file = draft_path / "mask_embedding.pt"

    if mask_emb_file.exists():
        logger.info(f"[DFlash] Loading exact mask embedding from {mask_emb_file}")
        mask_emb = torch.load(mask_emb_file, map_location=device)
        mask_emb = mask_emb.to(dtype=model.vlm.get_input_embeddings().weight.dtype)
        with torch.no_grad():
            model.vlm.get_input_embeddings().weight[mask_token_id] = mask_emb
        logger.info(f"[DFlash] Loaded exact mask embedding for token ID {mask_token_id}")
    elif mask_token_id is not None:
        logger.info(f"[DFlash] Initializing mask token {mask_token_id} embedding to vocabulary mean")
        input_embeddings = model.vlm.get_input_embeddings()
        with torch.no_grad():
            mean_embedding = input_embeddings.weight[:-1].mean(dim=0)
            input_embeddings.weight[mask_token_id] = mean_embedding

    return model
