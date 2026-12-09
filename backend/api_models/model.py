"""Request schemas for the model API."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


class ModelAnalyzeRequest(BaseModel):
    """Inspect one selected GGUF without loading it."""

    model_path: str = Field(min_length=1, max_length=4096)


class ModelRuntimeSettings(BaseModel):
    """User-adjustable settings collected in the pre-load sidebar."""

    gpu_vram_gib: float = Field(default=16.0, gt=0, le=128)
    n_ctx: int = Field(ge=256)
    n_gpu_layers: int = Field(default=-1, ge=-1, le=4096)
    type_k: Literal["f32", "f16", "bf16", "q8_0", "q5_1", "q5_0", "q4_1", "q4_0"] = "q8_0"
    type_v: Literal["f32", "f16", "bf16", "q8_0", "q5_1", "q5_0", "q4_1", "q4_0"] = "q8_0"
    kv_unified: bool = True
    offload_kqv: bool = True
    flash_attn: bool = True
    cpu_moe: bool = False
    n_cpu_moe: int = Field(default=0, ge=0, le=4096)
    moe_cache_size_gib: float = Field(default=0.0, ge=0, le=128)
    moe_cache_cpu_share: float = Field(default=0.0, ge=0, le=1)
    enable_speculative_mtp: bool = False
    mtp_draft_n_max: int = Field(default=0, ge=0, le=32)
    mtp_draft_p_min: float = Field(default=0.0, ge=0, le=1)

    def normalized(self, *, is_moe: bool) -> dict[str, Any]:
        """Keep MoE controls independent; zero them only for non-MoE models."""
        values = self.model_dump()
        if not is_moe:
            # Dense models have no MoE settings. For MoE models, CPU_MOE is
            # only the force-all-to-CPU flag; N_CPU_MOE and the cache settings
            # remain independent and valid when CPU_MOE is False.
            values["cpu_moe"] = False
            values["n_cpu_moe"] = 0
            values["moe_cache_size_gib"] = 0.0
            values["moe_cache_cpu_share"] = 0.0
        if not self.enable_speculative_mtp:
            values["mtp_draft_n_max"] = 0
            values["mtp_draft_p_min"] = 0.0
        elif values["mtp_draft_n_max"] < 1:
            raise ValueError("MTP draft_n_max must be at least 1 when MTP is enabled.")
        return values


class ModelLoadRequest(BaseModel):
    """Load a previously inspected GGUF with the user's selected settings."""

    model_path: str = Field(min_length=1, max_length=4096)
    settings: ModelRuntimeSettings
