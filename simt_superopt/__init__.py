"""SIMT SuperOpt: L2-SRAM-resident neural proposal model + verified search for SYCL micro-kernels."""
from .model import Cfg, SimtSuperoptLM, count_params
from .quant import export_int8, forward_qat_logits, load_int8_to_model

__all__ = [
    "Cfg",
    "SimtSuperoptLM",
    "count_params",
    "export_int8",
    "forward_qat_logits",
    "load_int8_to_model",
]
