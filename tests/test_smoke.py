"""Basic smoke tests for simt-superopt (no GPU required)."""
from pathlib import Path
import numpy as np
import torch

from simt_superopt import Cfg, SimtSuperoptLM, emitter as E, forward_qat_logits
from simt_superopt.holdout_tasks import ALL_HOLDOUTS


def test_model_forward():
    model = SimtSuperoptLM(Cfg(vocab_size=256, max_seq_len=320)).eval()
    x = torch.randint(0, 256, (2, 16))
    with torch.no_grad():
        logits = forward_qat_logits(model, x, qat=True)
    assert logits.shape == (2, 16, 256)


def test_verifier_and_emitter():
    v = E.SimtVerifierV3()
    sp = ALL_HOLDOUTS["H5"]()
    arr = np.array([sp.incumbent], dtype=np.int32)
    lens = np.array([len(sp.incumbent)], dtype=np.int32)
    out, _, _ = v.eval_probes(arr, lens, sp.sg_size, sp.n_in, sp.n_out, sp.inp64, pool=sp.pool, nthreads=2)
    assert np.array_equal(out[0], sp.ref64)
    cpp = E.emit_sycl_cpp(sp.incumbent, pool=sp.pool, sg_size=sp.sg_size)
    assert "reduce_over_group" in cpp


if __name__ == "__main__":
    test_model_forward()
    test_verifier_and_emitter()
    print("All smoke tests passed.")
