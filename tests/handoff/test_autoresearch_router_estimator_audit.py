"""Direct existing-reader probes distinguish surrogate conditioning from normalization bugs."""
from pathlib import Path
import sys
import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"scripts"))
import autoresearch_router_estimator_audit as audit


def test_existing_hard_forward_is_normalized_under_repeated_long_prefix():
    rows=[audit.replicated_case(n) for n in (1,8,256,4096)]
    assert all(r["hard_forward"]==1 for r in rows)
    norms=[r["router_gradient_norm"] for r in rows]
    assert max(norms)/min(norms)<1.00001
    assert min(norms)>1e9


def test_cap0_preserves_hard_output_but_bounds_router_response():
    old=audit.replicated_case(256);new=audit.replicated_case(256,cap=0.)
    assert old["hard_forward"]==new["hard_forward"]==1.
    assert new["router_gradient_norm"]<1.
    assert old["router_gradient_norm"]/new["router_gradient_norm"]>1e9


def test_raw_query_map_bias_and_native_gradients_match_with_cap0_and_materialized():
    old=audit.forward_gradient_case();new=audit.forward_gradient_case(0.);oracle=audit.forward_gradient_case(materialized=True)
    for other in (new,oracle):
        torch.testing.assert_close(old["output"],other["output"],atol=1e-6,rtol=1e-5)
        for name,value in old["gradients"].items():
            torch.testing.assert_close(value,other["gradients"][name],atol=1e-6,rtol=1e-5)
    assert float(old["router_gradient"].norm())>1e8
    assert float(new["router_gradient"].norm())<10.


def test_unclamped_inactive_experts_agree_when_score_below_both_caps():
    # A negative relative score passes through both unchanged.
    a=audit.replicated_case(8,inactive_score=-2.)
    b=audit.replicated_case(8,inactive_score=-2.,cap=0.)
    assert a["router_gradient"]==pytest.approx(b["router_gradient"])

