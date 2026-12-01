"""Shared blocks reproduce direct dense/headwise moment fits and energies."""
import sys
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parents[2]/'src')]
import torch,pytest
from baseline_quality_cost.block_statistics import BlockMoments
from baseline_quality_cost.statistics import RidgeMoments
from baseline_quality_cost.fit_multilayer import feature_matrix,source_metric_and_energy

@pytest.mark.parametrize('dense',[False,True])
def test_reused_blocks_equal_direct_support_specific_regression(dense):
    torch.manual_seed(844);supports=[[2,0],[0,1],[1,2]];shared=BlockMoments(3,2,3,supports)
    rows=[]
    for _ in range(4):
        source=torch.randn(3,2,7,3);target=torch.randn(3,2,7,3);shared.add(source,target);rows.append((source,target))
    for layer,support in enumerate(supports):
        direct=RidgeMoments(1 if dense else 2,len(support)*(6 if dense else 3),6 if dense else 3)
        for source,target in rows:
            y=target[layer].transpose(0,1).reshape(1,7,6) if dense else target[layer]
            direct.add(feature_matrix(source,support,dense),y)
        reused=shared.moments(support,layer,dense)
        for name in ('sx','sy','xx','xy','yy'):torch.testing.assert_close(getattr(reused,name),getattr(direct,name),atol=1e-11,rtol=1e-12)
        w,b,_=direct.solve();ws,bs,_=reused.solve();torch.testing.assert_close(ws,w,atol=1e-10,rtol=1e-10);torch.testing.assert_close(bs,b,atol=1e-10,rtol=1e-10)
        e=source_metric_and_energy(direct,w.float(),b.float(),torch);es=source_metric_and_energy(reused,ws.float(),bs.float(),torch)
        for name in ('metric','residual_energy'):torch.testing.assert_close(es[name],e[name],atol=1e-10,rtol=1e-10)
