"""Selection/fallback and horizon gathering without any test-label input."""
import importlib.util
from pathlib import Path
import unittest
import torch

path=Path(__file__).resolve().parents[1]/'scripts/diagnose_source_selection.py'
spec=importlib.util.spec_from_file_location('diagnostics',path)
diag=importlib.util.module_from_spec(spec)
spec.loader.exec_module(diag)


class DiagnosticTests(unittest.TestCase):
    def test_measured_selection_with_self_fallback(self):
        gain=torch.tensor([[[1.,-3.],[2.,2.]], [[-1.,-1.],[0.,0.]]])
        torch.testing.assert_close(diag.choose_sources(gain),torch.tensor([1,-1]))
        torch.testing.assert_close(diag.choose_sources(gain,True),torch.tensor([[1,1],[-1,-1]]))
        changed=torch.tensor([[[4.,-6.],[-3.,2.]], [[-1.,-1.],[0.,0.]]])
        torch.testing.assert_close(diag.choose_sources(changed,True),torch.tensor([[0,1],[-1,-1]]))

    def test_gather_fixed_and_per_horizon(self):
        own=torch.arange(12.).reshape(2,2,3)
        pairs=torch.stack((own+10,own+20),dim=2)
        expected=own.clone(); expected[:,0]+=20
        torch.testing.assert_close(diag.gather_forecast(own,pairs,torch.tensor([1,-1])),expected)
        choices=torch.tensor([[0,-1,1],[-1,0,1]])
        expected=own+torch.tensor([[10.,0.,20.],[0.,10.,20.]])
        torch.testing.assert_close(diag.gather_forecast(own,pairs,choices),expected)

    def test_streaming_gain_and_effects_match_direct_computation(self):
        torch.manual_seed(1)
        own=torch.randn(5,2,3); pairs=torch.randn(5,2,2,3); target=torch.randn(5,2,3)
        stats=diag.Statistics()
        stats.add(own[:2],pairs[:2],target[:2]);stats.add(own[2:],pairs[2:],target[2:])
        result=stats.finish()
        off=(own.double()-target.double()).square().mean(0)
        on=(pairs.double()-target.double().unsqueeze(2)).square().mean(0)
        torch.testing.assert_close(result['gain'],off.unsqueeze(1)-on)
        torch.testing.assert_close(result['delta_max'],(pairs.double()-own.double().unsqueeze(2)).abs().amax(0))


if __name__=='__main__':
    unittest.main()
