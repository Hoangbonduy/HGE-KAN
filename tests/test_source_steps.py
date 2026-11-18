"""Run sequential source-mixing gates on CPU before enabling the KAN."""
import unittest
import torch
from models.HGE_KAN_2 import Model
from layers.SourceMixing import gain_targets
from test_hge_kan import config, ROOT


class SourceStepTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(12)

    def test_01_zero_weights_and_destination_revin(self):
        model = Model(config(source_stage=2)).eval()
        x = torch.randn(4, 512, 7) * torch.arange(1., 8.) + torch.arange(7.) * 100
        with torch.no_grad():
            model.normalize_layer.affine_weight.copy_(torch.linspace(.5, 2., 7))
            model.normalize_layer.affine_bias.copy_(torch.linspace(-1., 1., 7))
            baseline = model(x)
            history = model.normalized_history(x)
            pair, _, weights, _ = model.pair_forecasts(history)
            self.assertEqual(model.mixer.alpha.numel(), 42)
            self.assertEqual(tuple(pair.shape), (4, 7, 6, 96))
            torch.testing.assert_close(weights, torch.zeros_like(weights))
            torch.testing.assert_close(pair, baseline.transpose(1, 2).unsqueeze(2).expand_as(pair))
            # Constant normalized forecasts invert with the destination's affine/stats.
            z = torch.ones_like(pair)
            expected = model.normalize_layer(z[:, :, 0].transpose(1, 2), 'denorm').transpose(1, 2)
            torch.testing.assert_close(model.denormalize_destinations(z), expected.unsqueeze(2).expand_as(z))

    def test_02_gain_sign_shape_shuffle_and_detach(self):
        target = torch.zeros(1, 1, 1, 1)
        real = torch.tensor([[[[1.]]]], requires_grad=True)
        shuffled = torch.tensor([[[[2.]]]], requires_grad=True)
        label = gain_targets(real, shuffled, target)
        torch.testing.assert_close(label, torch.tensor([[[[3.]]]]))
        torch.testing.assert_close(gain_targets(shuffled, real, target), -label)
        torch.testing.assert_close(gain_targets(real, real, target), torch.zeros_like(label))
        self.assertFalse(label.requires_grad)
        model = Model(config(source_stage=2))
        with torch.no_grad():
            model.mixer.alpha.fill_(.3)
        x = torch.randn(4, 512, 7)
        y = torch.randn(4, 96, 7)
        data = model.counterfactual(x, y)
        self.assertEqual(tuple(data['gain_target'].shape), (4, 7, 1, 96))
        self.assertFalse(data['gain_target'].requires_grad)
        torch.testing.assert_close(data['gain_target'], (data['shuffled']-y.transpose(1,2).unsqueeze(2)).square() - (data['real']-y.transpose(1,2).unsqueeze(2)).square())
        history = data['history'].detach()
        perm = torch.tensor([1, 2, 3, 0])
        mixed, source, weights, slots = model.mixer(history, data['slots'], perm)
        for b in range(4):
            for i in range(7):
                j = model.mixer.source_indices[i, slots[b,i,0]]
                self.assertNotEqual(i, j)
                torch.testing.assert_close(source[b,i,0], history[perm[b], j])
                torch.testing.assert_close(mixed[b,i,0], history[b,i] + weights[b,i,0]*history[perm[b],j])

    def test_03_etth1_backward_updates_linear_and_mixer(self):
        self.assertTrue((ROOT/'dataset'/'ETTh1.csv').is_file())
        from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
        exp = Exp_Long_Term_Forecast(config(model='HGE_KAN_2', source_stage=2, label_len=0))
        self.assertEqual(exp.device.type, 'cpu')
        _, loader = exp._get_data('train')
        x, y, _, _ = [v.float() for v in next(iter(loader))]
        model = exp.model
        monitored = [model.forecast_head.weight, model.mixer.alpha]
        old = [p.detach().clone() for p in monitored]
        data = model.counterfactual(x, y[:, -96:])
        target = y[:, -96:].transpose(1,2).unsqueeze(2)
        loss = (data['real']-target).square().mean() + (data['own']-target).square().mean()
        optimizer = exp._select_optimizer()
        optimizer.zero_grad()
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        for p in monitored:
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.abs().sum().item(), 0)
        optimizer.step()
        for p, previous in zip(monitored, old):
            self.assertFalse(torch.equal(p, previous))
        print(f'STEPS 1-2 ETTh1 CPU loss={loss.item():.6f}; Linear/mixer updated')


if __name__ == '__main__':
    unittest.main()
