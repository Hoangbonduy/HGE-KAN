"""CPU checks. Run: python -m unittest discover -s tests -p test_hge_kan.py -v"""
from pathlib import Path
from types import SimpleNamespace
import time
import unittest
from unittest.mock import patch

import torch

from layers.StandardNorm import Normalize
from layers.ChannelIndependentLinear import ChannelIndependentLinear as Model

ROOT = Path(__file__).resolve().parents[1]


def config(**kwargs):
    values = dict(
        model='ChannelIndependentLinear', enc_in=7, seq_len=512, label_len=48, pred_len=96,
        use_gpu=False, gpu_type='cuda', use_multi_gpu=False, use_amp=False,
        task_name='long_term_forecast', data='ETTh1', root_path=str(ROOT / 'dataset'),
        data_path='ETTh1.csv', features='M', target='OT', embed='timeF', freq='h',
        seasonal_patterns='Monthly', batch_size=4, num_workers=0,
        augmentation_ratio=0, learning_rate=1e-3,
    )
    values.update(kwargs)
    return SimpleNamespace(**values)


class HGEKANTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(2026)

    def test_shapes_and_parameters(self):
        model = Model(config()).cpu().eval()
        x = torch.randn(2, 512, 7)
        with torch.no_grad():
            y = model(x, None, None, None)
            history = model.normalize_layer(x, 'norm').transpose(1, 2)
            projected = model.forecast_head(history).transpose(1, 2)
            expected = model.normalize_layer(projected, 'denorm')
        self.assertEqual(model.forecast_head.in_features, 512)
        self.assertEqual(tuple(y.shape), (2, 96, 7))
        self.assertTrue(torch.isfinite(y).all())
        torch.testing.assert_close(y, expected)
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), 49262)
        alternate = Model(config(seq_len=48, enc_in=3, pred_len=24)).cpu()
        self.assertEqual(tuple(alternate(torch.randn(2, 48, 3)).shape), (2, 24, 3))
        with self.assertRaises(ValueError):
            alternate(torch.randn(2, 49, 3))

    def test_channel_independence(self):
        model = Model(config()).cpu().eval()
        x = torch.randn(2, 512, 7)
        with torch.no_grad():
            reference = model(x).clone()
            for j in range(7):
                changed = x.clone()
                changed[:, :, j] = changed[:, :, j] * 5 + 17
                actual = model(changed)
                others = [i for i in range(7) if i != j]
                torch.testing.assert_close(actual[:, :, others], reference[:, :, others], rtol=0, atol=0)

    def test_revin(self):
        norm = Normalize(7, affine=True).cpu()
        means = torch.tensor([-100., -3., 0., 10., 20., 500., 1000.])
        scales = torch.tensor([0.1, 0.5, 1., 2., 8., 10., 100.])
        x = torch.randn(2, 512, 7) * scales + means
        x[1] = x[1] * 2 + 50  # Distinct statistics for each sample too.
        with torch.no_grad():
            norm.affine_weight.copy_(torch.linspace(0.5, 2, 7))
            norm.affine_bias.copy_(torch.linspace(-2, 3, 7))
        normalized = norm(x, 'norm')
        torch.testing.assert_close(norm.mean, x.mean(dim=1, keepdim=True))
        torch.testing.assert_close(norm.stdev, (x.var(dim=1, unbiased=False, keepdim=True) + norm.eps).sqrt())
        torch.testing.assert_close(norm(normalized, 'denorm'), x, rtol=1e-5, atol=2e-4)

    def test_real_etth1_and_ten_second_cpu_run(self):
        csv = ROOT / 'dataset' / 'ETTh1.csv'
        if not csv.is_file():
            self.skipTest(f'Real-data smoke test BLOCKED: loader requires {csv}')
        from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
        layer_registry = {'ChannelIndependentLinear': 'layers.ChannelIndependentLinear'}
        with patch.object(Exp_Long_Term_Forecast, '_scan_models_directory', return_value=layer_registry):
            exp = Exp_Long_Term_Forecast(config())
        self.assertEqual(exp.device.type, 'cpu')
        _, train_loader = exp._get_data('train')
        val_data, val_loader = exp._get_data('val')
        optimizer = exp._select_optimizer()
        criterion = exp._select_criterion()
        model = exp.model
        monitored = [model.normalize_layer.affine_weight, model.forecast_head.weight]
        before = [p.detach().clone() for p in monitored]

        def train_step(batch):
            model.train()
            x, y, xm, ym = [v.float().to(exp.device) for v in batch]
            self.assertEqual(tuple(x.shape), (4, 512, 7))
            target = y[:, -96:, :]
            decoder = torch.cat((y[:, :48, :], torch.zeros_like(target)), dim=1)
            optimizer.zero_grad(set_to_none=True)
            forecast = model(x, xm, decoder, ym)
            self.assertEqual(forecast.shape, target.shape)
            self.assertTrue(torch.isfinite(forecast).all())
            loss = criterion(forecast, target)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            for p in model.parameters():
                self.assertIsNotNone(p.grad)
                self.assertTrue(torch.isfinite(p.grad).all())
            for p in monitored:
                self.assertGreater(p.grad.abs().sum().item(), 0)
            optimizer.step()
            self.assertTrue(all(torch.isfinite(p).all() for p in model.parameters()))
            return loss.item()

        batch = next(iter(train_loader))
        train_loss = train_step(batch)
        for old, p in zip(before, monitored):
            self.assertFalse(torch.equal(old, p.detach()))
        model.eval()
        with torch.no_grad():
            x, y, xm, ym = [v.float().to(exp.device) for v in next(iter(val_loader))]
            target = y[:, -96:, :]
            forecast = model(x, xm, None, ym)
            self.assertEqual(forecast.shape, target.shape)
            self.assertTrue(torch.isfinite(forecast).all())
            val_loss = criterion(forecast, target).item()
            self.assertTrue(torch.isfinite(torch.tensor(val_loss)))
        # Exercise the repo's validation method on one genuine loader batch.
        repo_val_loss = exp.vali(val_data, [next(iter(val_loader))], criterion)
        self.assertTrue(torch.isfinite(torch.tensor(repo_val_loss)))
        start = time.monotonic()
        steps = 0
        while time.monotonic() - start < 10:
            train_step(batch)
            steps += 1
        print(f'CPU ETTh1: train MSE={train_loss:.6f}, val MSE={val_loss:.6f}; '
              f'L=512 T=96: {steps} steps in {time.monotonic()-start:.2f}s')


if __name__ == '__main__':
    unittest.main()
