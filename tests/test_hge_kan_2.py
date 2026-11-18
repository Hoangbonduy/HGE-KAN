"""CPU checks for the RevIN + shared linear baseline."""
import unittest

import torch

from models.HGE_KAN_2 import Model
from test_hge_kan import config, ROOT


class HGEKAN2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(2026)

    def test_shape_parameters_and_channel_independence(self):
        model = Model(config()).cpu().eval()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 49262)
        x = torch.randn(2, 512, 7)
        with torch.no_grad():
            expected = model(x, None, None, None)
            self.assertEqual(tuple(expected.shape), (2, 96, 7))
            self.assertTrue(torch.isfinite(expected).all())
            for channel in range(7):
                modified = x.clone()
                modified[:, :, channel] = modified[:, :, channel] * 5 + 17
                actual = model(modified, None, None, None)
                other = [i for i in range(7) if i != channel]
                torch.testing.assert_close(actual[:, :, other], expected[:, :, other], rtol=0, atol=0)
        alternate = Model(config(seq_len=48, pred_len=24, enc_in=3)).cpu()
        self.assertEqual(tuple(alternate(torch.randn(2, 48, 3)).shape), (2, 24, 3))
        with self.assertRaises(ValueError):
            model(torch.randn(2, 511, 7))

    def test_real_etth1_train_and_validation(self):
        path = ROOT / 'dataset' / 'ETTh1.csv'
        if not path.is_file():
            self.skipTest(f'ETTh1 smoke test blocked: missing {path}')
        from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
        exp = Exp_Long_Term_Forecast(config(model='HGE_KAN_2', label_len=0, batch_size=32))
        self.assertEqual(exp.device.type, 'cpu')
        _, train_loader = exp._get_data('train')
        _, val_loader = exp._get_data('val')
        optimizer = exp._select_optimizer()
        model = exp.model
        original = model.forecast_head.weight.detach().clone()
        model.train()
        x, y, xm, ym = [item.float().to(exp.device) for item in next(iter(train_loader))]
        optimizer.zero_grad(set_to_none=True)
        output = model(x, xm, None, ym)
        target = y[:, -96:, :]
        self.assertEqual(output.shape, target.shape)
        loss = torch.nn.functional.mse_loss(output, target)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for p in model.parameters():
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all())
        self.assertGreater(model.forecast_head.weight.grad.abs().sum().item(), 0)
        optimizer.step()
        self.assertFalse(torch.equal(original, model.forecast_head.weight.detach()))
        model.eval()
        with torch.no_grad():
            x, y, xm, ym = [item.float().to(exp.device) for item in next(iter(val_loader))]
            output = model(x, xm, None, ym)
            target = y[:, -96:, :]
            self.assertEqual(output.shape, target.shape)
            self.assertTrue(torch.isfinite(output).all())
            val_loss = torch.nn.functional.mse_loss(output, target)
            self.assertTrue(torch.isfinite(val_loss))
        print(f'HGE_KAN_2 CPU train MSE={loss.item():.6f}, validation MSE={val_loss.item():.6f}')


if __name__ == '__main__':
    unittest.main()
