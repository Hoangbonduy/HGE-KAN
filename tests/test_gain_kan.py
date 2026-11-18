"""CPU gates for steps 3-4 and integration into the forecasting experiment."""
import io
import unittest
import torch
from layers.GainKAN import GainKAN, chebyshev_basis
from models.HGE_KAN_2 import Model
from test_hge_kan import config, ROOT


class GainKANTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(56)

    def test_01_horizon_shape_and_shared_network(self):
        for horizon in (96, 336):
            model = Model(config(source_stage=4, pred_len=horizon)).cpu()
            x = torch.randn(2, 512, 7)
            score = model.score_sources(x)
            self.assertEqual(tuple(score.shape), (2, 7, 6, horizon))
            self.assertTrue(torch.isfinite(score).all())
            self.assertEqual(tuple(model.gain_kan.network[0].coefficients.shape), (1026, 8, 4))
            self.assertEqual(tuple(model.gain_kan.network[1].coefficients.shape), (8, 8, 4))
            self.assertEqual(len([name for name, _ in model.named_modules() if name == 'gain_kan']), 1)

    def test_02_kan_fits_synthetic_chebyshev_gain(self):
        torch.manual_seed(91)
        kan = GainKAN(512, 96)
        context = torch.randn(4, 1026)
        coefficients = torch.zeros(4, 8)
        coefficients[:, 0] = .5 * context[:, 0]
        coefficients[:, 1] = .25 * context[:, 1]
        coefficients[:, 2] = -.15
        target = coefficients @ chebyshev_basis(torch.linspace(-1, 1, 96), 8).T
        optimizer = torch.optim.Adam(kan.parameters(), lr=.005)
        initial = torch.nn.functional.mse_loss(kan(context), target).item()
        old = [p.detach().clone() for p in kan.parameters()]
        for _ in range(150):
            optimizer.zero_grad()
            loss = torch.nn.functional.mse_loss(kan(context), target)
            loss.backward()
            for p in kan.parameters():
                self.assertIsNotNone(p.grad)
                self.assertTrue(torch.isfinite(p.grad).all())
            optimizer.step()
        final = torch.nn.functional.mse_loss(kan(context), target).item()
        self.assertLess(final, initial * .2)
        self.assertTrue(any(not torch.equal(p, before) for p, before in zip(kan.parameters(), old)))
        print(f'Synthetic gain fit: {initial:.6f} -> {final:.6f}')

    def test_03_three_losses_detached_targets_and_gradients(self):
        model = Model(config(source_stage=4))
        with torch.no_grad():
            model.mixer.alpha.fill_(.2)
        data = model.training_outputs(torch.randn(4, 512, 7), torch.randn(4, 96, 7))
        self.assertEqual(tuple(data['gain_target'].shape), (4, 7, 96))
        self.assertFalse(data['gain_target'].requires_grad)
        self.assertIsNone(data['gain_target'].grad_fn)
        torch.testing.assert_close(data['loss'], data['own_loss'] + data['source_loss'] + data['gain_loss'])
        data['loss'].backward()
        for p in model.parameters():
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all())
        for module in (model.forecast_head, model.mixer, model.gain_kan):
            self.assertGreater(sum(p.grad.abs().sum().item() for p in module.parameters()), 0)
        # The repo can have a final minibatch of size one: gain loss is masked.
        single = model.training_outputs(torch.randn(1, 512, 7), torch.randn(1, 96, 7))
        self.assertEqual(single['gain_loss'].item(), 0)
        self.assertTrue(torch.isfinite(single['loss']))

    def test_04_selection_history_only_and_checkpoint_roundtrip(self):
        from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
        exp = Exp_Long_Term_Forecast(config(model='HGE_KAN_2', source_stage=4))
        x = torch.randn(2, 512, 7)
        with torch.no_grad():
            exp.model.mixer.alpha.fill_(.3)
        # Calibration must be invariant to every future value and mark.
        exp._calibrate_sources([(x, torch.randn(2, 96, 7), None, None)])
        first = exp.model.selected_slots.clone()
        exp._calibrate_sources([(x, torch.full((2, 96, 7), float('nan')), None, None)])
        torch.testing.assert_close(exp.model.selected_slots, first)
        # Force a known highest-scoring source for each destination.
        scores = torch.zeros(7, 6, 96)
        chosen = torch.arange(7) % 6
        scores[torch.arange(7), chosen] = 3
        ids = exp.model.select_sources(scores)
        self.assertTrue((ids != torch.arange(7)).all())
        torch.testing.assert_close(exp.model.selected_slots, chosen)
        with torch.no_grad():
            history = exp.model.normalized_history(x)
            pairs, _, _, _ = exp.model.pair_forecasts(history)
            expected = pairs[torch.arange(2)[:,None], torch.arange(7)[None,:], chosen[None,:]].transpose(1,2)
            actual = exp.model(x)
            torch.testing.assert_close(actual, expected)
        buffer = io.BytesIO()
        torch.save(exp.model.state_dict(), buffer)
        buffer.seek(0)
        restored = Model(config(source_stage=4))
        restored.load_state_dict(torch.load(buffer, weights_only=True))
        torch.testing.assert_close(restored(x), actual)

    def test_05_real_etth1_experiment_loss_and_validation(self):
        self.assertTrue((ROOT/'dataset'/'ETTh1.csv').is_file())
        from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
        exp = Exp_Long_Term_Forecast(config(model='HGE_KAN_2', source_stage=4, label_len=0))
        _, loader = exp._get_data('train')
        val_data, val_loader = exp._get_data('val')
        x, y, xm, ym = [v.float() for v in next(iter(loader))]
        optimizer = exp._select_optimizer()
        old = {n: p.detach().clone() for n,p in exp.model.named_parameters()}
        optimizer.zero_grad()
        loss = exp._training_loss(x, xm, torch.zeros_like(y), ym, y[:,-96:], exp._select_criterion())
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for p in exp.model.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())
        optimizer.step()
        for prefix in ('forecast_head', 'mixer', 'gain_kan'):
            self.assertTrue(any(not torch.equal(old[n], p) for n,p in exp.model.named_parameters() if n.startswith(prefix)))
        small_val = [next(iter(val_loader))]
        exp._calibrate_sources(small_val)
        val_loss = exp.vali(val_data, small_val, exp._select_criterion())
        self.assertTrue(torch.isfinite(torch.tensor(val_loss)))
        print(f'Full model ETTh1 CPU training loss={loss.item():.6f}, validation MSE={val_loss:.6f}')


if __name__ == '__main__':
    unittest.main()
