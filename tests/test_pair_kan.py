"""Tests for window-specific residual forecasts in HGE_KAN_2 stage 5."""

from io import BytesIO
import unittest
from unittest.mock import patch

import torch

from layers.PairKAN import SplineKANLayer
from models.HGE_KAN_2 import Model
from test_hge_kan import config


def make_model(**kwargs):
    settings = dict(source_stage=5, seq_len=16, pred_len=4, enc_in=3)
    return Model(config(**(settings | kwargs)))


class PairKANTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(2026)

    def test_spline_basis_has_six_nonnegative_weights_summing_to_one(self):
        layer = SplineKANLayer(3, 2)
        x = torch.tensor([[-100.0, 0.0, 100.0], [-0.4, 0.1, 0.5]], requires_grad=True)
        basis = layer.spline_basis(x)
        self.assertEqual(basis.shape, (2, 3, 6))
        self.assertTrue((basis >= 0).all())
        torch.testing.assert_close(basis.sum(dim=-1), torch.ones_like(x))
        layer(x).sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_selects_each_window_and_horizon_group_and_denormalizes_destination(self):
        model = make_model().eval()
        with torch.no_grad():
            model.forecast_head.weight.zero_()
            model.forecast_head.bias.fill_(0.5)
            model.normalize_layer.affine_weight.copy_(torch.tensor([2.0, 3.0, 4.0]))
            model.normalize_layer.affine_bias.copy_(torch.tensor([0.5, -1.0, 1.0]))
        x = torch.randn(2, 16, 3) * torch.tensor([1.0, 3.0, 5.0])
        x += torch.tensor([10.0, 20.0, -30.0])
        residual = torch.arange(1.0, 7.0).reshape(1, 3, 2, 1).expand(2, 3, 2, 4)
        gain = torch.tensor([
            [[[2., -1.], [1., 3.]], [[0., 2.], [-1., 2.]], [[-1., 0.], [0., -1.]]],
            [[[1., 2.], [2., 1.]], [[1., 0.], [2., 0.]], [[0., 2.], [1., 3.]]],
        ])
        expected_correction = torch.tensor([
            [[1., 1., 2., 2.], [0., 0., 3., 3.], [0., 0., 0., 0.]],
            [[2., 2., 1., 1.], [4., 4., 0., 0.], [6., 6., 6., 6.]],
        ]).transpose(1, 2)
        norm = model.normalize_layer
        expected = ((0.5 + expected_correction - norm.affine_bias) /
                    (norm.affine_weight + norm.eps ** 2))
        expected = expected * (x.var(dim=1, keepdim=True, unbiased=False) + norm.eps).sqrt()
        expected = expected + x.mean(dim=1, keepdim=True)
        torch.testing.assert_close(model.pair_kan.source_indices, torch.tensor([[1, 2], [0, 2], [0, 1]]))
        with torch.no_grad(), patch.object(model.pair_kan, 'forward', return_value=(residual, gain)):
            torch.testing.assert_close(model(x), expected)

    def test_gain_targets_compare_own_and_pair_group_mse(self):
        model = make_model(pred_len=5)
        with torch.no_grad():
            model.forecast_head.weight.zero_()
            model.forecast_head.bias.zero_()
        x = torch.tensor([-1., 1.]).repeat(8).view(1, 16, 1).expand(1, 16, 3)
        truth = torch.ones(1, 5, 3) * (1 + model.normalize_layer.eps) ** 0.5
        residual = torch.zeros(1, 3, 2, 5, requires_grad=True)
        with torch.no_grad():
            residual[:, :, 0, :3] = 1.
            residual[:, :, 0, 3:] = -1.
        gain = torch.zeros(1, 3, 2, 2, requires_grad=True)
        with patch.object(model.pair_kan, 'forward', return_value=(residual, gain)):
            losses = model.training_outputs(x, truth)
        expected = torch.tensor([[1., -3.], [0., 0.]]).expand(1, 3, 2, 2)
        expected = expected * (1 + model.normalize_layer.eps)
        torch.testing.assert_close(losses['gain_target'], expected)
        self.assertFalse(losses['gain_target'].requires_grad)
        torch.testing.assert_close(
            losses['loss'], losses['own_loss'] + losses['source_loss'] + losses['gain_loss']
        )

    def test_gain_gradient_isolated_and_joint_training_updates_all_parts(self):
        model = make_model()
        x = torch.randn(2, 16, 3)
        truth = torch.randn(2, 4, 3)
        losses = model.training_outputs(x, truth)
        losses['gain_loss'].backward(retain_graph=True)
        self.assertTrue(all(p.grad is not None for p in model.pair_kan.gain_head.parameters()))
        for name, parameter in model.named_parameters():
            if not name.startswith('pair_kan.gain_head.'):
                self.assertIsNone(parameter.grad, name)
        model.zero_grad(set_to_none=True)
        losses['loss'].backward()
        for name, parameter in model.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
            self.assertGreater(parameter.grad.abs().sum().item(), 0, name)

    def test_checkpoint_round_trip(self):
        model = make_model().eval()
        checkpoint = BytesIO()
        torch.save(model.state_dict(), checkpoint)
        checkpoint.seek(0)
        restored = make_model().eval()
        restored.load_state_dict(torch.load(checkpoint, weights_only=True))
        x = torch.randn(2, 16, 3)
        with torch.no_grad():
            self.assertEqual(model(x).shape, (2, 4, 3))
            torch.testing.assert_close(model(x), restored(x), rtol=0, atol=0)

    def test_one_channel_falls_back_to_own(self):
        model = make_model(enc_in=1)
        x = torch.randn(2, 16, 1)
        truth = torch.randn(2, 4, 1)
        losses = model(x, target=truth)
        torch.testing.assert_close(losses['loss'], (model(x) - truth).square().mean())
        self.assertEqual(losses['source_loss'].item(), 0)
        self.assertEqual(losses['gain_loss'].item(), 0)

    def test_single_step_and_singleton_batch_train_on_the_near_group(self):
        model = make_model(pred_len=1)
        x = torch.randn(1, 16, 3)
        truth = torch.randn(1, 1, 3)
        losses = model.training_outputs(x, truth)
        self.assertEqual(losses['gain_target'].shape, (1, 3, 2, 1))
        self.assertGreater(losses['gain_loss'].item(), 0)
        losses['loss'].backward()
        self.assertEqual(model(x).shape, truth.shape)


if __name__ == '__main__':
    unittest.main()
