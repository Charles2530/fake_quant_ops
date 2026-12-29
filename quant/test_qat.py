"""Shared MXFP4 training entry points."""
import unittest

import torch

from . import qat


class TestMXFP4(unittest.TestCase):
    def test_method_matches_explicit_roles(self):
        for method, rule in (("ocp", "floor"), ("das", "das"), ("das-opt", "das-opt"), ("mse", "naive")):
            roles = {role: {"scale_rule": rule} for role in ("fwd", "dgrad", "wgrad")}
            self.assertEqual(
                qat.normalize_quant_config({"format": "mxfp4", "method": method}),
                qat.normalize_quant_config({"format": "mxfp4", **roles}),
            )
        with self.assertRaises(ValueError):
            qat.normalize_quant_config({"format": "mxfp4", "method": "ocp", "fwd": {"scale_rule": "das"}})

    def test_ocp_scale_at_exponent_boundary(self):
        x = torch.tensor([[0.], [128.]]).nextafter(torch.zeros(2, 1))
        q, scale = qat.quantize_mxfp4(x, return_scale=True)
        torch.testing.assert_close(scale, torch.tensor([[1.], [16.]]))
        torch.testing.assert_close(q, torch.tensor([[0.], [96.]]))

    def test_invalid_overlapping_overrides_leave_model_intact(self):
        model = torch.nn.Module()
        model.blocks = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Linear(8, 8))
        overrides = {
            "blocks": {"dgrad": {"scale_rule": "das"}},
            r"blocks\.1": {"dgrad": {"rounding": "stochastic"}},
        }
        with self.assertRaisesRegex(ValueError, "DAS requires"):
            qat.replace_blocks_linear(model, {"format": "mxfp4", "layer_overrides": overrides})
        self.assertIs(type(model.blocks[0]), torch.nn.Linear)

    def test_activation_partial_blocks(self):
        x = torch.linspace(-3, 5, 70).reshape(35, 2).T.requires_grad_()
        grad = x.detach().flip(-1)
        for size in (16, 32):
            for backward in (False, True):
                y = qat.quantize_mxfp4_activation(x, block_size=size, scale_rule="das-opt", backward_quantize=backward)
                dx, = torch.autograd.grad(y, x, grad)
                torch.testing.assert_close(y, qat.quantize_mxfp4(x, size, "mse_search"))
                expected = qat.quantize_mxfp4(grad, size, "mse_search") if backward else grad
                torch.testing.assert_close(dx, expected)
