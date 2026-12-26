"""SM120 integration checks for the packed MXFP4 path."""
import os
import unittest
from unittest.mock import patch

import torch

from ..qat import QATLinear, normalize_quant_config
from .halfs.mxfp4_real import _ops
from .mxfp4_das import _MODES, quantize_mxfp4_cuda


def policy(rule):
    return {"format": "mxfp4", **{role: {"scale_rule": rule} for role in ("fwd", "dgrad", "wgrad")}}


class TestBackend(unittest.TestCase):
    @patch.dict(os.environ, FAKE_QUANT_OPS_MXFP4_BACKEND="real")
    def test_selection(self):
        config = policy("das-opt")
        self.assertEqual(normalize_quant_config(config)["backend"], "real")
        explicit = normalize_quant_config(dict(config, backend="fake"))
        self.assertEqual(explicit["backend"], "fake")
        self.assertEqual(normalize_quant_config(explicit), explicit)
        for override in (
            {"backend": "typo"},
            {"backward_requant_from": "quantized"},
            {"wgrad": {"rounding": "ef_uos", "scale_rule": "uos"}},
        ):
            with self.assertRaises(ValueError):
                normalize_quant_config({**config, **override})


@unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0), "needs SM120")
class TestMXFP4Real(unittest.TestCase):
    def test_pack(self):
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            x = torch.randn(259, 269, dtype=dtype, device="cuda").T
            x[0] = 0
            x[1, :32] = x.new_tensor([.25, .75, 1.25, 1.75, 2.5, 3.5, 5., -5.] * 4)
            x[2, 0] = float("inf")
            # Force both non-default DAS-opt choices on the same row.
            x[3, :32] = .25
            x[3, 0] = 4.
            x[3, 32:64] = 7.875
            for rule in ("floor", "das", "das-opt", "naive"):
                data, sf = _ops().pack(x, _MODES[rule])
                rows, k = len(data), data.size(1) * 2
                scales = sf.view(rows // 128, k // 128, 32, 4, 4).permute(0, 3, 2, 1, 4)
                scales = scales.reshape(rows, k // 32).view(torch.float8_e8m0fnu).float()
                codes = torch.stack((data & 15, data >> 4), -1).flatten(1).long()
                book = x.new_tensor([0, .5, 1, 1.5, 2, 3, 4, 6]).float()
                values = torch.where(codes < 8, 1, -1) * book[codes % 8] * scales.repeat_interleave(32, 1)
                ref, expected = quantize_mxfp4_cuda(x, scale_rule=rule, return_scale=True)
                if rule == "das-opt":
                    self.assertEqual(scales[3, :2].tolist(), [.5, 2.])
                torch.testing.assert_close(scales[:len(x), :expected.size(1)], expected, rtol=0, atol=0, equal_nan=True)
                torch.testing.assert_close(values[:len(x), :x.size(1)].to(dtype), ref, rtol=0, atol=0, equal_nan=True)

    def test_rollout_matches_training_forward(self):
        layer = torch.nn.Linear(128, 64, device="cuda")
        model = QATLinear(layer, dict(policy("das-opt"), backend="real"))
        x = torch.randn(2, 17, 128, device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            expected = model(x)
            with torch.no_grad():
                actual = model(x)
        self.assertFalse(actual.requires_grad)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_training(self):
        torch.manual_seed(7)
        with torch.cuda.stream(torch.cuda.Stream()):
            layer = torch.nn.Linear(259, 145, device="cuda")
            x = torch.randn(3, 47, 259, device="cuda", requires_grad=True)
            grad = torch.randn(3, 47, 145, dtype=torch.bfloat16, device="cuda")
            for rule in ("floor", "das", "das-opt", "naive"):
                def run(backend, rule=rule):
                    model = QATLinear(layer, dict(policy(rule), backend=backend))
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        y = model(x)
                    return (y.detach(), *torch.autograd.grad(y, (x, layer.weight, layer.bias), grad))

                real, fake = run("real"), run("fake")
                # The real bias addition follows the BF16 output rounding.
                for got, ref in zip(real, fake):
                    self.assertEqual(got.dtype, ref.dtype)
                    self.assertLess(float((got.float() - ref.float()).norm() / ref.float().norm()), .005)
