"""Check the analytic three-scale rule against explicit reconstructions."""
import unittest

import torch
import torch.nn.functional as F

from .mxfp4_das import quantize_mxfp4_cuda, quantize_mxfp4_python


def enumerate_scales(x, axis):
    rows = x.movedim(axis, -1)
    padded = F.pad(rows, (0, -rows.shape[-1] % 32))
    blocks = padded.reshape(-1, 32).float()
    peak = blocks.abs().amax(-1, keepdim=True)
    # frexp returns one more than floor(log2(peak)) for nonzero peaks.
    exponent = torch.frexp(peak).exponent - 3
    candidates = (exponent + torch.tensor([0, -1, 1])).clamp_min(-127)
    scales = torch.exp2(candidates.double()).float()
    z = blocks[:, None, :] / scales[:, :, None]
    # Thresholds for project nearest rounding, including the FP32
    # predecessor of 0.25 that (2*z + 0.5).floor() rounds up.
    boundaries = torch.tensor([0.25 - 2**-26, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
    codebook = torch.tensor([0., 0.5, 1., 1.5, 2., 3., 4., 6.])
    magnitudes = codebook[torch.bucketize(z.abs(), boundaries, right=True)]
    decoded = (z.sign() * magnitudes * scales[:, :, None]).to(x.dtype)
    errors = (decoded.double() - blocks[:, None, :].double()).square().sum(-1)
    index = torch.arange(len(blocks)), errors.argmin(-1)
    q = decoded[index].reshape_as(padded)[..., :rows.shape[-1]].movedim(-1, axis)
    s = torch.where(peak[:, 0] == 0, 1., scales[index])
    return q, s.reshape(*rows.shape[:-1], padded.shape[-1] // 32)


class TestThreeScaleDAS(unittest.TestCase):
    def check_quantization(self, source, axis=-1, offset=False):
        expected = enumerate_scales(source, axis)
        backends = [(quantize_mxfp4_python, "cpu")]
        if torch.cuda.is_available():
            backends.extend([(quantize_mxfp4_python, "cuda"), (quantize_mxfp4_cuda, "cuda")])
        for quantize, device in backends:
            with self.subTest(dtype=source.dtype, backend=quantize.__name__, device=device):
                x = source.to(device)
                if offset:
                    x = F.pad(x.flatten(), (1, 0))[1:].reshape_as(x)
                result = quantize(x, axis=axis, scale_rule="das-opt", return_scale=True)
                for actual, reference in zip(result, expected):
                    torch.testing.assert_close(actual.cpu(), reference, rtol=0, atol=0)

    def test_thresholds(self):
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            peaks = torch.tensor([4., 4.46875, 5., 7., 8.], dtype=dtype)
            peaks = torch.cat([peaks, peaks.nextafter(torch.zeros_like(peaks)), peaks.nextafter(peaks * 2)])
            small = torch.tensor([0., 0.125, 0.25, 0.5, 0.75, 1.5], dtype=dtype)
            small = torch.cat([small, small.nextafter(torch.zeros_like(small))])
            pairs = torch.cartesian_prod(peaks, small)
            blocks = pairs[:, 1:].repeat(1, 32)
            blocks[:, 0] = pairs[:, 0]
            blocks[:, 1::2].neg_()
            self.check_quantization(blocks, offset=True)

    def test_extremes_and_ties(self):
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            info = torch.finfo(dtype)
            peaks = torch.tensor([0., info.tiny * info.eps, info.tiny, 4 * info.tiny, info.max], dtype=dtype)
            blocks = torch.zeros(len(peaks), 32, dtype=dtype)
            blocks[:, 0] = peaks
            blocks[:, 1] = -peaks
            self.check_quantization(blocks)

    def test_padding_and_axis(self):
        generator = torch.Generator().manual_seed(17)
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            source = torch.randn(7, 67, 13, generator=generator).to(dtype)
            self.check_quantization(source, axis=1)
            self.check_quantization(source[:, :0], axis=1)

    def test_nonfinite(self):
        blocks = torch.zeros(3, 32)
        blocks[:, -1] = torch.tensor([torch.inf, -torch.inf, torch.nan])
        for quantize in (quantize_mxfp4_python, quantize_mxfp4_cuda):
            if quantize is quantize_mxfp4_cuda and not torch.cuda.is_available():
                continue
            x = blocks if quantize is quantize_mxfp4_python else blocks.cuda()
            q, s = quantize(x, scale_rule="das-opt", return_scale=True)
            self.assertTrue(q.isnan().all() and s.isnan().all())
