"""Shared Linear for fake-quantized and packed MXFP4 training."""
import copy
import hashlib
import math
import os
import re
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar

import torch
from torch import nn
from torch.nn import functional as F

from .ops.mxfp4_das import _MODES as _B32_RULES
from .ops.mxfp4_das import _DTYPES, _qdq_nearest, quantize_mxfp4_cuda, quantize_mxfp4_python


class _Registry(dict):
    def __call__(self, name):
        def register(cls):
            self[name] = cls
            return cls
        return register


QUANTIZER_REGISTER = _Registry()

class _FakeQuantizer:
    def __init__(self, config):
        self.symmetric = config.get("symmetric", True)
        self.granularity = config["granularity"]
        self.group_size = config.get("group_size")

    def _view(self, x):
        if self.granularity == "per_tensor":
            return x.reshape(-1)
        if self.granularity == "per_group":
            if x.shape[-1] % self.group_size:
                raise ValueError(f"Last dimension {x.shape[-1]} is not divisible by group_size={self.group_size}.")
            return x.reshape(*x.shape[:-1], x.shape[-1] // self.group_size, self.group_size)
        return x

    def __call__(self, x):
        with torch.no_grad():
            value = self.quantize(x.detach().float()).to(x.dtype)
        return value + (x - x.detach())


@QUANTIZER_REGISTER("int4")
class INT4FakeQuantizer(_FakeQuantizer):
    def quantize(self, x):
        view = self._view(x)
        if self.symmetric:
            scale = view.abs().amax(dim=-1, keepdim=True).clamp_min(1e-5) / 7.0
            return ((view / scale).round().clamp(-8, 7) * scale).reshape_as(x)
        minimum = view.amin(dim=-1, keepdim=True).clamp(max=0)
        maximum = view.amax(dim=-1, keepdim=True).clamp(min=0)
        scale = (maximum - minimum).clamp_min(1e-5) / 15.0
        zero_point = (-minimum / scale).round().clamp(0, 15)
        quantized = ((view / scale).round() + zero_point).clamp(0, 15)
        return ((quantized - zero_point) * scale).reshape_as(x)


@QUANTIZER_REGISTER("nvfp4")
class NVFP4FakeQuantizer(_FakeQuantizer):
    def quantize(self, x):
        view = self._view(x)
        absmax = x.abs().amax().clamp_min(1e-12)
        global_scale = 2688.0 / absmax
        scale = view.abs().amax(dim=-1, keepdim=True) / absmax * 448.0
        scale = scale.clamp(torch.finfo(torch.float8_e4m3fn).tiny, 448.0).to(torch.float8_e4m3fn).float()
        normalized = (view * global_scale / scale).clamp(-6.0, 6.0)
        magnitude = normalized.abs()
        step = torch.where(magnitude < 2, 0.5, torch.where(magnitude < 4, 1.0, 2.0))
        discrete = (magnitude / step).round() * step * normalized.sign()
        return (discrete * scale / global_scale).reshape_as(x)


@QUANTIZER_REGISTER("mxfp4")
class MXFP4FakeQuantizer(_FakeQuantizer):
    minus_exp = None

    def quantize(self, x):
        from .ops.mxfp import _quantize_mx

        return _quantize_mx(x, scale_bits=8, elem_format="fp4_e2m1", axes=-1,
                            block_size=self.group_size, minus_exp=self.minus_exp)


@QUANTIZER_REGISTER("mxfp4_auto")
class MXFP4AutoFakeQuantizer(MXFP4FakeQuantizer):
    minus_exp = "auto"


QUANTIZER_REGISTER["mxfp4_b16"] = MXFP4FakeQuantizer
_FORMATS = {"mxfp4": 32, "mxfp4_auto": 32, "mxfp4_b16": 16, "nvfp4": 16, "int4": 32}
_RULES = set(_B32_RULES) | {"floor_plus1", "uos", "oas", "mse_search"}


def mxfp4_policy(method: str, backward_quantize: bool = True) -> dict:
    """Build a B32 policy. Disabled backward roles multiply the raw operands."""
    rules = {"ocp": "floor", "mse": "naive", "das": "das", "das-opt": "das-opt", "uos": "floor", "ef-uos": "floor"}
    if not isinstance(method, str) or method not in rules:
        raise ValueError(f"Unknown MXFP4 method {method!r}. Choose from {tuple(rules)}")
    policy = {"format": "mxfp4", "block_size": 32, "backward_requant_from": "raw"}
    for role in ("fwd", "dgrad", "wgrad"):
        policy[role] = {"scale_rule": rules[method]} if role == "fwd" or backward_quantize else {"enabled": False}
    if method in ("uos", "ef-uos"):
        if not backward_quantize:
            raise ValueError(f"{method} requires backward_quantize=true for WGRAD")
        policy["wgrad"] = {"scale_rule": "uos", "rounding": "ef_uos" if method == "ef-uos" else "uos_rne"}
    return policy


def normalize_quant_config(config):
    """Validate both legacy operand configs and per-GEMM configs, idempotently.

    Legacy mxfp4_auto retains its two-candidate floor/floor-1 behavior. New
    mse_search is deliberately a separate, three-candidate rule.
    """
    if config is None:
        return None
    if not isinstance(config, Mapping):
        raise ValueError("quant must be a mapping")
    config = copy.deepcopy(dict(config))
    if "method" in config:
        if config.get("format") != "mxfp4" or {"fwd", "dgrad", "wgrad", "operand_specs"} & config.keys():
            raise ValueError("quant.method requires MXFP4 without explicit GEMM or operand policies")
        method = config.pop("method")
        if method in ("uos", "ef-uos") and not config.get("quantize_backward", True):
            raise ValueError(f"{method} requires quantize_backward=true")
        config = {**mxfp4_policy(method), **config}
    common = {"backward_requant_from", "seed", "layer_overrides"}
    legacy_specs = None
    validate_specs = "operand_specs" in config
    if "operand_specs" in config:
        legacy_specs = config.pop("operand_specs")
    if "weight" in config:
        if set(config) - ({"weight", "act", "grad_output"} | common):
            raise ValueError("Cannot mix legacy operand fields and per-GEMM fields")
        if config["weight"] is None:
            raise ValueError("quant.weight is required")
        result = {}
        for role in ("weight", "act", "grad_output"):
            if role == "grad_output" and role not in config:
                continue
            spec = config.get(role)
            if spec is None:
                result[role] = None
                continue
            if not isinstance(spec, Mapping) or set(spec) - {"bit", "symmetric", "granularity", "group_size"}:
                raise ValueError(f"Invalid quant.{role} fields")
            bit, granularity = spec.get("bit"), spec.get("granularity")
            if bit not in _FORMATS:
                raise ValueError(f"Invalid quant.{role}.bit={bit!r}")
            symmetric = spec.get("symmetric", True)
            if type(symmetric) is not bool or (bit != "int4" and not symmetric):
                raise ValueError(f"Invalid quant.{role}.symmetric")
            allowed = {"per_tensor", "per_group", "per_channel" if role == "weight" else "per_token"}
            if granularity not in allowed:
                raise ValueError(f"Invalid quant.{role}.granularity")
            normalized = dict(bit=bit, symmetric=symmetric, granularity=granularity)
            if granularity == "per_group":
                size = spec.get("group_size")
                if type(size) is not int or size <= 0:
                    raise ValueError("group_size must be a positive integer")
                normalized["group_size"] = size
            elif "group_size" in spec:
                raise ValueError("group_size is only valid for per_group")
            if bit != "int4" and (granularity != "per_group" or normalized.get("group_size") != _FORMATS[bit]):
                raise ValueError(f"{bit} requires granularity=per_group and group_size={_FORMATS[bit]}; use mxfp4_b16 for the old ablation")
            result[role] = normalized
        if result.get("grad_output") is not None:
            bit = result["grad_output"]["bit"]
            if bit == "int4" or any(result[r] is None or result[r]["bit"] != bit for r in ("weight", "act")):
                raise ValueError("quant.weight, quant.act and quant.grad_output must use the same format for backward")
        legacy_specs = result
        bit = result["weight"]["bit"]
        config = {
            "format": bit if bit != "mxfp4_auto" else "mxfp4",
            "block_size": result["weight"].get("group_size", _FORMATS[bit]),
            "quantize_backward": result.get("grad_output") is not None,
            **{k: v for k, v in config.items() if k in common},
        }
    allowed = {"backend", "format", "block_size", "fwd", "dgrad", "wgrad", "quantize_backward"} | common
    if set(config) - allowed or config.get("format") not in {"mxfp4", "mxfp4_b16", "nvfp4", "int4"}:
        raise ValueError("Invalid per-GEMM quant format or fields")
    fmt = config["format"]
    size = config.get("block_size", _FORMATS[fmt])
    if type(size) is not int or size <= 0 or (legacy_specs is None and fmt != "int4" and size != _FORMATS[fmt]):
        raise ValueError(f"{fmt} requires block_size={_FORMATS[fmt]}")
    backward = config.get("quantize_backward", True)
    if type(backward) is not bool:
        raise ValueError("quantize_backward must be a boolean")
    result = dict(format=fmt, block_size=size, quantize_backward=backward)
    # Half-S builds per-GEMM policies internally. Explicit policy settings
    # take precedence over a process-wide choice for MXFP4 projections.
    default_backend = "fake"
    if fmt == "mxfp4" and legacy_specs is None:
        default_backend = os.getenv("FAKE_QUANT_OPS_MXFP4_BACKEND", "fake")
    backend = config.get("backend", default_backend)
    if backend not in ("real", "fake"):
        raise ValueError("quant.backend must be 'real' or 'fake'")
    if fmt == "mxfp4" or "backend" in config:
        result["backend"] = backend
    if backend == "real" and (
        fmt != "mxfp4" or size != 32 or legacy_specs is not None or not backward
        or config.get("backward_requant_from", "raw") != "raw"
    ):
        raise ValueError("Real MXFP4 requires per-GEMM B32 policies, quantize_backward=true and raw backward inputs")
    for role in ("fwd", "dgrad", "wgrad"):
        spec = config.get(role, {})
        if not isinstance(spec, Mapping) or set(spec) - {"scale_rule", "rounding", "transform", "center", "enabled"}:
            raise ValueError(f"Invalid quant.{role} fields")
        spec = {**dict(scale_rule="floor", rounding="nearest", transform="none", enabled=True), **spec}
        if role == "wgrad":
            spec.setdefault("center", False)
        if spec["scale_rule"] not in _RULES or spec["rounding"] not in {"nearest", "stochastic", "ef", "ef_uos", "uos_rne"} or spec["transform"] not in {"none", "rht32", "rht128"}:
            raise ValueError(f"Invalid quant.{role} policy")
        if spec["scale_rule"] == "das" and (fmt != "mxfp4" or size != 32 or spec["rounding"] not in {"nearest", "ef"} or spec["transform"] != "none"):
            raise ValueError("DAS requires MXFP4 B32 nearest or EF rounding without a transform")
        if spec["scale_rule"] in {"naive", "das-opt"} and (
            fmt != "mxfp4" or size != 32 or spec["rounding"] != "nearest" or spec["transform"] != "none"
        ):
            name = "Direct MSE" if spec["scale_rule"] == "naive" else "DAS-opt"
            raise ValueError(f"{name} requires MXFP4 B32 nearest rounding without a transform")
        if spec["rounding"] in {"ef", "ef_uos", "uos_rne"} and (role != "wgrad" or fmt != "mxfp4" or size != 32 or spec["transform"] != "none" or spec.get("center", False)):
            raise ValueError("Error feedback requires uncentered MXFP4 B32 WGRAD with no transform")
        if spec["rounding"] == "ef_uos" and spec["scale_rule"] != "uos":
            raise ValueError("ef_uos compatibility mode requires scale_rule=uos")
        if role == "fwd" and spec["rounding"] == "stochastic":
            raise ValueError("Stochastic rounding is forbidden in fwd")
        if type(spec["enabled"]) is not bool or type(spec.get("center", False)) is not bool or (role != "wgrad" and "center" in spec):
            raise ValueError("center is a WGRAD-only boolean; enabled must be boolean")
        if fmt in {"int4", "nvfp4"} and (spec["scale_rule"] != "floor" or spec["rounding"] != "nearest"):
            raise ValueError("INT4/NVFP4 currently support only their legacy nearest scale rule")
        if backend == "real" and spec["enabled"] and (
            spec["scale_rule"] not in _B32_RULES
            or spec["rounding"] != "nearest" or spec["transform"] != "none" or spec.get("center")
        ):
            raise ValueError(f"Real MXFP4 {role} requires floor/das/das-opt/naive, nearest, no transform or centering")
        result[role] = spec
    source = config.get("backward_requant_from", "raw")
    if source not in {"raw", "quantized"}:
        raise ValueError("backward_requant_from must be raw or quantized")
    seed = config.get("seed", 17)
    if type(seed) is not int:
        raise ValueError("quant.seed must be an integer")
    overrides = config.get("layer_overrides", {})
    if not isinstance(overrides, Mapping):
        raise ValueError("layer_overrides must map regular expressions to overrides")
    for pattern, patch in overrides.items():
        re.compile(pattern)
        if not isinstance(patch, Mapping) or "layer_overrides" in patch:
            raise ValueError("Invalid layer override")
    result.update(backward_requant_from=source, seed=seed, layer_overrides=dict(overrides))
    if legacy_specs is not None:
        # Validate untrusted normalized mappings without allowing recursion.
        if not isinstance(legacy_specs, Mapping) or set(legacy_specs) - {"weight", "act", "grad_output"}:
            raise ValueError("Invalid legacy operand_specs")
        if validate_specs:
            legacy_specs = normalize_quant_config(dict(legacy_specs)).get("operand_specs", legacy_specs)
        # Homogeneous MXFP4/NVFP4 maps directly to per-GEMM policies. Keep
        # exceptional legacy granularity/mixed-format/auto behavior explicit.
        weight = legacy_specs.get("weight")
        migrated = (weight is not None and weight["bit"] in {"mxfp4", "mxfp4_b16", "nvfp4"}
                    and weight == legacy_specs.get("act")
                    and legacy_specs.get("grad_output") in (None, weight))
        if not migrated:
            expected_format = "mxfp4" if weight["bit"] == "mxfp4_auto" else weight["bit"]
            defaults = dict(scale_rule="floor", rounding="nearest", transform="none", enabled=True)
            if (result["format"] != expected_format or result["block_size"] != weight.get("group_size", _FORMATS[weight["bit"]])
                    or result["quantize_backward"] != (legacy_specs.get("grad_output") is not None)
                    or any(result[r] != {**defaults, **({"center": False} if r == "wgrad" else {})} for r in ("fwd", "dgrad", "wgrad"))):
                raise ValueError("Migrate exceptional legacy operand_specs to the new format config before using GEMM policy overrides")
            result["operand_specs"] = legacy_specs
    # Validate every override even when it matches no layer.
    for patch in overrides.values():
        merged = copy.deepcopy(result)
        merged["layer_overrides"] = {}
        _merge(merged, patch)
        normalize_quant_config(merged)
    return result


def _merge(dst, patch):
    for key, value in patch.items():
        if isinstance(value, Mapping) and isinstance(dst.get(key), Mapping):
            _merge(dst[key], value)
        else:
            dst[key] = copy.deepcopy(value)


def layer_config(config, name):
    result = normalize_quant_config(config)
    overrides = result.pop("layer_overrides")
    for pattern, patch in overrides.items():
        if re.search(pattern, name):
            _merge(result, patch)
    return normalize_quant_config(result)


_QUANTIZATION_CALL = ContextVar("mxfp4_quantization_call", default=None)
_QUANTIZATION_REPLAY = ContextVar("mxfp4_quantization_replay", default=None)


def _call_identity(global_iter, call_index=0, rank=None):
    if rank is None:
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    identity = (global_iter, call_index, rank)
    if any(type(value) is not int or value < 0 for value in identity):
        raise ValueError("global_iter, call_index and rank must be nonnegative integers")
    return identity


@contextmanager
def quantization_call(global_iter, call_index, rank=None):
    """Scope one logical student forward; checkpoint replay is not a new call.

    Tag checkpoint inputs through saved-tensor hooks, so unpack restores the
    identity before any block replay (including nonlinearities before the
    first QATLinear backward). The tag stores only three Python integers.
    No global RNG state or module counters are changed by this scope.
    """
    token = _QUANTIZATION_CALL.set(_call_identity(global_iter, call_index, rank))
    identity = _QUANTIZATION_CALL.get()
    def pack(tensor):
        return tensor.detach(), identity
    def unpack(saved):
        tensor, saved_identity = saved
        _QUANTIZATION_REPLAY.set((torch._C._current_graph_task_id(), saved_identity))
        return tensor
    try:
        with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
            yield
    finally:
        _QUANTIZATION_CALL.reset(token)


def deterministic_seed(seed, step, layer_id, role, operand=""):
    identity = _call_identity(step) if type(step) is int else _call_identity(*step)
    # Configured seed and operand namespace supplement the required identity.
    text = repr((seed, *identity, layer_id, role, operand)).encode()
    return int.from_bytes(hashlib.sha256(text).digest()[:8], "little") % (2**63 - 1)


def _generator(device, seed):
    return torch.Generator(device=device).manual_seed(seed)


def _fp4_nearest(blocks, exponent):
    scale = 2.0 ** (exponent - 2).clamp_min(-127)
    scale = torch.where(exponent - 2 > 127, float("nan"), scale)
    return _qdq_nearest(blocks / scale, scale), scale


def quantize_mxfp4(x, block_size=32, scale_rule="floor", rounding="nearest", *, generator=None, return_scale=False):
    """E2M1/E8M0 reference; UOS/OAS ported from Half-S quant_rows.

    Like Half-S train_mxfp_policies.quant_kernel, SR promotes a scale that
    would clip at 6. This guard is needed for unbiased rounding. No implicit
    3/4 prescale or 16/9 GEMM compensation is used.
    """
    if block_size not in (16, 32) or scale_rule not in _RULES | {"legacy_auto"} or rounding not in {"nearest", "stochastic"}:
        raise ValueError("Invalid MXFP4 quantization policy")
    if scale_rule in _B32_RULES and (scale_rule != "floor" or x.dtype in _DTYPES or x.is_cuda):
        if block_size == 32 and rounding == "nearest":
            qdq = quantize_mxfp4_cuda if x.is_cuda else quantize_mxfp4_python
            return qdq(x, scale_rule=scale_rule, return_scale=return_scale)
        if scale_rule != "floor":
            raise ValueError(f"{scale_rule} requires MXFP4 B32 nearest rounding")
    shape, dtype = x.shape, x.dtype
    pad = -shape[-1] % block_size
    blocks = F.pad(x.detach().float(), (0, pad)).reshape(-1, block_size)
    maximum = blocks.abs().amax(-1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny)
    log = maximum.log2()
    exponent = log.floor()
    if scale_rule in {"uos", "oas"}:
        # Exact phase comparison and strict > from probe_tensor_operators.py.
        threshold = math.log2((7.25 if scale_rule == "uos" else 7.) / 4)
        exponent = exponent + (log - log.floor() > threshold)
    elif scale_rule == "floor_plus1":
        exponent = exponent + 1
    elif scale_rule in {"mse_search", "legacy_auto"}:
        # Floor wins ties, then floor-1, then floor+1.
        candidates = [exponent, exponent - 1]
        if scale_rule == "mse_search":
            candidates.append(exponent + 1)
        errors = torch.stack([(_fp4_nearest(blocks, e)[0] - blocks).square().sum(-1) for e in candidates])
        indices = errors.argmin(0)
        exponent = torch.stack(candidates).gather(0, indices[None, :, None]).squeeze(0)
    if rounding == "nearest":
        result, scale = _fp4_nearest(blocks, exponent)
    else:
        if generator is None:
            raise ValueError("SR requires an explicit local generator")
        scale = torch.exp2((exponent - 2).clamp(-127, 127))
        scale = torch.where(maximum > 6 * scale, scale * 2, scale)
        a = (blocks / scale).abs().clamp_max(6)
        lo = torch.where(a >= 4, 4., torch.where(a >= 3, 3., torch.where(a >= 2, 2., torch.where(a >= 1.5, 1.5, torch.where(a >= 1, 1., torch.where(a >= .5, .5, 0.))))))
        hi = torch.where(a < .5, .5, torch.where(a < 1, 1., torch.where(a < 1.5, 1.5, torch.where(a < 2, 2., torch.where(a < 3, 3., torch.where(a < 4, 4., 6.))))))
        u = torch.rand(a.shape, device=a.device, generator=generator)
        result = torch.where(u < (a - lo) / (hi - lo), hi, lo) * blocks.sign() * scale
    result = result.reshape(*shape[:-1], shape[-1] + pad)[..., :shape[-1]].to(dtype)
    return (result, scale.reshape(*shape[:-1], -1)) if return_scale else result


def _activation_qdq(x, block_size, scale_rule):
    if block_size == 16:
        # Present each legacy B16 group as a separate zero-padded B32 row.
        width = x.shape[-1]
        rows = F.pad(x, (0, -width % 16)) if width % 16 else x
        q = quantize_mxfp4(rows.unflatten(-1, (rows.shape[-1] // 16, 16)), scale_rule=scale_rule)
        q = q.flatten(-2)[..., :width]
    else:
        q = quantize_mxfp4(x, block_size, scale_rule)
    # Keep the original STE arithmetic, including BF16 rounding.
    return x + (q - x.detach())


class _MXFP4Activation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, block_size, scale_rule):
        ctx.block_size = block_size
        ctx.scale_rule = scale_rule
        return _activation_qdq(x, block_size, scale_rule)

    @staticmethod
    def backward(ctx, grad):
        return _activation_qdq(grad, ctx.block_size, ctx.scale_rule), None, None


def quantize_mxfp4_activation(x, *, block_size=32, scale_rule="floor", backward_quantize=True):
    """Quantize the last axis of X and optionally dX, leaving the Linear weights intact."""
    if backward_quantize:
        return _MXFP4Activation.apply(x, block_size, scale_rule)
    return _activation_qdq(x, block_size, scale_rule)


def hadamard(size, device="cpu"):
    if size not in (32, 128):
        raise ValueError("RHT supports 32 or 128")
    h = torch.ones(1, 1, device=device)
    while len(h) < size:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / math.sqrt(size)


def paired_gemm(a, b, config, role, *, step=0, layer_id="", signs=None, transform_dtype=None, compute_dtype=None, return_operands=False, bias=None):
    """Compute A B^T, pairing transforms on the last (contracted) axis.

    transform_dtype is a probe-only boundary for replaying historical BF16
    RHT measurements from FP32 operands. Production uses each input dtype.
    """
    spec = config[role]
    if a.shape[-1] != b.shape[-1]:
        raise ValueError("GEMM contraction dimensions differ")
    adtype, bdtype = a.dtype, b.dtype
    dtype = compute_dtype or adtype
    if config.get("backend") == "real":
        if return_operands:
            raise ValueError("Packed MXFP4 does not return dequantized operands")
        if dtype != torch.bfloat16:
            raise TypeError("Real MXFP4 requires BF16 compute or BF16 autocast")
        if not spec["enabled"]:
            return F.linear(a.to(dtype), b.to(dtype), bias.to(dtype) if bias is not None else None)
        from .ops.halfs.mxfp4_real import mxfp4_linear

        return mxfp4_linear(a, b, spec["scale_rule"], bias)
    k = a.shape[-1]
    # The custom backward handles gradients itself. Ordinary autograd still needs STE.
    native_qdq = (
        a.is_cuda and b.is_cuda and not torch.is_grad_enabled()
        and config["format"] == "mxfp4" and config["block_size"] == 32
        and spec["enabled"] and spec["rounding"] == "nearest"
        and spec["scale_rule"] in _B32_RULES
        and spec["transform"] == "none" and not spec.get("center")
        and adtype in (torch.bfloat16, torch.float32) and bdtype in (torch.bfloat16, torch.float32)
    )
    if not native_qdq:
        a, b = a.float(), b.float()
    correction = None
    # Center before padding; otherwise short last blocks change the mean.
    if spec.get("center", False):
        ma, mb = a.mean(-1, keepdim=True), b.mean(-1, keepdim=True)
        a, b = a - ma, b - mb
        correction = k * (ma @ mb.T)
    size = int(spec["transform"][3:]) if spec["transform"] != "none" else 1
    multiple = math.lcm(config["block_size"], size)
    pad = -k % multiple
    if pad:
        a, b = F.pad(a, (0, pad)), F.pad(b, (0, pad))
    if size > 1:
        if signs is None:
            # Preserve the pre-call-index RHT schedule. Only SR gains the
            # call/rank namespaces; no-grad rollouts retain their old signs.
            rotation_step = step if type(step) is int else step[0]
            rotation_key = repr((config["seed"], rotation_step, layer_id, role, "rht")).encode()
            rotation_seed = int.from_bytes(hashlib.sha256(rotation_key).digest()[:8], "little") % (2**63 - 1)
            gen = _generator(a.device, rotation_seed)
            signs = torch.randint(2, (k + pad,), device=a.device, generator=gen).float() * 2 - 1
        if signs.shape != (k + pad,):
            raise ValueError("RHT signs must cover the padded contraction axis")
        h = hadamard(size, a.device)
        a = ((a * signs).reshape(-1, size) @ h).reshape_as(a)
        b = ((b * signs).reshape(-1, size) @ h).reshape_as(b)
        # Disable this cast for the no-quant mathematical equivalence check.
        if spec["enabled"]:
            a = a.to(transform_dtype or adtype).float()
            b = b.to(transform_dtype or bdtype).float()
    def quant(z, operand):
        if not spec["enabled"]:
            return z
        if config["format"].startswith("mxfp4"):
            generator = None
            if spec["rounding"] == "stochastic":
                generator = _generator(z.device, deterministic_seed(config["seed"], step, layer_id, role, operand))
            q = quantize_mxfp4(z, config["block_size"], spec["scale_rule"], spec["rounding"], generator=generator)
        else:
            qspec = dict(bit=config["format"], granularity="per_group", group_size=config["block_size"])
            q = QUANTIZER_REGISTER[config["format"]](qspec).quantize(z.detach())
        return q if native_qdq else q + (z - z.detach())
    if spec["enabled"] and spec["rounding"] in {"ef", "ef_uos", "uos_rne"}:
        from .ops.ef_uos import quantize_wgrad

        qa, qb = quantize_wgrad(
            a,
            b,
            valid_k=k,
            scale_rule=spec["scale_rule"],
            rounding=spec["rounding"],
        )
    else:
        qa, qb = quant(a, "a"), quant(b, "b")
    # Preserve Linear's fused bias epilogue, particularly under BF16 autocast.
    qa, qb = qa.to(dtype), qb.to(dtype)
    output = F.linear(qa, qb, bias.to(dtype) if bias is not None else None)
    if correction is not None:
        output = (output.float() + correction).to(dtype)
    return (output, qa, qb) if return_operands else output


def _quantize_k(x, quantizer):
    pad = -x.shape[-1] % quantizer.group_size
    return quantizer(F.pad(x, (0, pad)) if pad else x)


class _BackwardQuantizedLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, weight, bias, owner, step):
        ctx.input_dtype, ctx.weight_dtype = input.dtype, weight.dtype
        ctx.bias_dtype = bias.dtype if bias is not None else None
        ctx.owner, ctx.step = owner, step
        # Match autocast's actual compute operands, preserving original dtypes
        # in ctx so FP32 master-parameter gradients are returned in FP32.
        dtype = torch.get_autocast_dtype(input.device.type) if torch.is_autocast_enabled(input.device.type) else input.dtype
        x, w = input.to(dtype), weight.to(dtype)
        with torch.autocast(input.device.type, enabled=False):
            if owner.legacy:
                # Preserve the old forward boundary: quantize original values
                # in FP32, then cast operands for the autocast GEMM.
                qx, qw = owner.act_quantizer(input).to(dtype), owner.weight_quantizer(weight).to(dtype)
                y = F.linear(qx, qw, bias.to(dtype) if bias is not None else None)
            elif owner.quant_config.get("backend") == "real":
                y = paired_gemm(input, weight, owner.quant_config, "fwd", compute_dtype=dtype, bias=bias)
            else:
                y, qx, qw = paired_gemm(input, weight, owner.quant_config, "fwd", step=step, layer_id=owner.layer_id, compute_dtype=dtype, return_operands=True, bias=bias)
            if owner.quant_config["backward_requant_from"] == "quantized":
                if not owner.legacy and owner.quant_config["fwd"]["transform"] != "none":
                    raise ValueError("quantized backward replay requires fwd.transform=none")
                x, w = qx[..., :input.shape[-1]], qw[..., :weight.shape[-1]]
            ctx.save_for_backward(x, w)
            return y

    @staticmethod
    def backward(ctx, grad_output):
        x, w = ctx.saved_tensors
        owner = ctx.owner
        g = grad_output.reshape(-1, w.shape[0])
        def product(a, b, role):
            with torch.autocast(g.device.type, enabled=False):
                if owner.legacy:
                    other = owner.weight_quantizer if role == "dgrad" else owner.act_quantizer
                    return _quantize_k(a.to(g.dtype), owner.grad_output_quantizer) @ _quantize_k(b.to(g.dtype), other).T
                return paired_gemm(a.to(g.dtype), b.to(g.dtype), owner.quant_config, role, step=ctx.step, layer_id=owner.layer_id)
        dx = product(g, w.T, "dgrad").reshape_as(x).to(ctx.input_dtype) if ctx.needs_input_grad[0] else None
        dw = product(g.T, x.reshape(-1, x.shape[-1]).T, "wgrad").to(ctx.weight_dtype) if ctx.needs_input_grad[1] else None
        db = g.sum(0).to(ctx.bias_dtype) if ctx.needs_input_grad[2] else None
        return dx, dw, db, None, None


class QATLinear(nn.Linear):
    def __init__(self, linear, quant_config, layer_id=""):
        super().__init__(linear.in_features, linear.out_features, bias=linear.bias is not None, device="meta", dtype=linear.weight.dtype)
        self.weight, self.bias = linear.weight, linear.bias
        self.quant_config = layer_config(quant_config, layer_id)
        self.layer_id, self.quantization_step = layer_id, 0
        self.quantization_call_index, self.quantization_rank = 0, None
        self.quantization_enabled = True
        self.legacy = "operand_specs" in self.quant_config
        if self.legacy:
            def make(role):
                spec = self.quant_config["operand_specs"].get(role)
                return QUANTIZER_REGISTER[spec["bit"]](spec) if spec else None
            self.weight_quantizer, self.act_quantizer, self.grad_output_quantizer = map(make, ("weight", "act", "grad_output"))
        self.train(linear.training)

    def forward(self, input):
        if not self.quantization_enabled:
            return F.linear(input, self.weight, self.bias)
        if self.quant_config.get("backend") == "real":
            # Deterministic rounding needs no replay identity. DMD rollout
            # forwards can also skip autograd setup and operand retention.
            if torch.is_grad_enabled():
                return _BackwardQuantizedLinear.apply(input, self.weight, self.bias, self, None)
            dtype = torch.get_autocast_dtype(input.device.type) if torch.is_autocast_enabled(input.device.type) else input.dtype
            return paired_gemm(input, self.weight, self.quant_config, "fwd", compute_dtype=dtype, bias=self.bias)
        identity = _QUANTIZATION_CALL.get()
        replay = _QUANTIZATION_REPLAY.get()
        graph_task = torch._C._current_graph_task_id()
        if graph_task >= 0 and replay is not None and replay[0] == graph_task:
            identity = replay[1]
        if identity is None:
            identity = _call_identity(self.quantization_step, self.quantization_call_index, self.quantization_rank)
        backward = self.grad_output_quantizer is not None if self.legacy else self.quant_config["quantize_backward"]
        if backward:
            return _BackwardQuantizedLinear.apply(input, self.weight, self.bias, self, identity)
        if self.legacy:
            x = self.act_quantizer(input) if self.act_quantizer else input
            return F.linear(x, self.weight_quantizer(self.weight), self.bias)
        dtype = torch.get_autocast_dtype(input.device.type) if torch.is_autocast_enabled(input.device.type) else input.dtype
        with torch.autocast(input.device.type, enabled=False):
            return paired_gemm(input, self.weight, self.quant_config, "fwd", step=identity, layer_id=self.layer_id, compute_dtype=dtype, bias=self.bias)

    def extra_repr(self):
        return f"{super().extra_repr()}, quant={self.quant_config}"


def set_quantization_step(model, step, call_index=0, rank=None):
    """Explicit caller API; step is the resumed global iteration.

    Multiple forwards per iteration need distinct call_index values. DMD
    uses quantization_call scopes, which also protect delayed checkpoint
    replay. This setter remains available to simple standalone callers.
    """
    identity = _call_identity(step, call_index, rank)
    for module in model.modules():
        if isinstance(module, QATLinear):
            module.quantization_step, module.quantization_call_index, module.quantization_rank = identity


def replace_blocks_linear(model, quant_config, block_paths=None):
    """Shared replacement for Wan, image transformers and OLMo blocks."""
    config = normalize_quant_config(quant_config)
    if config is None:
        return 0
    if block_paths is None:
        block_paths = ("blocks",) if hasattr(model, "blocks") else ("transformer_blocks", "token_refiner.refiner_blocks", "transformer.blocks")
    replacements = []
    for name, module in model.named_modules():
        if not any(name.startswith(path + ".") for path in block_paths):
            continue
        if isinstance(module, QATLinear):
            if module.quant_config != layer_config(config, name):
                raise ValueError(f"{name} already has a different QAT configuration")
        elif isinstance(module, nn.Linear):
            parent_name, _, child_name = name.rpartition(".")
            replacements.append((model.get_submodule(parent_name), child_name, QATLinear(module, config, name)))
    for parent, child, linear in replacements:
        setattr(parent, child, linear)
    return len(replacements)


