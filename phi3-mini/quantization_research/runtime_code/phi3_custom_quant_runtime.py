import gc
import json
import math
import re
from pathlib import Path

import numpy as np
import torch


NF4_CODEBOOK = torch.tensor([
    -1.0000000, -0.6961928, -0.5250731, -0.3949175,
    -0.2844414, -0.1847734, -0.0910500,  0.0000000,
     0.0795803,  0.1609302,  0.2461123,  0.3379152,
     0.4407098,  0.5626170,  0.7229568,  1.0000000,
], dtype=torch.float32)

INT4_CODEBOOK = torch.linspace(-1.0, 1.0, 16, dtype=torch.float32)

FP4_E2M1_CODEBOOK = torch.tensor([
    -6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, -0.0,
     0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
], dtype=torch.float32)

DEFAULT_CANDIDATES = [
    {"name": "cf10_e5m4", "kind": "custom_float", "payload_bits": 10, "n_exp": 5, "n_man": 4},
    {"name": "cf8_e5m2", "kind": "custom_float", "payload_bits": 8, "n_exp": 5, "n_man": 2},
    {"name": "fp8_e4m3", "kind": "custom_float", "payload_bits": 8, "n_exp": 4, "n_man": 3},
    {"name": "cf6_e4m1", "kind": "custom_float", "payload_bits": 6, "n_exp": 4, "n_man": 1},
    {"name": "block_fp6_e3m2_g64", "kind": "block_custom_float", "payload_bits": 6, "group_size": 64, "n_exp": 3, "n_man": 2, "scale_bits": 16, "scale_mode": "absmax"},
    {"name": "mxfp4_proxy_e2m1_g32", "kind": "block_codebook", "payload_bits": 4, "group_size": 32, "codebook": "fp4_e2m1", "scale_bits": 8, "scale_mode": "power2"},
    {"name": "nvfp4_proxy_e2m1_g16", "kind": "block_codebook", "payload_bits": 4, "group_size": 16, "codebook": "fp4_e2m1", "scale_bits": 16, "scale_mode": "absmax"},
    {"name": "nf4_absmax_g128", "kind": "codebook_absmax", "payload_bits": 4, "group_size": 128, "codebook": "nf4", "scale_bits": 16},
    {"name": "nf4_absmax_g64", "kind": "codebook_absmax", "payload_bits": 4, "group_size": 64, "codebook": "nf4", "scale_bits": 16},
    {"name": "int4_absmax_g128", "kind": "codebook_absmax", "payload_bits": 4, "group_size": 128, "codebook": "int4", "scale_bits": 16},
]

def clear_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def safe_layer_filename(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name) + ".pt"


def get_codebook(name: str) -> torch.Tensor:
    if name == "nf4":
        return NF4_CODEBOOK
    if name == "int4":
        return INT4_CODEBOOK
    if name == "fp4_e2m1":
        return FP4_E2M1_CODEBOOK
    raise ValueError(f"Unknown codebook: {name}")


def candidate_effective_bits(candidate: dict) -> float:
    payload = float(candidate["payload_bits"])
    overhead = float(candidate.get("scale_bits", 0)) / float(candidate.get("group_size", 1))
    return payload + overhead


for _candidate in DEFAULT_CANDIDATES:
    _candidate["bits"] = _candidate["payload_bits"]
    _candidate["estimated_bits_per_weight"] = candidate_effective_bits(_candidate)

CANDIDATE_BY_NAME = {candidate["name"]: candidate for candidate in DEFAULT_CANDIDATES}


def get_candidate(name: str) -> dict:
    if name not in CANDIDATE_BY_NAME:
        raise KeyError(f"Candidate {name!r} is not in the runtime registry.")
    return dict(CANDIDATE_BY_NAME[name])


def quantize_custom_float_codes(w: torch.Tensor, n_exp: int, n_man: int) -> torch.Tensor:
    x = w.detach().float()
    sign_bit = (x < 0).to(torch.int32)
    ax = torch.abs(x)
    zero_mask = ax == 0

    bias = (2 ** (n_exp - 1)) - 1
    min_exp = -bias
    max_exp = bias

    safe_ax = torch.where(zero_mask, torch.ones_like(ax), ax)
    exp = torch.floor(torch.log2(safe_ax))
    significand = safe_ax / torch.pow(torch.tensor(2.0, device=x.device), exp)

    levels = 2 ** n_man
    mant = torch.round((significand - 1.0) * levels).to(torch.int32)

    carry = mant >= levels
    mant = torch.where(carry, torch.zeros_like(mant), mant)
    exp = torch.where(carry, exp + 1.0, exp)

    underflow = exp < min_exp
    overflow = exp > max_exp
    exp = torch.clamp(exp, min_exp, max_exp).to(torch.int32)
    exp_code = (exp + bias).to(torch.int32)

    max_mant = levels - 1
    mant = torch.where(overflow, torch.full_like(mant, max_mant), mant)
    exp_code = torch.where(overflow, torch.full_like(exp_code, 2 ** n_exp - 1), exp_code)

    code = (sign_bit << (n_exp + n_man)) | (exp_code << n_man) | mant
    code = torch.where(underflow | zero_mask, torch.zeros_like(code), code)
    return code.to(torch.int32)


def dequantize_custom_float_codes(codes: torch.Tensor, n_exp: int, n_man: int, dtype=torch.bfloat16, device=None) -> torch.Tensor:
    if device is None:
        device = codes.device
    codes = codes.to(device=device, dtype=torch.int32)
    sign = torch.where(((codes >> (n_exp + n_man)) & 1) == 1, -1.0, 1.0)
    exp_code = (codes >> n_man) & ((1 << n_exp) - 1)
    mant_code = codes & ((1 << n_man) - 1)
    zero = codes == 0

    bias = (2 ** (n_exp - 1)) - 1
    exp = exp_code.float() - float(bias)
    sig = 1.0 + mant_code.float() / float(2 ** n_man)
    values = sign * sig * torch.pow(torch.tensor(2.0, device=device), exp)
    values = torch.where(zero, torch.zeros_like(values), values)
    return values.to(dtype=dtype)


def pack_lowbit_codes_np(codes: np.ndarray, bit_width: int, chunk_codes: int = 4_194_304) -> np.ndarray:
    flat = np.asarray(codes).reshape(-1).astype(np.uint16, copy=False)
    if bit_width == 4:
        pad = (-flat.size) % 2
        if pad:
            flat = np.pad(flat, (0, pad), constant_values=0)
        out = np.empty(flat.size // 2, dtype=np.uint8)
        chunk = max(2, (chunk_codes // 2) * 2)
        for start in range(0, flat.size, chunk):
            end = min(start + chunk, flat.size)
            g = flat[start:end].reshape(-1, 2)
            out[start // 2:end // 2] = ((g[:, 0] & 0xF) | ((g[:, 1] & 0xF) << 4)).astype(np.uint8)
        return out
    if bit_width == 6:
        pad = (-flat.size) % 4
        if pad:
            flat = np.pad(flat, (0, pad), constant_values=0)
        out = np.empty(flat.size * 3 // 4, dtype=np.uint8)
        chunk = max(4, (chunk_codes // 4) * 4)
        for start in range(0, flat.size, chunk):
            end = min(start + chunk, flat.size)
            g = flat[start:end].reshape(-1, 4).astype(np.uint32)
            v = (g[:, 0] & 0x3F) | ((g[:, 1] & 0x3F) << 6) | ((g[:, 2] & 0x3F) << 12) | ((g[:, 3] & 0x3F) << 18)
            out_start = start * 3 // 4
            out_end = end * 3 // 4
            view = out[out_start:out_end].reshape(-1, 3)
            view[:, 0] = (v & 0xFF).astype(np.uint8)
            view[:, 1] = ((v >> 8) & 0xFF).astype(np.uint8)
            view[:, 2] = ((v >> 16) & 0xFF).astype(np.uint8)
        return out
    if bit_width == 8:
        return flat.astype(np.uint8, copy=False)
    if bit_width == 10:
        pad = (-flat.size) % 4
        if pad:
            flat = np.pad(flat, (0, pad), constant_values=0)
        out = np.empty(flat.size * 5 // 4, dtype=np.uint8)
        chunk = max(4, (chunk_codes // 4) * 4)
        for start in range(0, flat.size, chunk):
            end = min(start + chunk, flat.size)
            g = flat[start:end].reshape(-1, 4).astype(np.uint64)
            v = g[:, 0] | (g[:, 1] << 10) | (g[:, 2] << 20) | (g[:, 3] << 30)
            out_start = start * 5 // 4
            out_end = end * 5 // 4
            view = out[out_start:out_end].reshape(-1, 5)
            for i in range(5):
                view[:, i] = ((v >> (8 * i)) & 0xFF).astype(np.uint8)
        return out
    raise ValueError(f"Unsupported bit width: {bit_width}")


def unpack_lowbit_codes_np(packed: np.ndarray, bit_width: int, numel: int) -> np.ndarray:
    data = np.asarray(packed, dtype=np.uint8).reshape(-1)
    if bit_width == 4:
        out = np.empty(data.size * 2, dtype=np.uint16)
        out[0::2] = data & 0xF
        out[1::2] = (data >> 4) & 0xF
        return out[:numel]
    if bit_width == 6:
        b = data.reshape(-1, 3).astype(np.uint32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        out = np.empty(v.size * 4, dtype=np.uint16)
        out[0::4] = v & 0x3F
        out[1::4] = (v >> 6) & 0x3F
        out[2::4] = (v >> 12) & 0x3F
        out[3::4] = (v >> 18) & 0x3F
        return out[:numel]
    if bit_width == 8:
        return data.astype(np.uint16)[:numel]
    if bit_width == 10:
        b = data.reshape(-1, 5).astype(np.uint64)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16) | (b[:, 3] << 24) | (b[:, 4] << 32)
        out = np.empty(v.size * 4, dtype=np.uint16)
        out[0::4] = v & 0x3FF
        out[1::4] = (v >> 10) & 0x3FF
        out[2::4] = (v >> 20) & 0x3FF
        out[3::4] = (v >> 30) & 0x3FF
        return out[:numel]
    raise ValueError(f"Unsupported bit width: {bit_width}")


def _scale_for_group(g: torch.Tensor, codebook: torch.Tensor, scale_mode: str):
    max_code = codebook.abs().max().clamp_min(1e-12)
    raw_scale = (g.abs().amax(dim=1, keepdim=True) / max_code).clamp_min(1e-12)
    if scale_mode == "power2":
        exp = torch.round(torch.log2(raw_scale)).clamp(-127, 127)
        return torch.pow(torch.tensor(2.0, device=g.device), exp), exp.to(torch.int8)
    return raw_scale, None


def _nearest_code_indices(g: torch.Tensor, codebook: torch.Tensor) -> torch.Tensor:
    dist = (g.unsqueeze(-1) - codebook.view(1, 1, -1)).abs()
    return dist.argmin(dim=-1).to(torch.uint8)


def quantize_group_codebook_to_numpy(w: torch.Tensor, codebook_name: str, group_size: int, scale_mode="absmax", chunk_groups=8192):
    x = w.detach().float().reshape(-1)
    pad = (-x.numel()) % group_size
    if pad:
        x = torch.cat([x, torch.zeros(pad, device=x.device, dtype=x.dtype)])
    groups = x.reshape(-1, group_size)
    n_groups = groups.shape[0]
    codebook = get_codebook(codebook_name).to(x.device, dtype=torch.float32)
    idx_out = np.empty(n_groups * group_size, dtype=np.uint8)
    if scale_mode == "power2":
        scale_out = np.empty(n_groups, dtype=np.int8)
        scale_storage = "int8_power2_exponent"
    else:
        scale_out = np.empty(n_groups, dtype=np.float16)
        scale_storage = "float16"

    for start in range(0, n_groups, chunk_groups):
        end = min(start + chunk_groups, n_groups)
        g = groups[start:end]
        scale, scale_exp = _scale_for_group(g, codebook, scale_mode)
        norm = g / scale
        idx = _nearest_code_indices(norm, codebook)
        idx_out[start * group_size:end * group_size] = idx.reshape(-1).detach().cpu().numpy()
        if scale_mode == "power2":
            scale_out[start:end] = scale_exp.reshape(-1).detach().cpu().numpy()
        else:
            scale_out[start:end] = scale.reshape(-1).detach().cpu().numpy().astype(np.float16)
    return idx_out, scale_out, int(x.numel()), scale_storage


def quantize_block_custom_float_to_numpy(w: torch.Tensor, n_exp: int, n_man: int, group_size: int, scale_mode="absmax", chunk_groups=8192):
    x = w.detach().float().reshape(-1)
    pad = (-x.numel()) % group_size
    if pad:
        x = torch.cat([x, torch.zeros(pad, device=x.device, dtype=x.dtype)])
    groups = x.reshape(-1, group_size)
    n_groups = groups.shape[0]
    code_out = np.empty(n_groups * group_size, dtype=np.uint16)
    if scale_mode == "power2":
        scale_out = np.empty(n_groups, dtype=np.int8)
        scale_storage = "int8_power2_exponent"
    else:
        scale_out = np.empty(n_groups, dtype=np.float16)
        scale_storage = "float16"

    for start in range(0, n_groups, chunk_groups):
        end = min(start + chunk_groups, n_groups)
        g = groups[start:end]
        raw_scale = g.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
        if scale_mode == "power2":
            scale_exp = torch.round(torch.log2(raw_scale)).clamp(-127, 127)
            scale = torch.pow(torch.tensor(2.0, device=g.device), scale_exp)
            scale_out[start:end] = scale_exp.reshape(-1).to(torch.int8).detach().cpu().numpy()
        else:
            scale = raw_scale
            scale_out[start:end] = scale.reshape(-1).detach().cpu().numpy().astype(np.float16)
        norm = (g / scale).clamp(-1.0, 1.0)
        codes = quantize_custom_float_codes(norm, n_exp, n_man).to(torch.uint16)
        code_out[start * group_size:end * group_size] = codes.reshape(-1).detach().cpu().numpy()
    return code_out, scale_out, int(x.numel()), scale_storage


def quantize_tensor_to_shard(weight: torch.Tensor, candidate: dict, compute_device=None) -> dict:
    if compute_device is None:
        compute_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    w = weight.detach().to(compute_device, dtype=torch.float32)
    kind = candidate["kind"]
    payload_bits = int(candidate["payload_bits"])

    shard = {
        "candidate": dict(candidate),
        "shape": tuple(weight.shape),
        "numel": int(weight.numel()),
        "dtype_after_dequant": str(weight.dtype),
        "payload_bits": payload_bits,
    }

    if kind == "custom_float":
        codes = quantize_custom_float_codes(w, int(candidate["n_exp"]), int(candidate["n_man"]))
        codes_np = codes.detach().cpu().numpy().astype(np.uint16, copy=False)
        packed_np = pack_lowbit_codes_np(codes_np, payload_bits)
        shard.update({
            "encoding": "custom_float",
            "n_exp": int(candidate["n_exp"]),
            "n_man": int(candidate["n_man"]),
            "packed": torch.from_numpy(packed_np.copy()),
            "padded_numel": int(weight.numel()),
            "scale_storage": None,
            "scale_count": 0,
        })
        return shard

    if kind == "codebook_absmax" or kind == "block_codebook":
        idx_np, scale_np, padded_numel, scale_storage = quantize_group_codebook_to_numpy(
            w,
            candidate["codebook"],
            int(candidate["group_size"]),
            candidate.get("scale_mode", "absmax"),
        )
        packed_np = pack_lowbit_codes_np(idx_np, payload_bits)
        shard.update({
            "encoding": "scaled_codebook",
            "codebook": candidate["codebook"],
            "group_size": int(candidate["group_size"]),
            "scale_mode": candidate.get("scale_mode", "absmax"),
            "scale_storage": scale_storage,
            "scales": torch.from_numpy(scale_np.copy()),
            "packed": torch.from_numpy(packed_np.copy()),
            "padded_numel": int(padded_numel),
            "scale_count": int(scale_np.size),
        })
        return shard

    if kind == "block_custom_float":
        codes_np, scale_np, padded_numel, scale_storage = quantize_block_custom_float_to_numpy(
            w,
            int(candidate["n_exp"]),
            int(candidate["n_man"]),
            int(candidate["group_size"]),
            candidate.get("scale_mode", "absmax"),
        )
        packed_np = pack_lowbit_codes_np(codes_np, payload_bits)
        shard.update({
            "encoding": "block_custom_float",
            "n_exp": int(candidate["n_exp"]),
            "n_man": int(candidate["n_man"]),
            "group_size": int(candidate["group_size"]),
            "scale_mode": candidate.get("scale_mode", "absmax"),
            "scale_storage": scale_storage,
            "scales": torch.from_numpy(scale_np.copy()),
            "packed": torch.from_numpy(packed_np.copy()),
            "padded_numel": int(padded_numel),
            "scale_count": int(scale_np.size),
        })
        return shard

    raise ValueError(f"Unsupported candidate kind: {kind}")


def dequantize_shard_to_tensor(shard: dict, device=None, dtype=torch.bfloat16) -> torch.Tensor:
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    payload_bits = int(shard["payload_bits"])
    shape = tuple(shard["shape"])
    numel = int(shard["numel"])
    encoding = shard["encoding"]

    if encoding == "custom_float":
        codes_np = unpack_lowbit_codes_np(shard["packed"].cpu().numpy(), payload_bits, numel)
        codes = torch.from_numpy(codes_np.astype(np.uint16, copy=False)).reshape(shape).to(device)
        return dequantize_custom_float_codes(codes, int(shard["n_exp"]), int(shard["n_man"]), dtype=dtype, device=device)

    padded_numel = int(shard.get("padded_numel", numel))
    group_size = int(shard["group_size"])
    n_groups = int(math.ceil(padded_numel / group_size))
    codes_np = unpack_lowbit_codes_np(shard["packed"].cpu().numpy(), payload_bits, padded_numel)
    codes = torch.from_numpy(codes_np.astype(np.int64, copy=False)).reshape(n_groups, group_size).to(device)

    scale_storage = shard.get("scale_storage", "float16")
    if scale_storage == "int8_power2_exponent":
        scale_exp = shard["scales"].to(device=device, dtype=torch.float32).view(-1, 1)
        scales = torch.pow(torch.tensor(2.0, device=device), scale_exp)
    else:
        scales = shard["scales"].to(device=device, dtype=torch.float32).view(-1, 1)

    if encoding == "scaled_codebook":
        codebook = get_codebook(shard["codebook"]).to(device=device, dtype=torch.float32)
        values = codebook[codes] * scales
        return values.reshape(-1)[:numel].reshape(shape).to(dtype=dtype)

    if encoding == "block_custom_float":
        values = dequantize_custom_float_codes(
            codes,
            int(shard["n_exp"]),
            int(shard["n_man"]),
            dtype=torch.float32,
            device=device,
        ) * scales
        return values.reshape(-1)[:numel].reshape(shape).to(dtype=dtype)

    raise ValueError(f"Unsupported encoding: {encoding}")


def dtype_from_string(dtype_text: str):
    if "bfloat16" in dtype_text:
        return torch.bfloat16
    if "float16" in dtype_text:
        return torch.float16
    if "float32" in dtype_text:
        return torch.float32
    return torch.bfloat16


def folder_size_bytes(path: Path) -> int:
    path = Path(path)
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def load_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))
