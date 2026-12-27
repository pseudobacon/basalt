#!/usr/bin/env python3
"""Build a native FITQ 2.0 Muse Glimmer 1.5 .basalt pack from fitq_manifest.json safetensors + NVFP4 DFlash-2 assistant."""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import tempfile
import time
import numpy as np
import torch
from safetensors import safe_open

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools/convert"))

import checkpoint as C  # noqa: E402
import checkpoint_museglimmer as cm  # noqa: E402
import checkpoint_museglimmer_drafter as D  # noqa: E402
import model_file as MF  # noqa: E402
import model_sections as S  # noqa: E402
import tokenizer  # noqa: E402

CODE_MAP = {
    "fq0p5":  (240, "FITQ2_0P5",    2,  4),
    "fq0p75": (241, "FITQ2_0P75",   3,  6),
    "fq1":    (242, "FITQ2_1",      4,  8),
    "fq1p25": (243, "FITQ2_1P25",   5, 10),
    "fq1p5":  (244, "FITQ2_1P5",    6, 12),
    "fq1p75": (245, "FITQ2_1P75",   7, 14),
    "fq2":    (246, "FITQ2_2",      8, 16),
    "fq2p5":  (247, "FITQ2_2P5",   10, 20),
    "fq3":    (248, "FITQ2_3",     12, 24),
    "fq3p5":  (249, "FITQ2_3P5",   14, 28),
    "fq4":    (250, "FITQ2_4",     16, 32),
    "fq4p5":  (251, "FITQ2_4P5",   18, 36),
    "fq5":    (252, "FITQ2_5",     20, 40),
    "fq5p5":  (253, "FITQ2_5P5",   22, 44),
    "fq6":    (254, "FITQ2_6",     24, 48),
    "plain8": (255, "FITQ2_PLAIN8",32, 64),
}

LAYER_PROJS = [
    ("attn_q",      "self_attn.q_proj"),
    ("attn_gate",   "self_attn.gate_proj"),
    ("attn_k",      "self_attn.k_proj"),
    ("attn_v",      "self_attn.v_proj"),
    ("attn_output", "self_attn.o_proj"),
    ("ffn_gate",    "mlp.gate_proj"),
    ("ffn_up",      "mlp.up_proj"),
    ("ffn_down",    "mlp.down_proj"),
]

# Exact E2M1 positive magnitudes [0..7] and midpoints for nearest-level quantization
_E2M1_VALS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
_E2M1_MIDS = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)


def unpack_signs_fp16(words_u32: np.ndarray, n: int) -> np.ndarray:
    w = np.ascontiguousarray(words_u32.view(np.uint32), dtype="<u4").reshape(-1)
    idx = np.arange(n, dtype=np.int64)
    bits = (w[idx >> 5] >> np.uint32(idx & 31)) & np.uint32(1)
    return np.where(bits != 0, -1.0, 1.0).astype("<f2")


def quantize_bf16_to_nvfp4_planes(w_bf16_t: torch.Tensor, pad_rows: int) -> tuple[bytes, float]:
    """Quantize BF16 [V, K] to NVFP4_PLANES [pad_rows, K] (E2M1 codes + tiled UE4M3 group-16 scales + fp32 tensor scale)."""
    V, K = w_bf16_t.shape
    assert pad_rows >= V and pad_rows % 128 == 0 and K % 64 == 0
    # Compute global scale across all rows in chunks to keep RAM modest
    amax = float(w_bf16_t.abs().max().float().item())
    gs = max(amax / (6.0 * 448.0), 1e-30)

    codes = np.zeros((pad_rows, K // 2), dtype=np.uint8)
    scales = np.zeros((pad_rows, K // 16), dtype=np.uint8)

    chunk = 8192
    # Use torch.float8_e4m3fn for exact UE4M3 (positive E4M3fn values 0..448)
    for r0 in range(0, V, chunk):
        r1 = min(V, r0 + chunk)
        wf = w_bf16_t[r0:r1].to(torch.float32)  # [nr, K]
        nr = r1 - r0
        g = wf.view(nr, K // 16, 16)
        gmax = g.abs().amax(dim=-1)  # [nr, K//16]
        s_raw = (gmax / (6.0 * gs)).clamp(min=0.0, max=448.0)
        s_fp8 = s_raw.to(torch.float8_e4m3fn)
        s_u8 = s_fp8.view(torch.uint8).numpy()
        # Ensure positive/non-NaN UE4M3
        s_u8 = np.where((s_u8 & 0x80) != 0, 0, s_u8)
        s_u8 = np.where(s_u8 == 0x7F, 0x7E, s_u8)
        scales[r0:r1] = s_u8
        s_dec = torch.from_numpy(s_u8).view(torch.float8_e4m3fn).to(torch.float32) * gs  # [nr, K//16]
        inv = torch.where(s_dec > 0.0, 1.0 / s_dec, torch.zeros_like(s_dec))
        q = g * inv.unsqueeze(-1)  # [nr, K//16, 16]
        sign = (q < 0).to(torch.uint8) << 3
        aq = q.abs()
        # Bucketize into E2M1 indices 0..7
        mids = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=torch.float32)
        mag = torch.bucketize(aq, mids).to(torch.uint8)
        nib = (sign | mag).view(nr, K // 2, 2)
        packed = (nib[:, :, 0] | (nib[:, :, 1] << 4)).numpy()
        codes[r0:r1] = packed

    tiled_sc = cm.scale_tiles(scales)
    # Sanity cosine check on first 256 rows
    e2m1_lut = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                         -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)
    c0 = codes[:256]
    lo = e2m1_lut[c0 & 0xF]
    hi = e2m1_lut[c0 >> 4]
    rec = np.empty((256, K), dtype=np.float32)
    rec[:, 0::2] = lo
    rec[:, 1::2] = hi
    s0 = torch.from_numpy(scales[:256]).view(torch.float8_e4m3fn).to(torch.float32).numpy() * gs
    rec *= np.repeat(s0, 16, axis=1)
    ref = w_bf16_t[:256].to(torch.float32).numpy()
    cos = float(np.sum(rec * ref) / (np.linalg.norm(rec) * np.linalg.norm(ref) + 1e-12))
    print(f"  NVFP4 quantized [{V}->{pad_rows}, {K}]: gs={gs:.6e}, sample cos={cos:.6f}", flush=True)
    return codes.tobytes() + tiled_sc.tobytes(), float(gs)


class FitqRepo:
    def __init__(self, d: pathlib.Path):
        self.dir = d
        self.manifest = json.loads((d / "fitq_manifest.json").read_text())
        self.wmap = json.loads((d / "model.safetensors.index.json").read_text())["weight_map"]
        self._np = {}
        self._pt = {}

    def get_np(self, key: str) -> np.ndarray:
        fn = self.wmap[key]
        h = self._np.get(fn)
        if h is None:
            h = safe_open(str(self.dir / fn), framework="numpy")
            self._np[fn] = h
        return h.get_tensor(key)

    def get_pt(self, key: str) -> torch.Tensor:
        fn = self.wmap[key]
        h = self._pt.get(fn)
        if h is None:
            h = safe_open(str(self.dir / fn), framework="pt")
            self._pt[fn] = h
        return h.get_tensor(key)

    def pack_fitq2_mat(self, full_name: str, expected_N: int, expected_K: int):
        rec = self.manifest["tensors"][full_name]
        assert rec["kind"] == "packed", f"{full_name}: kind={rec['kind']}"
        assert rec["tile_order"] == "input_major", f"{full_name}: tile_order={rec['tile_order']}"
        assert rec["shape"] == [expected_N, expected_K], f"{full_name}: shape={rec['shape']} != {[expected_N, expected_K]}"
        code = rec["code"]
        tid, tname, k_x4, words_u32 = CODE_MAP[code]
        streams = self.get_np(rec["parts"]["streams"])
        assert streams.shape == (expected_K // 16, expected_N // 16, words_u32), f"{full_name}: streams {streams.shape}"
        t_bytes = np.ascontiguousarray(streams.view(np.uint32), dtype="<u4").tobytes()
        expected_tb = (expected_N * expected_K * k_x4) // 32
        assert len(t_bytes) == expected_tb
        sign_in_rec = self.manifest["tensors"][rec["sign_in"]]
        suh = unpack_signs_fp16(self.get_np(sign_in_rec["parts"]["bits"]), expected_K)
        svh = unpack_signs_fp16(self.get_np(rec["parts"]["out_signs"]), expected_N)
        srow = np.ascontiguousarray(self.get_np(rec["parts"]["s_row"]).reshape(-1), dtype="<f4")
        assert suh.size == expected_K and svh.size == expected_N and srow.size == expected_N
        blob = t_bytes + suh.tobytes() + svh.tobytes() + srow.tobytes()
        return tid, tname, [expected_K, expected_N], blob


class _Fitq2DrafterGeometry:
    """DrafterGeometry's fields from a FITQ 2.0 drafter checkpoint's config.json (no Model Optimizer check)."""
    def __init__(self, c, g):
        if c.get("architectures") != ["DFlash2DraftModel"]:
            raise SystemExit(f"drafter config: not a DFlash2DraftModel")
        dc = c.get("dflash_config") or {}
        self.layers = int(c["num_hidden_layers"])
        self.h, self.ff, self.vocab = int(c["hidden_size"]), int(c["intermediate_size"]), int(c["vocab_size"])
        self.n_head, self.n_kv, self.hd = int(c["num_attention_heads"]), int(c["num_key_value_heads"]), int(c["head_dim"])
        self.eps = float(c["rms_norm_eps"])
        self.theta = float((c.get("rope_parameters") or {}).get("rope_theta", 10000.0))
        self.window = int(c["sliding_window"])
        self.block = int(dc["block_size"])
        self.mask = int(dc["mask_token_id"])
        self.targets = [int(t) for t in dc["target_layer_ids"]]
        self.conv_kernel, self.conv_group = int(dc["conv_kernel_size"]), int(dc["conv_group_size"])
        self.rank, self.top_k = int(dc["selector_rank"]), int(dc["selector_top_k"])
        if self.h != g.h or self.vocab != g.n_vocab:
            raise SystemExit("drafter width or vocabulary differs from the model's")


def _bf16_bytes(drepo, src):
    """An exact BF16 tensor of a FITQ 2.0 drafter checkpoint, as stored."""
    t = drepo.get_pt(src)
    if t.dtype != torch.bfloat16:
        raise SystemExit(f"{src}: expected BF16 exact tensor, got {t.dtype}")
    return t.detach().view(torch.uint16).numpy().tobytes()


def plan_fitq2_drafter(drepo, dg, add_item):
    """Plan dflash.* items from a FITQ 2.0 drafter checkpoint (fitq drafter output): projections as FITQ2 blobs,
    norms / conv bases / selector as BF16 exact tensors. fc must be pre-split into fc.{j}.weight [H][H] tensors."""
    H, FF = dg.h, dg.ff
    qd, kd = dg.n_head * dg.hd, dg.n_kv * dg.hd
    dyn = 2 * dg.conv_kernel * (H // dg.conv_group)

    def fitq_item(name, src, N, K):
        rec = drepo.manifest["tensors"][src]
        tid, tname, k_x4, _words = CODE_MAP[rec["code"]]
        nb = (N * K * k_x4) // 32 + 2 * (K + N) + 4 * N
        add_item(name, tname, tid, [K, N], nb, lambda s=src, n=N, k=K: drepo.pack_fitq2_mat(s, n, k)[3])

    def bf16_item(name, src, shape):
        add_item(name, "BF16", 30, list(reversed(shape)), int(np.prod(shape)) * 2, lambda s=src: _bf16_bytes(drepo, s))

    for j in range(len(dg.targets)):
        fitq_item(f"dflash.fc.{j}.weight", f"fc.{j}.weight", H, H)
    for name, src in D.GLOBAL_BF16.items():
        shape = {"dflash.selector.hidden.weight": [dg.rank, H], "dflash.selector.pred": [dg.vocab, dg.rank],
                 "dflash.selector.succ": [dg.vocab, dg.rank]}.get(name, [H])
        bf16_item(name, src, shape)
    for l in range(dg.layers):
        P, b = f"layers.{l}.", f"dflash.blk.{l}."
        for suf, src in D.LAYER_BF16.items():
            shape = {"attn_q_norm.weight": [dg.hd], "attn_k_norm.weight": [dg.hd],
                     "attn_conv.base": [dg.conv_kernel, 2, H], "ffn_conv.base": [dg.conv_kernel, 2, H],
                     "attn_conv.weight": [dyn, H], "ffn_conv.weight": [dyn, H]}.get(suf, [H])
            bf16_item(b + suf, P + src, shape)
        for suf, src in D.FP4.items():
            N, K = {"attn_q": (qd, H), "attn_k": (kd, H), "attn_v": (kd, H), "attn_output": (H, qd),
                    "ffn_gate": (FF, H), "ffn_up": (FF, H), "ffn_down": (H, FF)}[suf]
            fitq_item(b + suf + ".weight", P + src + ".weight", N, K)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fitq2-dir", required=True)
    ap.add_argument("--drafter", default=None)
    ap.add_argument("--drafter-fitq2-dir", default=None, help="FITQ 2.0 drafter checkpoint (fitq drafter output) instead of the NVFP4 assistant")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="Muse Glimmer 1.5 30B FITQ2 K6")
    args = ap.parse_args()

    t0 = time.perf_counter()
    src = pathlib.Path(args.fitq2_dir)
    out = pathlib.Path(args.out)

    ck = cm.Checkpoint(src)
    class _FitqGeo:
        def __init__(self, ck_):
            tc = ck_.text
            self.n_layers = int(tc["num_hidden_layers"])
            self.h = int(tc["hidden_size"])
            self.ff = int(tc["intermediate_size"])
            self.n_vocab = int(tc["vocab_size"])
            self.vocab_rows = cm.pad128(self.n_vocab)
            self.n_head = int(tc["num_attention_heads"])
            self.n_kv = int(tc["num_key_value_heads"])
            self.hd = int(tc["head_dim"])
            self.window = int(tc["sliding_window"])
            self.kinds = list(tc["layer_types"])
            self.thetas = [float(t) for t in tc["layer_rope_theta"]]
            self.theta = float(tc.get("rope_parameters", {}).get("rope_theta", 10000.0))
            self.eps = float(tc["rms_norm_eps"])
            self.post_eps = float(tc["post_norm_eps"])
            self.q_scale = float(tc["qk_scale_factor"])
            self.out_mult = float(tc["output_multiplier"])
            self.softcap = float(tc["final_logit_softcapping"])
            self.context = int(tc["max_position_embeddings"])
    g = _FitqGeo(ck)
    if args.drafter_fitq2_dir and args.drafter:
        raise SystemExit("--drafter and --drafter-fitq2-dir are exclusive")
    if not args.drafter and not args.drafter_fitq2_dir:
        raise SystemExit("one of --drafter or --drafter-fitq2-dir is required")
    dck = cm.Checkpoint(args.drafter, single=True) if args.drafter else None
    drepo = FitqRepo(pathlib.Path(args.drafter_fitq2_dir)) if args.drafter_fitq2_dir else None
    repo = FitqRepo(src)

    # 4. Plan NVFP4 DFlash-2 drafter tensors first via D.add(shim, dck) so we get dg for model_kv
    class _ShimPlan:
        def __init__(self, ck_):
            self.ck = ck_
            self.items = []
            self.dg = None
        def add(self, name, type_name, ne, prod, how, sources):
            self.items.append((name, type_name, ne, prod, how, sources))
        def fp4(self, name, bases, K, rows, ck=None):
            sck = ck or self.ck
            R = cm.pad128(sum(rows))
            def chunks(bases=bases, rows=rows, K=K, sck=sck, R=R):
                for b, r in zip(bases, rows):
                    yield sck.raw(b + ".weight")
                if R > sum(rows):
                    yield bytes((R - sum(rows)) * (K // 2))
                sc = np.zeros((R, K // 16), np.uint8)
                at = 0
                for b, r in zip(bases, rows):
                    u = sck.raw_rows(b + ".weight_scale", 0, r, K // 16)
                    sc[at:at + r] = u
                    at += r
                yield cm.scale_tiles(sc).tobytes()
            self.add(name + ".weight", "NVFP4_PLANES", [K, R], chunks, "nvfp4_as_stored",
                     [b + s for b in bases for s in (".weight", ".weight_scale")])
            self.add(name + ".scale", "F32", [1], lambda b=bases[0], sck=sck: sck.raw(b + ".weight_scale_2"),
                     "weight_scale_2", [b + ".weight_scale_2" for b in bases])

    if drepo is not None:
        dg = _Fitq2DrafterGeometry(json.loads((pathlib.Path(args.drafter_fitq2_dir) / "config.json").read_text()), g)
    else:
        shim = _ShimPlan(ck)
        D.add(shim, dck)
        dg = shim.dg
    print(f"Packing Muse-Glimmer FITQ2: L={g.n_layers} E={g.h} F={g.ff} V={g.n_vocab} (pad={g.vocab_rows}) drafter_L={dg.layers}", flush=True)
    cm.V.present = lambda _: False
    kv = cm.model_kv(ck, g, args.name, dg)

    items = []
    def add_item(name, tname, tid, shape, nbytes, producer):
        items.append((name, tname, tid, [int(x) for x in shape], int(nbytes), producer))

    def _deq_u8(q_t: torch.Tensor, scale_t: torch.Tensor) -> torch.Tensor:
        qf = q_t.to(torch.float32)
        if q_t.dtype == torch.uint8:
            qf = qf - 128.0
        sf = scale_t.to(torch.float32)
        while sf.ndim < qf.ndim:
            sf = sf.unsqueeze(-1)
        return qf * sf

    def _fwht128_inv(x: torch.Tensor) -> torch.Tensor:
        V, K = x.shape
        y = x.view(V, K // 128, 128).clone()
        h = 1
        while h < 128:
            y = y.view(V, K // 128, 128 // (2 * h), 2, h)
            a = y[..., 0, :]
            b = y[..., 1, :]
            y = torch.stack((a + b, a - b), dim=-2)
            h *= 2
        return (y.view(V, K) * (1.0 / (128.0 ** 0.5)))

    emb_key = cm.TEXT + "embed_tokens.weight"
    emb_rec = repo.manifest["tensors"].get(emb_key)
    if emb_key in repo.wmap:
        print("Quantizing embed_tokens.weight (BF16) -> NVFP4_PLANES...", flush=True)
        emb_bytes, emb_gs = quantize_bf16_to_nvfp4_planes(repo.get_pt(emb_key), g.vocab_rows)
    elif emb_rec and emb_rec.get("kind") == "int8row":
        print("Decoding + quantizing embed_tokens.weight (int8row) -> NVFP4_PLANES...", flush=True)
        emb_q = repo.get_pt(emb_rec["parts"]["u8"])
        emb_s = repo.get_pt(emb_rec["parts"]["scale"])
        emb_bf16 = torch.empty(emb_q.shape, dtype=torch.bfloat16)
        for r0 in range(0, emb_q.shape[0], 8192):
            r1 = min(emb_q.shape[0], r0 + 8192)
            emb_bf16[r0:r1] = _deq_u8(emb_q[r0:r1], emb_s[r0:r1]).to(torch.bfloat16)
        emb_bytes, emb_gs = quantize_bf16_to_nvfp4_planes(emb_bf16, g.vocab_rows)
        del emb_bf16, emb_q, emb_s
    else:
        raise KeyError(f"Unsupported embed_tokens format: {emb_rec}")
    add_item("token_embd.weight", "NVFP4_PLANES", 45, [g.h, g.vocab_rows], len(emb_bytes), lambda b=emb_bytes: b)
    add_item("token_embd.scale", "F32", 0, [1], 4, lambda s=emb_gs: np.array([s], dtype="<f4").tobytes())

    head_key = "lm_head.weight"
    head_rec = repo.manifest["tensors"].get(head_key)
    if head_key in repo.wmap:
        print("Quantizing lm_head.weight (BF16) -> NVFP4_PLANES...", flush=True)
        head_bytes, head_gs = quantize_bf16_to_nvfp4_planes(repo.get_pt(head_key), g.vocab_rows)
    elif head_rec and head_rec.get("kind") == "plain8":
        print("Decoding + quantizing lm_head.weight (plain8) -> NVFP4_PLANES...", flush=True)
        head_q = repo.get_pt(head_rec["parts"]["u8"])
        head_s = repo.get_pt(head_rec["parts"]["s_row"])
        sign_rec = repo.manifest["tensors"][head_rec["sign_in"]]
        head_signs = torch.from_numpy(unpack_signs_fp16(repo.get_np(sign_rec["parts"]["bits"]), g.h)).to(torch.float32)
        head_bf16 = torch.empty(head_q.shape, dtype=torch.bfloat16)
        for r0 in range(0, head_q.shape[0], 8192):
            r1 = min(head_q.shape[0], r0 + 8192)
            w = _deq_u8(head_q[r0:r1], head_s[r0:r1])
            w = _fwht128_inv(w) * head_signs.unsqueeze(0)
            head_bf16[r0:r1] = w.to(torch.bfloat16)
        head_bytes, head_gs = quantize_bf16_to_nvfp4_planes(head_bf16, g.vocab_rows)
        del head_bf16, head_q, head_s, head_signs
    else:
        raise KeyError(f"Unsupported lm_head format: {head_rec}")
    add_item("output.weight", "NVFP4_PLANES", 45, [g.h, g.vocab_rows], len(head_bytes), lambda b=head_bytes: b)
    add_item("output.scale", "F32", 0, [1], 4, lambda s=head_gs: np.array([s], dtype="<f4").tobytes())

    add_item("output_norm.weight", "BF16", 30, [g.h], g.h * 2, lambda: ck.raw(cm.TEXT + "norm.weight"))

    qd = g.n_head * g.hd
    kd = g.n_kv * g.hd
    proj_shapes = {
        "attn_q":      (qd, g.h),
        "attn_gate":   (qd, g.h),
        "attn_k":      (kd, g.h),
        "attn_v":      (kd, g.h),
        "attn_output": (g.h, qd),
        "ffn_gate":    (g.ff, g.h),
        "ffn_up":      (g.ff, g.h),
        "ffn_down":    (g.h, g.ff),
    }
    norm_map = [
        ("attn_norm",           "input_layernorm"),
        ("post_attention_norm", "post_attention_layernorm"),
        ("ffn_norm",            "pre_feedforward_layernorm"),
        ("post_ffw_norm",       "post_feedforward_layernorm"),
    ]
    for l in range(g.n_layers):
        lb = f"blk.{l}."
        hb = f"{cm.TEXT}layers.{l}."
        for bname, hname in LAYER_PROJS:
            N, K = proj_shapes[bname]
            full_h = f"{hb}{hname}.weight"
            rec = repo.manifest["tensors"][full_h]
            tid, tname, k_x4, words_u32 = CODE_MAP[rec["code"]]
            nb = (N * K * k_x4) // 32 + 2 * (K + N) + 4 * N
            add_item(
                f"{lb}{bname}.weight", tname, tid, [K, N], nb,
                lambda fh=full_h, n=N, k=K: repo.pack_fitq2_mat(fh, n, k)[3],
            )
        for bname, hname in norm_map:
            add_item(f"{lb}{bname}.weight", "BF16", 30, [g.h], g.h * 2, lambda k=f"{hb}{hname}.weight": ck.raw(k))

    if drepo is not None:
        plan_fitq2_drafter(drepo, dg, add_item)
    else:
        for name, tname, ne, prod, _how, _srcs in shim.items:
            tid = cm.TYPE_ID[tname]
            nb = cm.Plan.type_bytes(tname, ne)
            add_item(name, tname, tid, ne, nb, prod)

    print(f"Total tensors planned: {len(items)} (drafter={'FITQ2' if drepo is not None else len(shim.items)}). Writing {out}...", flush=True)
    partial, w = S.stage_pack(out)
    ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tokenizer.extract_metadata(kv, pathlib.Path(tmp))
            for p in sorted(q for q in (pathlib.Path(tmp) / "tokenizer").iterdir() if q.is_file()):
                w.add_file(f"tokenizer/{p.name}", p)

            def _stream_part(prod):
                v = prod()
                if isinstance(v, (bytes, bytearray, memoryview)):
                    yield v
                else:
                    for ch in v:
                        yield ch

            t_gg = time.perf_counter()
            offs = w.add_parts("gguf", [MF.Stream(it[4], _stream_part(it[5])) for it in items], MF.TENSOR_ALIGN)
            print(f"Wrote gguf section in {time.perf_counter() - t_gg:.1f}s", flush=True)

            tens = {}
            for (name, tname, tid, shape, nb, _), off in zip(items, offs):
                tens[name] = {"type": tname, "type_id": tid, "shape": shape, "bytes": nb, "offset": off}

            meta = {
                "format": "basalt",
                "version": 2,
                "name": args.name,
                "arch": cm.ARCH,
                "converter": {"tool": "tools/convert/pack_fitq2_museglimmer.py"},
                "gguf_kv": kv,
                "tensors": tens,
                "license": {"name": "Apache-2.0"},
                "checkpoint": {
                    "dir": src.name,
                    "config_sha256": hashlib.sha256((src / "config.json").read_bytes()).hexdigest(),
                    "drafter_dir": args.drafter_fitq2_dir or dck.dir.name,
                },
            }
            w.add_bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    finally:
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    S.publish_pack(partial, out, True)
    print(f"DONE: {out} ({out.stat().st_size / (1<<30):.2f} GiB) in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

