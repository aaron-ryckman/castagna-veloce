from __future__ import annotations

import re
from typing import Iterable, TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from torch import Tensor

from .base import LazyTorchTensor, ModelBase, TextModel, gguf, logger


def _ergo_gated_residual_coeffs(scale: Tensor) -> tuple[Tensor, Tensor]:
    """Compute (branch_coeff, residual_coeff) for ErgoResidual in float64 -> float32.

    Matches Ergo's `sigmoid(s) * branch + sqrt(1 - sigmoid(s)^2) * residual`,
    using the numerically stable tail form for `s >= 1.0`.
    """
    s64 = LazyTorchTensor.to_eager(scale).to(torch.float64)
    sig = torch.sigmoid(s64)
    res = torch.where(
        s64 < 1.0,
        torch.sqrt(1.0 - sig * sig),
        sig * torch.sqrt(2.0 * torch.exp(-s64) + torch.exp(-2.0 * s64)),
    )
    return sig.to(torch.float32), res.to(torch.float32)


@ModelBase.register("ErgoForCausalLM")
@ModelBase.example("Amazon-FMR/Ergo")
class ErgoModel(TextModel):
    model_arch = gguf.MODEL_ARCH.ERGO

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._ergo_mxfp4_generated = False
        self._ergo_res_folded = False
        quant_cfg = self.hparams.get("quantization_config") or {}
        if quant_cfg.get("quant_method") == "mxfp4":
            self._is_mxfp4 = True

    def dequant_model(self):
        if self._is_mxfp4:
            return
        return super().dequant_model()

    def set_vocab(self):
        # Amazon-FMR/Ergo uses a SentencePiece tokenizer (tokenizer.model) with CONTROL
        # pieces <ctrl0>, <ctrl1>, <ctrl2>, <ctrl3>, <ctrl4>, <ctrl100>.
        sp_path = self.dir_model / "tokenizer.model"
        if sp_path.is_file():
            self._set_vocab_sentencepiece()
            from sentencepiece import SentencePieceProcessor
            sp = SentencePieceProcessor()
            sp.LoadFromFile(str(sp_path))
            ctrl100_id = sp.PieceToId("<ctrl100>")
            if ctrl100_id >= 0 and sp.IdToPiece(ctrl100_id) == "<ctrl100>":
                self.gguf_writer.add_eot_token_id(ctrl100_id)
        else:
            self._set_vocab_gpt2()

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        hparams = self.hparams

        n_heads = hparams["num_attention_heads"]
        head_dim = hparams.get("head_dim", hparams["hidden_size"] // n_heads)
        global_every = hparams.get("global_attention_every_n_layers", 4)
        local_window = hparams.get("local_attention_window", 512)
        num_experts = hparams.get("num_experts", 0)
        num_dense_blocks = hparams.get("num_dense_blocks", 1 if num_experts > 0 else self.block_count)

        # Leading dense block uses first_dense_intermediate_size (32768 for Ergo 55B)
        first_dense_ff = hparams.get("first_dense_intermediate_size")
        if first_dense_ff is not None and first_dense_ff != hparams.get("intermediate_size"):
            self.gguf_writer.add_feed_forward_length(first_dense_ff)

        self.gguf_writer.add_vocab_size(hparams["vocab_size"])
        self.gguf_writer.add_rope_dimension_count(head_dim)

        # Local (SWA + RoPE) vs Global (full causal + NoPE): global every `global_every` layers (1-indexed)
        swa_pattern = [(i + 1) % global_every != 0 for i in range(self.block_count)]
        self.gguf_writer.add_sliding_window(local_window)
        self.gguf_writer.add_sliding_window_pattern(swa_pattern)

        global_attn_scale = hparams.get("global_attention_scale")
        if global_attn_scale is not None:
            self.gguf_writer.add_attention_scale(float(global_attn_scale))

        if num_experts > 0:
            self.gguf_writer.add_leading_dense_block_count(num_dense_blocks)
            self.gguf_writer.add_expert_feed_forward_length(hparams["moe_intermediate_size"])
            self.gguf_writer.add_expert_shared_count(1)
            self.gguf_writer.add_expert_shared_feed_forward_length(hparams["shared_intermediate_size"])
            self.gguf_writer.add_expert_weights_norm(True)
            self.gguf_writer.add_expert_weights_scale(float(hparams.get("moe_routed_scaling_factor", 1.0)))
            self.gguf_writer.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)

    def _write_mxfp4_expert_3d(self, bid: int, proj: str, tensor_key: gguf.MODEL_TENSOR) -> list[str]:
        weight_name = f"layers.{bid}.feed_forward.{proj}"
        scale_name = f"layers.{bid}.feed_forward.{proj}_scale"
        if weight_name not in self.model_tensors or scale_name not in self.model_tensors:
            raise KeyError(f"Missing MXFP4 routed expert tensors {weight_name} / {scale_name}")

        weight_lazy = self.model_tensors[weight_name]()
        scale_lazy = self.model_tensors[scale_name]()
        n_experts, out_dim, packed_cols = weight_lazy.shape
        cols = packed_cols * 2
        if cols % 32 != 0:
            raise ValueError(f"MXFP4 source row for {weight_name} has {cols} values, expected multiple of 32")
        n_blocks = cols // 32
        out_shape = (n_experts, out_dim, n_blocks * 17)

        def _repack(w_t: Tensor, s_t: Tensor) -> np.ndarray:
            w_e = LazyTorchTensor.to_eager(w_t)
            s_e = LazyTorchTensor.to_eager(s_t)
            out = np.empty(out_shape, dtype=np.uint8)
            for eid in range(n_experts):
                out[eid] = self.repack_mxfp4_blocks(w_e[eid], s_e[eid])
            return out

        lazy_data = gguf.LazyNumpyTensor(
            meta=gguf.LazyNumpyTensor.meta_with_dtype_and_shape(np.uint8, out_shape),
            args=(weight_lazy, scale_lazy),
            func=_repack,
        )

        new_name = self.format_tensor_name(tensor_key, bid)
        shape = gguf.quant_shape_from_byte_shape(out_shape, gguf.GGMLQuantizationType.MXFP4)
        logger.info(f"{new_name}: lazy-repack routed experts to MXFP4, shape = {{{', '.join(str(n) for n in reversed(shape))}}}")
        self.gguf_writer.add_tensor(new_name, lazy_data, raw_dtype=gguf.GGMLQuantizationType.MXFP4)

        return [weight_name, scale_name]

    def generate_extra_tensors(self) -> Iterable[tuple[str, Tensor]]:
        if not self._ergo_res_folded:
            self._ergo_res_folded = True
            consumed_res: list[str] = []
            for bid in range(self.block_count):
                for norm_suffix, scale_suffix, norm_key, res_key in (
                    ("post_attention_norm.weight", "post_attention_residual.scale", gguf.MODEL_TENSOR.ATTN_POST_NORM, gguf.MODEL_TENSOR.ATTN_RES_SCALE),
                    ("post_ffn_norm.weight", "post_ffn_residual.scale", gguf.MODEL_TENSOR.FFN_POST_NORM, gguf.MODEL_TENSOR.FFN_RES_SCALE),
                ):
                    n_name = f"layers.{bid}.{norm_suffix}"
                    s_name = f"layers.{bid}.{scale_suffix}"
                    if n_name not in self.model_tensors or s_name not in self.model_tensors:
                        raise KeyError(f"Missing Ergo post-norm/residual pair: {n_name}, {s_name}")

                    norm_w = LazyTorchTensor.to_eager(self.model_tensors[n_name]()).to(torch.float64)
                    branch_c, res_c = _ergo_gated_residual_coeffs(self.model_tensors[s_name]())
                    folded_norm = (norm_w * branch_c.to(torch.float64)).to(torch.float32).cpu().numpy()
                    res_np = res_c.cpu().numpy()

                    norm_gguf = self.format_tensor_name(norm_key, bid)
                    res_gguf = self.format_tensor_name(res_key, bid)
                    self.gguf_writer.add_tensor(norm_gguf, folded_norm)
                    self.gguf_writer.add_tensor(res_gguf, res_np)
                    consumed_res.extend((n_name, s_name))

            for name in consumed_res:
                del self.model_tensors[name]

        if self._is_mxfp4 and not self._ergo_mxfp4_generated:
            self._ergo_mxfp4_generated = True
            num_dense = self.hparams.get("num_dense_blocks", 1)
            consumed: list[str] = []
            for bid in range(num_dense, self.block_count):
                consumed.extend(self._write_mxfp4_expert_3d(bid, "up_proj", gguf.MODEL_TENSOR.FFN_UP_EXP))
                consumed.extend(self._write_mxfp4_expert_3d(bid, "down_proj", gguf.MODEL_TENSOR.FFN_DOWN_EXP))
            for name in consumed:
                del self.model_tensors[name]

        return ()

    _DIRECT_MAP: dict[str, tuple[gguf.MODEL_TENSOR, str]] = {
        "tok_embeddings.weight": (gguf.MODEL_TENSOR.TOKEN_EMBD, ".weight"),
        "norm.weight":           (gguf.MODEL_TENSOR.OUTPUT_NORM, ".weight"),
        "output.weight":         (gguf.MODEL_TENSOR.OUTPUT, ".weight"),
    }

    _LAYER_MAP: dict[str, tuple[gguf.MODEL_TENSOR, str]] = {
        "attention_norm.weight":                     (gguf.MODEL_TENSOR.ATTN_NORM, ".weight"),
        "attention.wo.weight":                       (gguf.MODEL_TENSOR.ATTN_OUT, ".weight"),
        "attention.q_norm.weight":                   (gguf.MODEL_TENSOR.ATTN_Q_NORM, ".weight"),
        "attention.k_norm.weight":                   (gguf.MODEL_TENSOR.ATTN_K_NORM, ".weight"),
        "ffn_norm.weight":                           (gguf.MODEL_TENSOR.FFN_NORM, ".weight"),
        "feed_forward.up.weight":                    (gguf.MODEL_TENSOR.FFN_UP, ".weight"),
        "feed_forward.down.weight":                  (gguf.MODEL_TENSOR.FFN_DOWN, ".weight"),
        "feed_forward.gate_kernel":                  (gguf.MODEL_TENSOR.FFN_GATE_INP, ".weight"),
        "feed_forward.router_bias":                  (gguf.MODEL_TENSOR.FFN_EXP_PROBS_B, ".bias"),
        "feed_forward.expert_output_norm.scale":     (gguf.MODEL_TENSOR.FFN_EXP_OUT_NORM, ".weight"),
        "feed_forward.shared_up_proj":               (gguf.MODEL_TENSOR.FFN_UP_SHEXP, ".weight"),
        "feed_forward.shared_down_proj":             (gguf.MODEL_TENSOR.FFN_DOWN_SHEXP, ".weight"),
        "feed_forward.shared_expert_output_norm.scale": (gguf.MODEL_TENSOR.FFN_SHEXP_OUT_NORM, ".weight"),
        "feed_forward.up_proj":                      (gguf.MODEL_TENSOR.FFN_UP_EXP, ".weight"),
        "feed_forward.down_proj":                    (gguf.MODEL_TENSOR.FFN_DOWN_EXP, ".weight"),
    }

    _LAYER_RE = re.compile(r"^layers\.(\d+)\.(.+)$")

    def map_tensor_name(self, name: str, try_suffixes: Iterable[str] = (".weight", ".bias")) -> str:
        if name in self._DIRECT_MAP:
            key, suf = self._DIRECT_MAP[name]
            return self.format_tensor_name(key, None, suf)

        m = self._LAYER_RE.match(name)
        if m:
            bid = int(m.group(1))
            rest = m.group(2)
            if rest in self._LAYER_MAP:
                key, suf = self._LAYER_MAP[rest]
                return self.format_tensor_name(key, bid, suf)

        # Already formatted by modify_tensors (e.g. split Q/K/V)
        if name.startswith("blk."):
            return name

        return super().map_tensor_name(name, try_suffixes)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        m = self._LAYER_RE.match(name)
        if m:
            bid = int(m.group(1))
            rest = m.group(2)

            if rest == "attention.wqkv.weight":
                n_heads = self.hparams["num_attention_heads"]
                n_kv_heads = self.hparams.get("num_key_value_heads", n_heads)
                head_dim = self.hparams.get("head_dim", self.hparams["hidden_size"] // n_heads)
                q_size = n_heads * head_dim
                kv_size = n_kv_heads * head_dim
                q, k, v = torch.split(data_torch, [q_size, kv_size, kv_size], dim=0)
                yield (self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_Q, bid), q.contiguous())
                yield (self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_K, bid), k.contiguous())
                yield (self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_V, bid), v.contiguous())
                return

            if rest == "feed_forward.gate_kernel":
                # Checkpoint stores [H, E]; ggml expects [E, H] (F32)
                yield (self.format_tensor_name(gguf.MODEL_TENSOR.FFN_GATE_INP, bid), data_torch.t().contiguous().to(torch.float32))
                return

            if rest == "feed_forward.shared_up_proj":
                # Checkpoint stores [H, shared_I]; ggml expects [shared_I, H]
                yield (self.format_tensor_name(gguf.MODEL_TENSOR.FFN_UP_SHEXP, bid), data_torch.t().contiguous())
                return

            if rest == "feed_forward.shared_down_proj":
                # Checkpoint stores [shared_I, H]; ggml expects [H, shared_I]
                yield (self.format_tensor_name(gguf.MODEL_TENSOR.FFN_DOWN_SHEXP, bid), data_torch.t().contiguous())
                return

            if rest == "feed_forward.expert_output_norm.scale":
                # Keep per-expert RMSNorm scales in F32
                yield (self.format_tensor_name(gguf.MODEL_TENSOR.FFN_EXP_OUT_NORM, bid), data_torch.to(torch.float32))
                return

            if rest in ("feed_forward.up_proj", "feed_forward.down_proj") and not self._is_mxfp4:
                # Non-quantized Ergo checkpoints store routed experts as [E, in, out]; ggml expects [E, out, in]
                key = gguf.MODEL_TENSOR.FFN_UP_EXP if rest.endswith("up_proj") else gguf.MODEL_TENSOR.FFN_DOWN_EXP
                yield (self.format_tensor_name(key, bid), data_torch.transpose(1, 2).contiguous())
                return

        yield (self.map_tensor_name(name), data_torch)

    def tensor_force_quant(self, name: str, new_name: str, bid: int | None, n_dims: int) -> gguf.GGMLQuantizationType | None:
        # Keep norm weights and router weights in F32 even when 2D (expert_output_norm is [E, H])
        if new_name.endswith(("ffn_exp_out_norm.weight", "ffn_gate_inp.weight")):
            return gguf.GGMLQuantizationType.F32
        return super().tensor_force_quant(name, new_name, bid, n_dims)
