#include "models.h"

void llama_model_ergo::load_arch_hparams(llama_model_loader & ml) {
    hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;

    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,          hparams.n_swa);
    ml.get_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN,  hparams.is_swa_impl);
    ml.get_key(LLM_KV_ATTENTION_SCALE,                   hparams.f_attention_scale, false);

    ml.get_key(LLM_KV_LEADING_DENSE_BLOCK_COUNT,         hparams.n_layer_dense_lead, false);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all, false);
    ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,               hparams.n_expert_shared, false);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,               hparams.expert_weights_norm, false);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,              hparams.expert_weights_scale, false);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,                hparams.expert_gating_func, false);

    if (hparams.expert_gating_func == LLAMA_EXPERT_GATING_FUNC_TYPE_NONE) {
        hparams.expert_gating_func = LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID;
    }

    hparams.rope_freq_base_train_swa  = hparams.rope_freq_base_train;
    hparams.rope_freq_scale_train_swa = hparams.rope_freq_scale_train;
    ml.get_key(LLM_KV_ROPE_FREQ_BASE_SWA, hparams.rope_freq_base_train_swa, false);

    type = LLM_TYPE_UNKNOWN;
}

void llama_model_ergo::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    const int64_t head_dim   = hparams.n_embd_head_k();
    const int64_t n_ff_exp   = hparams.n_ff_exp();
    const int64_t n_ff_shexp = hparams.n_ff_shexp;

    tok_embd    = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,  "weight"), { n_embd, n_vocab }, 0);
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), { n_embd }, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);

    if (output == nullptr) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), { n_embd }, 0);

        create_tensor_qkv(layer, i, n_embd, n_head * head_dim, n_head_kv * head_dim, n_head_kv * head_dim, 0);
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), { n_head * head_dim, n_embd }, 0);

        layer.attn_q_norm    = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM,    "weight", i), { head_dim }, 0);
        layer.attn_k_norm    = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM,    "weight", i), { head_dim }, 0);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", i), { n_embd },   0);
        layer.attn_res_scale = create_tensor(tn(LLM_TENSOR_ATTN_RES_SCALE, "weight", i), { n_embd },   0);

        layer.ffn_norm       = create_tensor(tn(LLM_TENSOR_FFN_NORM,       "weight", i), { n_embd },   0);
        layer.ffn_post_norm  = create_tensor(tn(LLM_TENSOR_FFN_POST_NORM,  "weight", i), { n_embd },   0);
        layer.ffn_res_scale  = create_tensor(tn(LLM_TENSOR_FFN_RES_SCALE,  "weight", i), { n_embd },   0);

        const bool is_moe = n_expert > 0 && static_cast<uint32_t>(i) >= hparams.n_layer_dense_lead;
        if (!is_moe) {
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), { n_embd, n_ff }, 0);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), { n_ff, n_embd }, 0);
        } else {
            layer.ffn_gate_inp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,     "weight", i), { n_embd, n_expert }, 0);
            layer.ffn_exp_probs_b  = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B,  "bias",   i), { n_expert }, TENSOR_NOT_REQUIRED);
            layer.ffn_up_exps      = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,      "weight", i), { n_embd, n_ff_exp, n_expert }, 0);
            layer.ffn_down_exps    = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,    "weight", i), { n_ff_exp, n_embd, n_expert }, 0);
            layer.ffn_exp_out_norm = create_tensor(tn(LLM_TENSOR_FFN_EXP_OUT_NORM, "weight", i), { n_embd, n_expert }, 0);

            if (hparams.n_expert_shared > 0) {
                layer.ffn_up_shexp       = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,       "weight", i), { n_embd, n_ff_shexp }, 0);
                layer.ffn_down_shexp     = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,     "weight", i), { n_ff_shexp, n_embd }, 0);
                layer.ffn_shexp_out_norm = create_tensor(tn(LLM_TENSOR_FFN_SHEXP_OUT_NORM, "weight", i), { n_embd }, 0);
            }
        }
    }
}

std::unique_ptr<llm_graph_context> llama_model_ergo::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}

llama_model_ergo::graph::graph(const llama_model & model, const llm_graph_params & params) :
    llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_k();

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_v());
    GGML_ASSERT(n_embd_head == n_rot);

    const float kq_scale_local  = 1.0f / sqrtf(float(n_embd_head));
    const float kq_scale_global = hparams.f_attention_scale == 0.0f
        ? kq_scale_local
        : kq_scale_local * hparams.f_attention_scale;

    ggml_tensor * inpL        = build_inp_embd(model.tok_embd);
    ggml_tensor * inp_pos     = build_inp_pos();
    auto        * inp_attn    = build_attn_inp_kv_iswa();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    for (int il = 0; il < n_layer; ++il) {
        // Expose residual entering layer il (= output of layer il - 1) for DSpark draft extraction
        res->t_layer_inp[il] = inpL;

        const auto & layer  = model.layers[il];
        const bool   is_swa = hparams.is_swa(il);

        ggml_tensor * inpSA = inpL;

        // --- Attention sublayer ---
        ggml_tensor * cur = build_norm(inpL, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        {
            auto [Qcur, Kcur, Vcur] = build_qkv(layer, cur, n_embd_head, n_head, n_head_kv, il);

            Qcur = build_norm(Qcur, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il);
            Kcur = build_norm(Kcur, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);
            cb(Qcur, "Qcur_normed", il);
            cb(Kcur, "Kcur_normed", il);

            // Local (SWA) layers apply interleaved RoPE; global layers use NoPE
            if (is_swa) {
                const float   freq_base_l  = model.get_rope_freq_base(cparams, il);
                const float   freq_scale_l = model.get_rope_freq_scale(cparams, il);
                ggml_tensor * rope_factors = model.get_rope_factors(cparams, il);

                Qcur = ggml_rope_ext(
                        ctx0, Qcur, inp_pos, rope_factors,
                        n_rot, rope_type, n_ctx_orig, freq_base_l, freq_scale_l,
                        ext_factor, attn_factor, beta_fast, beta_slow);
                Kcur = ggml_rope_ext(
                        ctx0, Kcur, inp_pos, rope_factors,
                        n_rot, rope_type, n_ctx_orig, freq_base_l, freq_scale_l,
                        ext_factor, attn_factor, beta_fast, beta_slow);
            }
            cb(Qcur, "Qcur", il);
            cb(Kcur, "Kcur", il);
            cb(Vcur, "Vcur", il);

            cur = build_attn(inp_attn,
                    layer.wo, nullptr, layer.wo_s,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr,
                    is_swa ? kq_scale_local : kq_scale_global, il);
            cb(cur, "attn_out", il);
        }

        if (il == n_layer - 1 && inp_out_ids && !cparams.embeddings_layer_inp[n_layer]) {
            cur   = ggml_get_rows(ctx0, cur, inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }

        // Post-attention RMSNorm (branch_coeff pre-folded into attn_post_norm) + gated residual
        cur = build_norm(cur, layer.attn_post_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_post_norm", il);

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, ggml_mul(ctx0, inpSA, layer.attn_res_scale));
        cb(ffn_inp, "ffn_inp", il);

        // --- FFN sublayer ---
        cur = build_norm(ffn_inp, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        if (layer.ffn_gate_inp == nullptr) {
            // Leading dense block: non-gated ReLU^2 FFN
            cur = build_ffn(cur,
                    layer.ffn_up,   nullptr, layer.ffn_up_s,
                    nullptr,        nullptr, nullptr,
                    layer.ffn_down, nullptr, layer.ffn_down_s,
                    nullptr, LLM_FFN_RELU_SQR, LLM_FFN_SEQ, il);
            cb(cur, "ffn_out", il);
        } else {
            // MoE block: sigmoid top-k + router_bias + ReLU^2 + per-expert output RMSNorm + shared expert
            ggml_tensor * moe_out = build_moe_ffn(cur,
                    layer.ffn_gate_inp,
                    layer.ffn_up_exps,
                    nullptr,
                    layer.ffn_down_exps,
                    layer.ffn_exp_probs_b,
                    n_expert, n_expert_used,
                    LLM_FFN_RELU_SQR, hparams.expert_weights_norm,
                    hparams.expert_weights_scale,
                    (llama_expert_gating_func_type) hparams.expert_gating_func,
                    il,
                    nullptr, nullptr,
                    layer.ffn_up_exps_s,
                    nullptr,
                    layer.ffn_down_exps_s,
                    nullptr,
                    layer.ffn_exp_out_norm);
            cb(moe_out, "ffn_moe_out", il);

            if (layer.ffn_up_shexp) {
                ggml_tensor * shexp = build_ffn(cur,
                        layer.ffn_up_shexp,   nullptr, layer.ffn_up_shexp_s,
                        nullptr,              nullptr, nullptr,
                        layer.ffn_down_shexp, nullptr, layer.ffn_down_shexp_s,
                        nullptr, LLM_FFN_RELU_SQR, LLM_FFN_SEQ, il);
                cb(shexp, "ffn_shexp_raw", il);

                shexp = build_norm(shexp, layer.ffn_shexp_out_norm, nullptr, LLM_NORM_RMS, il);
                cb(shexp, "ffn_shexp", il);

                cur = ggml_add(ctx0, moe_out, shexp);
            } else {
                cur = moe_out;
            }
            cb(cur, "ffn_out", il);
        }

        // Post-FFN RMSNorm (branch_coeff pre-folded into ffn_post_norm) + gated residual
        cur = build_norm(cur, layer.ffn_post_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_post_norm", il);

        cur = ggml_add(ctx0, cur, ggml_mul(ctx0, ffn_inp, layer.ffn_res_scale));
        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        inpL = cur;
    }

    res->t_layer_inp[n_layer] = inpL;

    if (inp_out_ids && cparams.embeddings_layer_inp[n_layer]) {
        inpL = ggml_get_rows(ctx0, inpL, inp_out_ids);
    }

    ggml_tensor * cur = build_norm(inpL, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur, model.output_s);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}
