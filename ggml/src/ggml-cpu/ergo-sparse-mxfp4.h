#pragma once

#include "ggml-cpu-impl.h"
#include "ggml.h"

#include <cstddef>

namespace ggml::cpu::repack {

// Column-major, single-neuron sparsity-skipping MXFP4 repack for MoE down_proj
// (e.g. Amazon Ergo ReLU^2 FFN where 65-85% of intermediate activations are exact 0.0f).
//
// Enabled when env var LLAMA_ERGO_SPARSE_DOWN=1 is set and tensor is a 3D MXFP4
// ffn_down_exps weight with ne[0] % 32 == 0 and ne[1] % 64 == 0.
// Byte footprint is identical to standard block_mxfp4 (0 bytes extra RAM).
bool mxfp4_col_sparse_should_use(const struct ggml_tensor * cur, int * out_r_tile);

int mxfp4_col_sparse_repack(struct ggml_tensor * t, const void * data, size_t data_size, int r_tile);

size_t mxfp4_col_sparse_work_size(const struct ggml_tensor * op);

void mxfp4_col_sparse_forward_mul_mat_id(struct ggml_compute_params * params, struct ggml_tensor * op, int r_tile);

}  // namespace ggml::cpu::repack
