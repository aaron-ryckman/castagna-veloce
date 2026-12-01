#include "ergo-sparse-mxfp4.h"

#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include "ggml-impl.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#if defined(__AVX2__) && defined(__FMA__)
#    include <immintrin.h>
#endif

namespace ggml::cpu::repack {

namespace {

// Doubled E2M1 values matching kvalues_fp4 / kvalues_mxfp4 in ggml-common.h.
alignas(16) static constexpr int8_t k_mxfp4_lut[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
};

static bool env_sparse_down_enabled() {
    static const bool enabled = []() {
        const char * e = std::getenv("LLAMA_ERGO_SPARSE_DOWN");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return enabled;
}

static float env_sparse_down_thresh() {
    static const float thresh = []() {
        const char * e = std::getenv("LLAMA_ERGO_SPARSE_THRESH");
        if (e == nullptr || e[0] == '\0') {
            return 0.0f;
        }
        float v = std::strtof(e, nullptr);
        return v > 0.0f ? v : 0.0f;
    }();
    return thresh;
}

static bool env_sparse_stats_enabled() {
    static const bool enabled = []() {
        const char * e = std::getenv("LLAMA_ERGO_SPARSE_STATS");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return enabled;
}

static inline int ctz32(uint32_t x) {
#if defined(_MSC_VER)
    unsigned long idx = 0;
    _BitScanForward(&idx, x);
    return (int) idx;
#else
    return __builtin_ctz(x);
#endif
}

static inline int popcnt32(uint32_t x) {
#if defined(_MSC_VER)
    return (int) __popcnt(x);
#else
    return __builtin_popcount(x);
#endif
}

// Repack one expert from row-major block_mxfp4 [N, K/32] into column-major tiled layout:
//   for rt in [0 .. N/R_TILE):
//     for kb in [0 .. K/32):
//       uint8_t scales[R_TILE];          // scales[rr] = blk(rt*R_TILE + rr, kb).e
//       uint8_t qs[32][R_TILE / 2];      // per dk in 0..31, per 64-row half h in 0..R_TILE/64 - 1, per b in 0..31:
//                                        //   lo nibble = row (h*64 + b), hi nibble = row (h*64 + 32 + b)
//
// For R_TILE = 256: each neuron dk is 128 bytes = 1 exact x86 L2 adjacent-cache-line pair!
template <int R_TILE>
static void repack_expert(
        const block_mxfp4 * GGML_RESTRICT src_e,
        uint8_t * GGML_RESTRICT dst_e,
        int64_t N,
        int64_t n_kblk) {
    static_assert(R_TILE == 64 || R_TILE == 128 || R_TILE == 256, "R_TILE must be 64, 128, or 256");
    constexpr int N_HALVES   = R_TILE / 64;
    constexpr int HALF_ROW_B = R_TILE / 2;   // bytes per dk (32, 64, or 128)
    constexpr int KBLK_BYTES = R_TILE * 17;  // scales[R_TILE] + qs[32][R_TILE/2]

    const int64_t n_rtiles = N / R_TILE;

    for (int64_t rt = 0; rt < n_rtiles; ++rt) {
        const int64_t r_base = rt * R_TILE;
        uint8_t * tile_dst   = dst_e + rt * n_kblk * KBLK_BYTES;

        for (int64_t kb = 0; kb < n_kblk; ++kb) {
            uint8_t * dst_scales = tile_dst + kb * KBLK_BYTES;
            uint8_t * dst_qs     = dst_scales + R_TILE;

            for (int h = 0; h < N_HALVES; ++h) {
                const int64_t rh = r_base + h * 64;
                uint8_t * sc_h   = dst_scales + h * 64;
                uint8_t * qs_h   = dst_qs + h * 32;

                for (int b = 0; b < 32; ++b) {
                    const block_mxfp4 & blk_lo = src_e[(rh + b)      * n_kblk + kb];
                    const block_mxfp4 & blk_hi = src_e[(rh + b + 32) * n_kblk + kb];

                    sc_h[b]      = blk_lo.e;
                    sc_h[b + 32] = blk_hi.e;

                    for (int j = 0; j < 16; ++j) {
                        const uint8_t qlo = blk_lo.qs[j];
                        const uint8_t qhi = blk_hi.qs[j];
                        qs_h[(j     ) * HALF_ROW_B + b] = (uint8_t) ((qlo & 0x0F) | ((qhi & 0x0F) << 4));
                        qs_h[(j + 16) * HALF_ROW_B + b] = (uint8_t) ((qlo >> 4)   | (qhi & 0xF0));
                    }
                }
            }
        }
    }
}

#if defined(__AVX2__) && defined(__FMA__)

static inline __m256 e8m0x8_to_fp32_half(const uint8_t * p) {
    const __m128i b8   = _mm_loadl_epi64((const __m128i *) p);
    const __m256i x    = _mm256_cvtepu8_epi32(b8);
    const __m256i norm = _mm256_slli_epi32(_mm256_sub_epi32(x, _mm256_set1_epi32(1)), 23);
    const __m256i lt2  = _mm256_cmpgt_epi32(_mm256_set1_epi32(2), x);
    const __m256i sub  = _mm256_sllv_epi32(_mm256_set1_epi32(0x00200000), x);
    return _mm256_castsi256_ps(_mm256_blendv_epi8(norm, sub, lt2));
}

static inline uint32_t active_mask_32_avx2(const float * x, float thresh) {
    const __m256 v0 = _mm256_loadu_ps(x + 0);
    const __m256 v1 = _mm256_loadu_ps(x + 8);
    const __m256 v2 = _mm256_loadu_ps(x + 16);
    const __m256 v3 = _mm256_loadu_ps(x + 24);
    uint32_t m0, m1, m2, m3;
    if (thresh == 0.0f) {
        const __m256 vz = _mm256_setzero_ps();
        m0 = (uint32_t) _mm256_movemask_ps(_mm256_cmp_ps(v0, vz, _CMP_NEQ_UQ));
        m1 = (uint32_t) _mm256_movemask_ps(_mm256_cmp_ps(v1, vz, _CMP_NEQ_UQ));
        m2 = (uint32_t) _mm256_movemask_ps(_mm256_cmp_ps(v2, vz, _CMP_NEQ_UQ));
        m3 = (uint32_t) _mm256_movemask_ps(_mm256_cmp_ps(v3, vz, _CMP_NEQ_UQ));
    } else {
        const __m256 sign_mask = _mm256_set1_ps(-0.0f);
        const __m256 vt        = _mm256_set1_ps(thresh);
        m0 = (uint32_t) _mm256_movemask_ps(_mm256_cmp_ps(_mm256_andnot_ps(sign_mask, v0), vt, _CMP_GT_OQ));
        m1 = (uint32_t) _mm256_movemask_ps(_mm256_cmp_ps(_mm256_andnot_ps(sign_mask, v1), vt, _CMP_GT_OQ));
        m2 = (uint32_t) _mm256_movemask_ps(_mm256_cmp_ps(_mm256_andnot_ps(sign_mask, v2), vt, _CMP_GT_OQ));
        m3 = (uint32_t) _mm256_movemask_ps(_mm256_cmp_ps(_mm256_andnot_ps(sign_mask, v3), vt, _CMP_GT_OQ));
    }
    return m0 | (m1 << 8) | (m2 << 16) | (m3 << 24);
}

// Helper: accumulate 64 rows from 32 packed nibble bytes into float acc[64] in L1D.
static inline void fmadd_64_avx2(
        const uint8_t * GGML_RESTRICT q_ptr,
        __m256                        va,
        __m256i                       v_lut,
        __m256i                       v_0f,
        float         * GGML_RESTRICT acc) {
    const __m256i packed = _mm256_loadu_si256((const __m256i *) q_ptr);
    const __m256i lo_idx = _mm256_and_si256(packed, v_0f);
    const __m256i hi_idx = _mm256_and_si256(_mm256_srli_epi16(packed, 4), v_0f);
    const __m256i lo_i8  = _mm256_shuffle_epi8(v_lut, lo_idx);
    const __m256i hi_i8  = _mm256_shuffle_epi8(v_lut, hi_idx);

    const __m128i lo0 = _mm256_castsi256_si128(lo_i8);
    const __m128i lo1 = _mm256_extracti128_si256(lo_i8, 1);
    _mm256_store_ps(acc +  0, _mm256_fmadd_ps(va, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo0)), _mm256_load_ps(acc +  0)));
    _mm256_store_ps(acc +  8, _mm256_fmadd_ps(va, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo0, 8))), _mm256_load_ps(acc +  8)));
    _mm256_store_ps(acc + 16, _mm256_fmadd_ps(va, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo1)), _mm256_load_ps(acc + 16)));
    _mm256_store_ps(acc + 24, _mm256_fmadd_ps(va, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo1, 8))), _mm256_load_ps(acc + 24)));

    const __m128i hi0 = _mm256_castsi256_si128(hi_i8);
    const __m128i hi1 = _mm256_extracti128_si256(hi_i8, 1);
    _mm256_store_ps(acc + 32, _mm256_fmadd_ps(va, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi0)), _mm256_load_ps(acc + 32)));
    _mm256_store_ps(acc + 40, _mm256_fmadd_ps(va, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi0, 8))), _mm256_load_ps(acc + 40)));
    _mm256_store_ps(acc + 48, _mm256_fmadd_ps(va, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi1)), _mm256_load_ps(acc + 48)));
    _mm256_store_ps(acc + 56, _mm256_fmadd_ps(va, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi1, 8))), _mm256_load_ps(acc + 56)));
}

static inline void scale_add_64_avx2(
        const float   * GGML_RESTRICT acc,
        const uint8_t * GGML_RESTRICT sc,
        float         * GGML_RESTRICT out) {
    _mm256_store_ps(out +  0, _mm256_fmadd_ps(_mm256_load_ps(acc +  0), e8m0x8_to_fp32_half(sc +  0), _mm256_load_ps(out +  0)));
    _mm256_store_ps(out +  8, _mm256_fmadd_ps(_mm256_load_ps(acc +  8), e8m0x8_to_fp32_half(sc +  8), _mm256_load_ps(out +  8)));
    _mm256_store_ps(out + 16, _mm256_fmadd_ps(_mm256_load_ps(acc + 16), e8m0x8_to_fp32_half(sc + 16), _mm256_load_ps(out + 16)));
    _mm256_store_ps(out + 24, _mm256_fmadd_ps(_mm256_load_ps(acc + 24), e8m0x8_to_fp32_half(sc + 24), _mm256_load_ps(out + 24)));
    _mm256_store_ps(out + 32, _mm256_fmadd_ps(_mm256_load_ps(acc + 32), e8m0x8_to_fp32_half(sc + 32), _mm256_load_ps(out + 32)));
    _mm256_store_ps(out + 40, _mm256_fmadd_ps(_mm256_load_ps(acc + 40), e8m0x8_to_fp32_half(sc + 40), _mm256_load_ps(out + 40)));
    _mm256_store_ps(out + 48, _mm256_fmadd_ps(_mm256_load_ps(acc + 48), e8m0x8_to_fp32_half(sc + 48), _mm256_load_ps(out + 48)));
    _mm256_store_ps(out + 56, _mm256_fmadd_ps(_mm256_load_ps(acc + 56), e8m0x8_to_fp32_half(sc + 56), _mm256_load_ps(out + 56)));
}

// Single-token (cne1 == 1) AVX2 kernel for one output tile of R_TILE rows.
// Pre-extracts all active neuron offsets across all k_blks to drive deep software prefetching
// (eliminating DRAM latency stalls on irregular sparse indices) and processes all R_TILE rows
// in a single pass per active neuron (touching each 128 B cache-line pair once).
template <int R_TILE>
static void compute_tile_b1_avx2(
        const uint8_t * GGML_RESTRICT tile_ptr,
        const float   * GGML_RESTRICT x,
        float         * GGML_RESTRICT y_tile,
        int64_t                       n_kblk,
        float                         thresh,
        uint64_t      *               out_active_k) {
    constexpr int N_HALVES   = R_TILE / 64;
    constexpr int HALF_ROW_B = R_TILE / 2;
    constexpr int KBLK_BYTES = R_TILE * 17;

    alignas(32) float out[R_TILE];
    std::memset(out, 0, sizeof(out));

    // Pre-extract active neuron offsets + float values for deep software prefetching.
    // Fast stack buffer covers up to K = 16384 (Ergo has K = 4096).
    constexpr int STACK_MAX_K = 16384;
    uint32_t stack_qoff[STACK_MAX_K];
    float    stack_val[STACK_MAX_K];
    uint16_t stack_kblk_id[STACK_MAX_K / 32];
    uint16_t stack_kblk_end[STACK_MAX_K / 32];

    std::vector<uint32_t> heap_qoff;
    std::vector<float>    heap_val;
    std::vector<uint16_t> heap_kblk_id;
    std::vector<uint16_t> heap_kblk_end;

    uint32_t * act_qoff;
    float    * act_val;
    uint16_t * act_kblk_id;
    uint16_t * act_kblk_end;

    const int64_t K = n_kblk * 32;
    if (K <= STACK_MAX_K) {
        act_qoff     = stack_qoff;
        act_val      = stack_val;
        act_kblk_id  = stack_kblk_id;
        act_kblk_end = stack_kblk_end;
    } else {
        heap_qoff.resize((size_t) K);
        heap_val.resize((size_t) K);
        heap_kblk_id.resize((size_t) n_kblk);
        heap_kblk_end.resize((size_t) n_kblk);
        act_qoff     = heap_qoff.data();
        act_val      = heap_val.data();
        act_kblk_id  = heap_kblk_id.data();
        act_kblk_end = heap_kblk_end.data();
    }

    int n_act     = 0;
    int n_act_blk = 0;

    for (int64_t kb = 0; kb < n_kblk; ++kb) {
        const float * x_blk = x + kb * 32;
        uint32_t mask = active_mask_32_avx2(x_blk, thresh);
        if (mask == 0) {
            continue;
        }
        const uint32_t kb_qs_base = (uint32_t) (kb * KBLK_BYTES + R_TILE);
        while (mask != 0) {
            const int dk = ctz32(mask);
            mask &= mask - 1;
            act_qoff[n_act] = kb_qs_base + (uint32_t) (dk * HALF_ROW_B);
            act_val[n_act]  = x_blk[dk];
            ++n_act;
        }
        act_kblk_id[n_act_blk]  = (uint16_t) kb;
        act_kblk_end[n_act_blk] = (uint16_t) n_act;
        ++n_act_blk;
    }

    if (out_active_k) {
        *out_active_k += (uint64_t) n_act;
    }

    if (n_act == 0) {
        std::memset(y_tile, 0, sizeof(out));
        return;
    }

    const __m128i lut128 = _mm_loadu_si128((const __m128i *) k_mxfp4_lut);
    const __m256i v_lut  = _mm256_broadcastsi128_si256(lut128);
    const __m256i v_0f   = _mm256_set1_epi8(0x0F);

    // Prime prefetch pipeline: issue 8 active-neuron prefetches ahead to hide DRAM latency (~80 ns).
    constexpr int PF_DIST = 8;
    const int pf_init = std::min(n_act, PF_DIST);
    for (int p = 0; p < pf_init; ++p) {
        const char * pp = (const char *) (tile_ptr + act_qoff[p]);
        _mm_prefetch(pp, _MM_HINT_T0);
        if constexpr (HALF_ROW_B >= 128) {
            _mm_prefetch(pp + 64, _MM_HINT_T0);
        }
    }

    alignas(32) float acc[R_TILE];
    int idx = 0;

    for (int bi = 0; bi < n_act_blk; ++bi) {
        const int64_t kb  = act_kblk_id[bi];
        const int     end = act_kblk_end[bi];

        // Prefetch scales for current (and next) active k_blk.
        const uint8_t * sc_cur = tile_ptr + kb * KBLK_BYTES;
        for (int s_off = 0; s_off < R_TILE; s_off += 64) {
            _mm_prefetch((const char *) (sc_cur + s_off), _MM_HINT_T0);
        }
        if (bi + 1 < n_act_blk) {
            const uint8_t * sc_nxt = tile_ptr + (int64_t) act_kblk_id[bi + 1] * KBLK_BYTES;
            for (int s_off = 0; s_off < R_TILE; s_off += 64) {
                _mm_prefetch((const char *) (sc_nxt + s_off), _MM_HINT_T0);
            }
        }

        std::memset(acc, 0, sizeof(acc));

        for (; idx < end; ++idx) {
            const int pf_idx = idx + PF_DIST;
            if (pf_idx < n_act) {
                const char * pp = (const char *) (tile_ptr + act_qoff[pf_idx]);
                _mm_prefetch(pp, _MM_HINT_T0);
                if constexpr (HALF_ROW_B >= 128) {
                    _mm_prefetch(pp + 64, _MM_HINT_T0);
                }
            }

            const __m256 va       = _mm256_set1_ps(act_val[idx]);
            const uint8_t * q_row = tile_ptr + act_qoff[idx];

            for (int h = 0; h < N_HALVES; ++h) {
                fmadd_64_avx2(q_row + h * 32, va, v_lut, v_0f, acc + h * 64);
            }
        }

        for (int h = 0; h < N_HALVES; ++h) {
            scale_add_64_avx2(acc + h * 64, sc_cur + h * 64, out + h * 64);
        }
    }

    std::memcpy(y_tile, out, sizeof(out));
}

// Multi-token (mc in 2..4) AVX2 kernel: loads each union-active weight row ONCE per micro-batch.
template <int R_TILE>
static void compute_tile_bm_avx2(
        const uint8_t * GGML_RESTRICT tile_ptr,
        const float * const *         xp,
        float * const *               yp,
        int                           mc,
        int64_t                       n_kblk,
        float                         thresh,
        uint64_t      *               out_active_k) {
    constexpr int N_HALVES   = R_TILE / 64;
    constexpr int HALF_ROW_B = R_TILE / 2;
    constexpr int KBLK_BYTES = R_TILE * 17;

    alignas(32) float out[4][R_TILE];
    for (int m = 0; m < mc; ++m) {
        std::memset(out[m], 0, R_TILE * sizeof(float));
    }

    const __m128i lut128 = _mm_loadu_si128((const __m128i *) k_mxfp4_lut);
    const __m256i v_lut  = _mm256_broadcastsi128_si256(lut128);
    const __m256i v_0f   = _mm256_set1_epi8(0x0F);

    uint64_t active_k = 0;

    for (int64_t kb = 0; kb < n_kblk; ++kb) {
        uint32_t masks[4];
        uint32_t u_mask = 0;
        for (int m = 0; m < mc; ++m) {
            masks[m] = active_mask_32_avx2(xp[m] + kb * 32, thresh);
            u_mask |= masks[m];
        }
        if (u_mask == 0) {
            continue;
        }
        if (out_active_k) {
            for (int m = 0; m < mc; ++m) {
                active_k += (uint64_t) popcnt32(masks[m]);
            }
        }

        const uint8_t * kblk_scales = tile_ptr + kb * KBLK_BYTES;
        const uint8_t * kblk_qs     = kblk_scales + R_TILE;

        // Extract union active dks for prefetching within k_blk.
        uint8_t act_dk[32];
        int n_dk = 0;
        uint32_t um = u_mask;
        while (um != 0) {
            act_dk[n_dk++] = (uint8_t) ctz32(um);
            um &= um - 1;
        }

        for (int p = 0; p < std::min(n_dk, 4); ++p) {
            const char * pp = (const char *) (kblk_qs + act_dk[p] * HALF_ROW_B);
            _mm_prefetch(pp, _MM_HINT_T0);
            if constexpr (HALF_ROW_B >= 128) {
                _mm_prefetch(pp + 64, _MM_HINT_T0);
            }
        }

        alignas(32) float acc[4][R_TILE];
        for (int m = 0; m < mc; ++m) {
            if (masks[m] != 0) {
                std::memset(acc[m], 0, R_TILE * sizeof(float));
            }
        }

        for (int di = 0; di < n_dk; ++di) {
            if (di + 4 < n_dk) {
                const char * pp = (const char *) (kblk_qs + act_dk[di + 4] * HALF_ROW_B);
                _mm_prefetch(pp, _MM_HINT_T0);
                if constexpr (HALF_ROW_B >= 128) {
                    _mm_prefetch(pp + 64, _MM_HINT_T0);
                }
            }

            const int dk = act_dk[di];
            const uint32_t bit = 1u << dk;
            const uint8_t * q_row = kblk_qs + dk * HALF_ROW_B;

            for (int h = 0; h < N_HALVES; ++h) {
                const __m256i packed = _mm256_loadu_si256((const __m256i *) (q_row + h * 32));
                const __m256i lo_idx = _mm256_and_si256(packed, v_0f);
                const __m256i hi_idx = _mm256_and_si256(_mm256_srli_epi16(packed, 4), v_0f);
                const __m256i lo_i8  = _mm256_shuffle_epi8(v_lut, lo_idx);
                const __m256i hi_i8  = _mm256_shuffle_epi8(v_lut, hi_idx);

                const __m128i lo0 = _mm256_castsi256_si128(lo_i8);
                const __m128i lo1 = _mm256_extracti128_si256(lo_i8, 1);
                const __m128i hi0 = _mm256_castsi256_si128(hi_i8);
                const __m128i hi1 = _mm256_extracti128_si256(hi_i8, 1);

                const __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo0));
                const __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo0, 8)));
                const __m256 w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo1));
                const __m256 w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo1, 8)));
                const __m256 w4 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi0));
                const __m256 w5 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi0, 8)));
                const __m256 w6 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi1));
                const __m256 w7 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi1, 8)));

                for (int m = 0; m < mc; ++m) {
                    if ((masks[m] & bit) == 0) {
                        continue;
                    }
                    const __m256 va = _mm256_set1_ps(xp[m][kb * 32 + dk]);
                    float * a = acc[m] + h * 64;
                    _mm256_store_ps(a +  0, _mm256_fmadd_ps(va, w0, _mm256_load_ps(a +  0)));
                    _mm256_store_ps(a +  8, _mm256_fmadd_ps(va, w1, _mm256_load_ps(a +  8)));
                    _mm256_store_ps(a + 16, _mm256_fmadd_ps(va, w2, _mm256_load_ps(a + 16)));
                    _mm256_store_ps(a + 24, _mm256_fmadd_ps(va, w3, _mm256_load_ps(a + 24)));
                    _mm256_store_ps(a + 32, _mm256_fmadd_ps(va, w4, _mm256_load_ps(a + 32)));
                    _mm256_store_ps(a + 40, _mm256_fmadd_ps(va, w5, _mm256_load_ps(a + 40)));
                    _mm256_store_ps(a + 48, _mm256_fmadd_ps(va, w6, _mm256_load_ps(a + 48)));
                    _mm256_store_ps(a + 56, _mm256_fmadd_ps(va, w7, _mm256_load_ps(a + 56)));
                }
            }
        }

        for (int h = 0; h < N_HALVES; ++h) {
            const uint8_t * sc_h = kblk_scales + h * 64;
            const __m256 s0 = e8m0x8_to_fp32_half(sc_h +  0);
            const __m256 s1 = e8m0x8_to_fp32_half(sc_h +  8);
            const __m256 s2 = e8m0x8_to_fp32_half(sc_h + 16);
            const __m256 s3 = e8m0x8_to_fp32_half(sc_h + 24);
            const __m256 s4 = e8m0x8_to_fp32_half(sc_h + 32);
            const __m256 s5 = e8m0x8_to_fp32_half(sc_h + 40);
            const __m256 s6 = e8m0x8_to_fp32_half(sc_h + 48);
            const __m256 s7 = e8m0x8_to_fp32_half(sc_h + 56);

            for (int m = 0; m < mc; ++m) {
                if (masks[m] == 0) {
                    continue;
                }
                const float * a = acc[m] + h * 64;
                float * o       = out[m] + h * 64;
                _mm256_store_ps(o +  0, _mm256_fmadd_ps(_mm256_load_ps(a +  0), s0, _mm256_load_ps(o +  0)));
                _mm256_store_ps(o +  8, _mm256_fmadd_ps(_mm256_load_ps(a +  8), s1, _mm256_load_ps(o +  8)));
                _mm256_store_ps(o + 16, _mm256_fmadd_ps(_mm256_load_ps(a + 16), s2, _mm256_load_ps(o + 16)));
                _mm256_store_ps(o + 24, _mm256_fmadd_ps(_mm256_load_ps(a + 24), s3, _mm256_load_ps(o + 24)));
                _mm256_store_ps(o + 32, _mm256_fmadd_ps(_mm256_load_ps(a + 32), s4, _mm256_load_ps(o + 32)));
                _mm256_store_ps(o + 40, _mm256_fmadd_ps(_mm256_load_ps(a + 40), s5, _mm256_load_ps(o + 40)));
                _mm256_store_ps(o + 48, _mm256_fmadd_ps(_mm256_load_ps(a + 48), s6, _mm256_load_ps(o + 48)));
                _mm256_store_ps(o + 56, _mm256_fmadd_ps(_mm256_load_ps(a + 56), s7, _mm256_load_ps(o + 56)));
            }
        }
    }

    for (int m = 0; m < mc; ++m) {
        std::memcpy(yp[m], out[m], R_TILE * sizeof(float));
    }
    if (out_active_k) {
        *out_active_k += active_k;
    }
}

#else  // portable scalar fallback

template <int R_TILE>
static void compute_tile_scalar(
        const uint8_t * GGML_RESTRICT tile_ptr,
        const float   * GGML_RESTRICT x,
        float         * GGML_RESTRICT y_tile,
        int64_t                       n_kblk,
        float                         thresh,
        uint64_t      *               out_active_k) {
    constexpr int N_HALVES   = R_TILE / 64;
    constexpr int HALF_ROW_B = R_TILE / 2;
    constexpr int KBLK_BYTES = R_TILE * 17;

    float out[R_TILE];
    std::memset(out, 0, sizeof(out));

    uint64_t active_k = 0;

    for (int64_t kb = 0; kb < n_kblk; ++kb) {
        const float * x_blk = x + kb * 32;
        uint32_t mask = 0;
        for (int dk = 0; dk < 32; ++dk) {
            const float v = x_blk[dk];
            if ((thresh == 0.0f && v != 0.0f) || (thresh > 0.0f && std::fabs(v) > thresh)) {
                mask |= (1u << dk);
            }
        }
        if (mask == 0) {
            continue;
        }
        if (out_active_k) {
            active_k += (uint64_t) popcnt32(mask);
        }

        const uint8_t * kblk_scales = tile_ptr + kb * KBLK_BYTES;
        const uint8_t * kblk_qs     = kblk_scales + R_TILE;

        float acc[R_TILE];
        std::memset(acc, 0, sizeof(acc));

        uint32_t m = mask;
        while (m != 0) {
            const int dk = ctz32(m);
            m &= m - 1;
            const float a = x_blk[dk];
            const uint8_t * row_qs = kblk_qs + dk * HALF_ROW_B;
            for (int h = 0; h < N_HALVES; ++h) {
                const uint8_t * qh = row_qs + h * 32;
                float * ah = acc + h * 64;
                for (int b = 0; b < 32; ++b) {
                    const uint8_t byte = qh[b];
                    ah[b]      += a * (float) k_mxfp4_lut[byte & 0x0F];
                    ah[b + 32] += a * (float) k_mxfp4_lut[byte >> 4];
                }
            }
        }

        for (int r = 0; r < R_TILE; ++r) {
            out[r] += acc[r] * GGML_E8M0_TO_FP32_HALF(kblk_scales[r]);
        }
    }

    std::memcpy(y_tile, out, sizeof(out));
    if (out_active_k) {
        *out_active_k += active_k;
    }
}

#endif

struct mmid_row_mapping {
    int32_t i1;
    int32_t i2;
};

template <int R_TILE>
static void forward_mul_mat_id_impl(struct ggml_compute_params * params, struct ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];
    const ggml_tensor * ids  = op->src[2];
    ggml_tensor *       dst  = op;

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    GGML_ASSERT(nb00 == ggml_type_size(src0->type));
    GGML_ASSERT(nb10 == ggml_type_size(src1->type));
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1 && nb1 <= nb2 && nb2 <= nb3);
    GGML_ASSERT(ne03 == 1 && ne13 == 1 && ne3 == 1);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(ne00 % QK_MXFP4 == 0);
    GGML_ASSERT(ne01 % R_TILE == 0);

    const int64_t n_ids    = ids->ne[0];
    const int64_t n_tokens = ids->ne[1];
    const int64_t n_as     = ne02;
    const int64_t n_kblk   = ne00 / QK_MXFP4;
    const int64_t n_rtiles = ne01 / R_TILE;

    char * wcur = (char *) params->wdata;
    auto * matrix_row_counts = (int64_t *) wcur;
    wcur += GGML_PAD((size_t) n_as * sizeof(int64_t), sizeof(int64_t));

    auto * active_experts = (int32_t *) wcur;
    wcur += GGML_PAD((size_t) n_as * sizeof(int32_t), sizeof(int64_t));

    auto * n_active_ptr = (int64_t *) wcur;
    wcur += sizeof(int64_t);

    auto * matrix_rows = (mmid_row_mapping *) wcur;
    const int64_t row_stride = n_ids * n_tokens;

    const size_t wneed = (size_t) ((char *) (matrix_rows + n_as * row_stride) - (char *) params->wdata);
    GGML_ASSERT(params->wsize >= wneed);

    if (ith == 0) {
        std::memset(matrix_row_counts, 0, (size_t) n_as * sizeof(int64_t));

        for (int32_t iid1 = 0; iid1 < (int32_t) n_tokens; ++iid1) {
            for (int32_t id = 0; id < (int32_t) n_ids; ++id) {
                const int32_t i02 =
                    *(const int32_t *) ((const char *) ids->data + iid1 * ids->nb[1] + id * ids->nb[0]);
                GGML_ASSERT(i02 >= 0 && i02 < n_as);

                const int64_t pos = matrix_row_counts[i02]++;
                matrix_rows[i02 * row_stride + pos] = { id, iid1 };
            }
        }

        int64_t n_act = 0;
        for (int32_t e = 0; e < (int32_t) n_as; ++e) {
            if (matrix_row_counts[e] > 0) {
                active_experts[n_act++] = e;
            }
        }
        *n_active_ptr = n_act;
        ggml_threadpool_chunk_set(params->threadpool, nth);
    }

    ggml_barrier(params->threadpool);

    const int64_t n_active    = *n_active_ptr;
    const int64_t total_tasks = n_active * n_rtiles;
    const float   thresh      = env_sparse_down_thresh();
    const bool    track_stats = env_sparse_stats_enabled();

    constexpr size_t KBLK_BYTES = (size_t) R_TILE * 17;
    const size_t     tile_bytes = (size_t) n_kblk * KBLK_BYTES;

    uint64_t local_active_k = 0;
    uint64_t local_total_k  = 0;

    int current_task = ith;
    while (current_task < total_tasks) {
        const int64_t a_idx  = current_task / n_rtiles;
        const int64_t rt     = current_task % n_rtiles;
        const int32_t cur_a  = active_experts[a_idx];
        const int64_t cne1   = matrix_row_counts[cur_a];
        const int64_t r_base = rt * R_TILE;

        const uint8_t * tile_ptr = (const uint8_t *) src0->data + (size_t) cur_a * nb02 + (size_t) rt * tile_bytes;
        const mmid_row_mapping * rows = matrix_rows + (size_t) cur_a * row_stride;

        uint64_t * stat_ptr = (track_stats && rt == 0) ? &local_active_k : nullptr;
        if (stat_ptr) {
            local_total_k += (uint64_t) cne1 * (uint64_t) ne00;
        }

#if defined(__AVX2__) && defined(__FMA__)
        if (cne1 == 1) {
            const int32_t id  = rows[0].i1;
            const int32_t i12 = rows[0].i2;
            const int64_t i11 = id % ne11;

            const float * x = (const float *) ((const char *) src1->data + i11 * nb11 + i12 * nb12);
            float *       y = (float *)       ((char *)       dst->data  + id  * nb1  + i12 * nb2) + r_base;

            compute_tile_b1_avx2<R_TILE>(tile_ptr, x, y, n_kblk, thresh, stat_ptr);
        } else {
            for (int64_t m0 = 0; m0 < cne1; m0 += 4) {
                const int mc = (int) std::min<int64_t>(4, cne1 - m0);
                if (mc == 1) {
                    const int32_t id  = rows[m0].i1;
                    const int32_t i12 = rows[m0].i2;
                    const int64_t i11 = id % ne11;

                    const float * x = (const float *) ((const char *) src1->data + i11 * nb11 + i12 * nb12);
                    float *       y = (float *)       ((char *)       dst->data  + id  * nb1  + i12 * nb2) + r_base;

                    compute_tile_b1_avx2<R_TILE>(tile_ptr, x, y, n_kblk, thresh, stat_ptr);
                } else {
                    const float * xp[4];
                    float *       yp[4];
                    for (int m = 0; m < mc; ++m) {
                        const int32_t id  = rows[m0 + m].i1;
                        const int32_t i12 = rows[m0 + m].i2;
                        const int64_t i11 = id % ne11;
                        xp[m] = (const float *) ((const char *) src1->data + i11 * nb11 + i12 * nb12);
                        yp[m] = (float *)       ((char *)       dst->data  + id  * nb1  + i12 * nb2) + r_base;
                    }
                    compute_tile_bm_avx2<R_TILE>(tile_ptr, xp, yp, mc, n_kblk, thresh, stat_ptr);
                }
            }
        }
#else
        for (int64_t m = 0; m < cne1; ++m) {
            const int32_t id  = rows[m].i1;
            const int32_t i12 = rows[m].i2;
            const int64_t i11 = id % ne11;

            const float * x = (const float *) ((const char *) src1->data + i11 * nb11 + i12 * nb12);
            float *       y = (float *)       ((char *)       dst->data  + id  * nb1  + i12 * nb2) + r_base;

            compute_tile_scalar<R_TILE>(tile_ptr, x, y, n_kblk, thresh, stat_ptr);
        }
#endif

        current_task = ggml_threadpool_chunk_add(params->threadpool, 1);
    }

    if (track_stats && local_total_k > 0) {
        static std::atomic<uint64_t> g_active_k{0};
        static std::atomic<uint64_t> g_total_k{0};
        static std::atomic<uint64_t> g_calls{0};
        g_active_k.fetch_add(local_active_k, std::memory_order_relaxed);
        g_total_k.fetch_add(local_total_k, std::memory_order_relaxed);
        const uint64_t c = g_calls.fetch_add(1, std::memory_order_relaxed) + 1;
        if (c % 2000 == 0) {
            const uint64_t ak = g_active_k.load(std::memory_order_relaxed);
            const uint64_t tk = g_total_k.load(std::memory_order_relaxed);
            const double act_pct = tk > 0 ? 100.0 * (double) ak / (double) tk : 0.0;
            std::fprintf(stderr,
                "[ergo-sparse-mxfp4] calls=%llu active_neurons=%.2f%% (skipped=%.2f%%, thresh=%g)\n",
                (unsigned long long) c, act_pct, 100.0 - act_pct, (double) thresh);
        }
    }
}

}  // namespace

bool mxfp4_col_sparse_should_use(const struct ggml_tensor * cur, int * out_r_tile) {
    if (!env_sparse_down_enabled()) {
        return false;
    }
    if (cur == nullptr || cur->type != GGML_TYPE_MXFP4) {
        return false;
    }
    if (ggml_n_dims(cur) != 3) {
        return false;
    }
    if (cur->ne[0] % QK_MXFP4 != 0) {
        return false;
    }
    if (cur->name[0] == '\0' || std::strstr(cur->name, "ffn_down_exps") == nullptr) {
        return false;
    }
    if (cur->ne[1] % 256 == 0) {
        if (out_r_tile) {
            *out_r_tile = 256;
        }
        return true;
    }
    if (cur->ne[1] % 128 == 0) {
        if (out_r_tile) {
            *out_r_tile = 128;
        }
        return true;
    }
    if (cur->ne[1] % 64 == 0) {
        if (out_r_tile) {
            *out_r_tile = 64;
        }
        return true;
    }
    return false;
}

int mxfp4_col_sparse_repack(struct ggml_tensor * t, const void * data, size_t data_size, int r_tile) {
    GGML_ASSERT(t->type == GGML_TYPE_MXFP4);
    GGML_ASSERT(t->ne[0] % QK_MXFP4 == 0);
    GGML_ASSERT(t->ne[1] % r_tile == 0);

    const int64_t K      = t->ne[0];
    const int64_t N      = t->ne[1];
    const int64_t E      = t->ne[2] * t->ne[3];
    const int64_t n_kblk = K / QK_MXFP4;

    const size_t expert_blocks = (size_t) N * (size_t) n_kblk;
    const size_t expert_bytes  = expert_blocks * sizeof(block_mxfp4);
    GGML_ASSERT(data_size == (size_t) E * expert_bytes);

    const auto * src_all = (const block_mxfp4 *) data;
    auto *       dst_all = (uint8_t *) t->data;

    auto run_range = [&](int64_t e0, int64_t e1) {
        for (int64_t e = e0; e < e1; ++e) {
            const block_mxfp4 * src_e = src_all + (size_t) e * expert_blocks;
            uint8_t *           dst_e = dst_all + (size_t) e * expert_bytes;
            if (r_tile == 256) {
                repack_expert<256>(src_e, dst_e, N, n_kblk);
            } else if (r_tile == 128) {
                repack_expert<128>(src_e, dst_e, N, n_kblk);
            } else {
                repack_expert<64>(src_e, dst_e, N, n_kblk);
            }
        }
    };

    const unsigned hw = std::thread::hardware_concurrency();
    const int n_thr   = (E >= 16 && data_size >= 64ULL * 1024 * 1024 && hw > 1)
                            ? (int) std::min<unsigned>(8u, std::min<unsigned>(hw, (unsigned) E))
                            : 1;
    if (n_thr <= 1) {
        run_range(0, E);
    } else {
        std::vector<std::thread> threads;
        threads.reserve((size_t) n_thr);
        for (int i = 0; i < n_thr; ++i) {
            const int64_t e0 = (E * i) / n_thr;
            const int64_t e1 = (E * (i + 1)) / n_thr;
            threads.emplace_back(run_range, e0, e1);
        }
        for (auto & th : threads) {
            th.join();
        }
    }

    return 0;
}

size_t mxfp4_col_sparse_work_size(const struct ggml_tensor * op) {
    GGML_ASSERT(op->op == GGML_OP_MUL_MAT_ID);
    const int64_t n_as     = op->src[0]->ne[2];
    const int64_t n_ids    = op->src[2]->ne[0];
    const int64_t n_tokens = op->src[2]->ne[1];

    size_t size = 0;
    size += GGML_PAD((size_t) n_as * sizeof(int64_t), sizeof(int64_t));
    size += GGML_PAD((size_t) n_as * sizeof(int32_t), sizeof(int64_t));
    size += sizeof(int64_t);
    size += (size_t) n_as * (size_t) n_ids * (size_t) n_tokens * sizeof(mmid_row_mapping);
    return size;
}

void mxfp4_col_sparse_forward_mul_mat_id(struct ggml_compute_params * params, struct ggml_tensor * op, int r_tile) {
    if (r_tile == 256) {
        forward_mul_mat_id_impl<256>(params, op);
    } else if (r_tile == 128) {
        forward_mul_mat_id_impl<128>(params, op);
    } else {
        forward_mul_mat_id_impl<64>(params, op);
    }
}

}  // namespace ggml::cpu::repack
