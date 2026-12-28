// src/kernels/cuda/iq4xs_mma.cuh - the IQ4_XS mmvq kernel on int8 tensor cores, mirroring
// mmvq_iq3_mma_kernel's ring-buffer structure.  Each 32-value sub-block has one 6-bit scale (ls) and draws
// its values from the 16-entry signed codebook kvalues_iq4nl, so one sub-block is one mma.sync m16n8k32
// MMA, the integer dot scaled by (ls - 32) before the float accumulation, exactly as Split<23>::apply
// does it.  The codebook is decoded in registers with byte_perm against a shared-memory copy of the
// 16-byte table - no 2 KiB grid lookup.
#pragma once

#include "iq_kernels_mma.cuh"

#include <cuda_runtime.h>

namespace basalt::kernels {
namespace {

// COLS is the activation columns per pass: one n8 mma per half (COLS / 8 halves, each reusing the decoded
// weight fragment). COLS = 16 needs STAGES = 2 (the ring would exceed 48 KB at 3); COLS = 8 also uses
// STAGES = 2 so three blocks fit per SM under __launch_bounds__(256, 3) (its ring is ~29 KB, under the
// 34 KB/block ceiling for 3 blocks on sm_120; COLS = 16's 38.5 KB ring does not fit, so it stays at 2).
template<int MT, bool Wide = false, int COLS = 8> struct M4Cfg {
    static constexpr int R = 16 * MT;                              // rows per block
    static constexpr int STAGES = MT == 1 ? 5 : 2;
    static_assert(COLS == 8 || COLS == 16);
    static constexpr int Seg = 2 * sizeof(block_iq4_xs);           // two 256-value blocks per row
    static constexpr int Pitch = Wide ? (Seg + 12 + 15) / 16 * 16 : Seg;
    static constexpr int WBYTES = R * Pitch;                       // weight bytes of a slot
    static constexpr int SLOT = WBYTES + COLS * kM3ColWords * 4;
    static constexpr int RING = STAGES * SLOT;
    static constexpr int SMEM = RING + 16;                         // and the codebook (16 int8)
};
static_assert(M4Cfg<2, true>::SMEM <= 48 * 1024 && M4Cfg<2>::SMEM <= 48 * 1024, "static shared memory");
static_assert(M4Cfg<2, true, 16>::SMEM <= 48 * 1024, "the 16-column ring");
static_assert(16 * M4Cfg<2, true, 16>::R * 9 * 4 <= M4Cfg<2, true, 16>::RING, "the 16-column partial sums");
static_assert(sizeof(block_iq4_xs) == 136, "the block this stages");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// Row `bp` (an IQ4_XS block in shared memory, 4-byte aligned), sub-block ib: the A fragment's 4 values
// 4t..4t+3 (`lo`, low nibbles of qs[16*ib + 4t .. +3]) and 16+4t..16+4t+3 (`hi`, high nibbles), plus the
// sub-block's 6-bit scale and the block scale. `lut` is the 16-entry kvalues_iq4nl table in shared memory.
__device__ __forceinline__ void iq4xs_decode(const uint8_t* bp, int ib, int t, const int8_t* lut, uint32_t& lo,
                                             uint32_t& hi, int& ls, float& dw) {
    const uint32_t w = *(const uint32_t*) (bp + 8 + 16 * ib + 4 * t);
    lo = 0;
    hi = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t byte = (w >> (8 * i)) & 0xFFu;
        lo |= (uint32_t) (uint8_t) lut[byte & 0xFu] << (8 * i);
        hi |= (uint32_t) (uint8_t) lut[byte >> 4] << (8 * i);
    }
    const uint16_t scales_h = *(const uint16_t*) (bp + 2);
    const uint8_t* scales_l = bp + 4;
    ls = (int) ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) | (int) (((scales_h >> (2 * ib)) & 3) << 4);
    dw = __half2float(*(const __half*) bp);
}
// One slot for warp w: blocks 2c and 2c + 1, sub-block w of each, i.e. the lanes L = w + 8 (kbx % 4)
// held in acc[.][half][IIB + s] (IIB = 2 (c & 1)).  C fragment q: row 16 mt + g (q < 2) or + 8, column
// half * 8 + 2 t + (q & 1).  COLS = 16 decodes the weight once per (mt, h) and runs a second n8 mma for the
// columns 8 .. 15.
template<int MT, bool Wide, int COLS, int IIB>
__device__ __forceinline__ void m4_slot(float (&acc)[MT][COLS / 8][4][4], const uint8_t* slot, const int8_t* lut,
                                        int ncols, int w, int g, int t, int c, int rb) {
    using C = M4Cfg<MT, Wide, COLS>;
    const uint32_t* sx = (const uint32_t*) (slot + C::WBYTES);
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        const int k = 8 * s + w;   // the slot's q8_1 block
#pragma unroll
        for (int half = 0; half < COLS / 8; ++half) {
            const int cg = half * 8 + g;   // this half's column group
            uint32_t b0 = 0, b1 = 0;
            if (cg < ncols) {
                const uint32_t* xp = sx + cg * kM3ColWords + 9 * k;
                b0 = xp[1 + t];
                b1 = xp[5 + t];
            }
            const int c0 = half * 8 + 2 * t;
            const float d8a = c0 < ncols ? __low2float(*(const half2*) (sx + c0 * kM3ColWords + 9 * k)) : 0.0f;
            const float d8b =
                c0 + 1 < ncols ? __low2float(*(const half2*) (sx + (c0 + 1) * kM3ColWords + 9 * k)) : 0.0f;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                uint32_t a[4];
                int ls[2];
                float dw[2];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int pad = Wide ? (g * rb + c * C::Seg) & 15 : 0;
                    const auto* bp = slot + (16 * mt + 8 * h + g) * C::Pitch + pad + (C::Seg / 2) * s;
                    iq4xs_decode(bp, w, t, lut, a[h], a[2 + h], ls[h], dw[h]);
                }
                int si[4];
                gm_mma(si, a, b0, b1);
#pragma unroll
                for (int q = 0; q < 4; ++q) {   // Split<23>::apply's scale on the integer dot
                    const int sumi = si[q] * (ls[q >> 1] - 32);
                    const float d = dw[q >> 1] * ((q & 1) ? d8b : d8a);
                    acc[mt][half][IIB + s][q] += d * sumi;
                }
            }
        }
    }
}
#endif

template<int MT, bool Wide = false, int COLS = 8>
__global__ void __launch_bounds__(256, COLS == 8 ? 3 : 2) mmvq_iq4xs_mma_kernel(const uint8_t* __restrict__ W, size_t rb,
                                                                const block_q8_1* __restrict__ X,
                                                                float* __restrict__ y, int n_in, int n_out,
                                                                int ncols, int ld) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using C = M4Cfg<MT, Wide, COLS>;
    __shared__ __align__(16) uint8_t s_m4[C::SMEM];
    int8_t* s_lut = (int8_t*) (s_m4 + C::RING);
    if (threadIdx.x == 0)
        for (int i = 0; i < 16; ++i) s_lut[i] = kvalues_iq4nl[i];
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int row0 = blockIdx.x * C::R;
    const int nch = n_in / 512;
    const int last = n_out - 1;   // rows past n_out stage a valid row, never stored
    const uint8_t* xb = (const uint8_t*) X;
    const size_t col_bytes = (size_t) (n_in / 32) * 36;
    const bool w4 = (((size_t) W | rb) & 3) == 0;   // every row 4-byte aligned (rb is a multiple of 4 here)
    const bool x16 = ((size_t) xb & 15) == 0;       // then so is every run of 16 q8_1 blocks
    auto issue_w = [&](int c) {
        uint8_t* d = s_m4 + (c % C::STAGES) * C::SLOT;
        const uint8_t* src = W + (size_t) c * C::Seg;
        if constexpr (Wide) {
            // Half a warp per row. The row and segment offsets are multiples of four.
            // Each group of eight rows has identical leading padding across its m16 fragments.
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int rr = tid / 16 + 16 * mt;
                const int pad = (rr * (int) rb + c * C::Seg) & 15;
                // 18 chunks: a 272-byte segment (plus pad) is wider than the 16 chunks of 256 bytes.
#pragma unroll
                for (int pass = 0; pass < 2; ++pass) {
                    const int i = tid % 16 + 16 * pass;
                    const int left = pad + C::Seg - i * 16;
                    if (left > 0) {
                        const uint8_t* p = src + (size_t) (row0 + rr) * rb - pad + i * 16;
                        const unsigned addr = (unsigned) __cvta_generic_to_shared(d + rr * C::Pitch + i * 16);
                        asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                                     :: "r"(addr), "l"(p), "r"(min(left, 16)) : "memory");
                    }
                }
            }
        } else if (w4) {
            for (int q = tid; q < C::R * (C::Seg / 4); q += 256) {
                const int rr = q / (C::Seg / 4), wq = q - rr * (C::Seg / 4);
                gm_cp4(d + rr * C::Seg + 4 * wq, src + (size_t) min(row0 + rr, last) * rb + 4 * wq);
            }
        } else {
            for (int q = tid; q < C::R * (C::Seg / 2); q += 256) {
                const int rr = q / (C::Seg / 2), wq = q - rr * (C::Seg / 2);
                *(uint16_t*) (d + rr * C::Seg + 2 * wq) =
                    *(const uint16_t*) (src + (size_t) min(row0 + rr, last) * rb + 2 * wq);
            }
        }
    };
    auto issue_x = [&](int c) {
        uint8_t* d = s_m4 + (c % C::STAGES) * C::SLOT + C::WBYTES;
        const uint8_t* src = xb + (size_t) c * 576;
        if (Wide || x16) {
            for (int q = tid; q < ncols * 36; q += 256) {
                const int cc = q / 36, wq = q - cc * 36;
                gm_cp16(d + cc * (kM3ColWords * 4) + 16 * wq, src + cc * col_bytes + 16 * wq);
            }
        } else {
            for (int q = tid; q < ncols * 144; q += 256) {
                const int cc = q / 144, wq = q - cc * 144;
                gm_cp4(d + cc * (kM3ColWords * 4) + 4 * wq, src + cc * col_bytes + 4 * wq);
            }
        }
    };
    // weights (constant) before pdl_wait, activations after it; group 0 holds all of the first weights
#pragma unroll
    for (int c = 0; c < C::STAGES - 1; ++c)
        if (c < nch) issue_w(c);
    pdl_wait();
#pragma unroll
    for (int c = 0; c < C::STAGES - 1; ++c) {
        if (c < nch) issue_x(c);
        gm_commit();
    }
    float acc[MT][COLS / 8][4][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int half = 0; half < COLS / 8; ++half)
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[mt][half][i][q] = 0.0f;
    for (int c = 0; c < nch; ++c) {
        gm_wait<C::STAGES - 2>();   // slot c is here (this thread's copies) ...
        __syncthreads();            // ... and everyone's; slot (c - 1) % STAGES is free again
        if (c + C::STAGES - 1 < nch) {
            issue_w(c + C::STAGES - 1);
            issue_x(c + C::STAGES - 1);
        }
        gm_commit();
        const uint8_t* slot = s_m4 + (c % C::STAGES) * C::SLOT;
        if (c & 1) m4_slot<MT, Wide, COLS, 2>(acc, slot, s_lut, ncols, w, g, t, c, (int) rb);
        else m4_slot<MT, Wide, COLS, 0>(acc, slot, s_lut, ncols, w, g, t, c, (int) rb);
    }
    gm_wait<0>();
    __syncthreads();
    float* s_part = (float*) s_m4;   // [column][row][9]: warp w's sum at w
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int half = 0; half < COLS / 8; ++half)
#pragma unroll
            for (int q = 0; q < 4; ++q) {   // the butterfly's steps 16 (L and L + 16) and 8
                const int row = 16 * mt + 8 * (q >> 1) + g, col = half * 8 + 2 * t + (q & 1);
                const float lo = acc[mt][half][0][q] + acc[mt][half][2][q];
                const float hi = acc[mt][half][1][q] + acc[mt][half][3][q];
                s_part[(col * C::R + row) * 9 + w] = lo + hi;
            }
    __syncthreads();
    {   // steps 4, 2 and 1: lanes 0..7 -> 0..3 -> 0..1 -> 0
        const int row = tid % C::R;
#pragma unroll
        for (int half = 0; half < COLS / 8; ++half) {
            const int col = half * 8 + tid / C::R;
            if (col < ncols && row0 + row < n_out) {
                const float* p = s_part + (col * C::R + row) * 9;
                const float c0 = p[0] + p[4], c1 = p[1] + p[5], c2 = p[2] + p[6], c3 = p[3] + p[7];
                const float d0 = c0 + c2, d1 = c1 + c3;
                y[(size_t) col * ld + row0 + row] = d0 + d1;
            }
        }
    }
#elif defined(__CUDA_ARCH__)
    __trap();   // the host launches it only where device code for the tensor-core instructions was built
#endif
}

}  // namespace
}  // namespace basalt::kernels
