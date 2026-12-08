#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>

using u16 = uint16_t;
using u32 = uint32_t;
using B4 = short __attribute__((ext_vector_type(4)));
using F4 = float __attribute__((ext_vector_type(4)));
using U4 = uint32_t __attribute__((ext_vector_type(4)));

constexpr int queries = 581, heads = 16, dim = 64, page_size = 576;
constexpr int bank_stride = page_size * heads * dim;
constexpr float log2_scale = 0.18033688011112042f;

__device__ __forceinline__ B4 load4(const u16* ptr) {
    return *reinterpret_cast<const B4*>(ptr);
}

__device__ __forceinline__ u16 bf16(float value) {
    union { float f; u32 u; } bits{value};
    return (bits.u + 0x7fffU + ((bits.u >> 16) & 1)) >> 16;
}

__device__ __forceinline__ F4 mfma(B4 a, B4 b, F4 c) {
    return __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a, b, c, 0, 0, 0);
}

// Each lane loads four adjacent channels from one token. Exchange the
// packed words within the wave to recover four tokens of one channel.
__device__ __forceinline__ B4 v_register_transpose(
    const u16* values, int tile_token, int limit, int channel_base, int lane
) {
    int col = lane % 16;
    int group = lane / 16;
    int token = tile_token + group * 4 + col % 4;
    B4 fragment = token < limit
        ? load4(values + token * dim + channel_base + (col / 4) * 4)
        : B4{};
    u32 lo = static_cast<u16>(fragment[0]) | (static_cast<u32>(static_cast<u16>(fragment[1])) << 16);
    u32 hi = static_cast<u16>(fragment[2]) | (static_cast<u32>(static_cast<u16>(fragment[3])) << 16);
    B4 result{};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int from = group * 16 + (col / 4) * 4 + i;
        u32 a = __shfl(lo, from);
        u32 b = __shfl(hi, from);
        result[i] = ((col & 2) ? b : a) >> ((col & 1) * 16);
    }
    return result;
}

template <int Tile, int Threads>
__device__ __forceinline__ void stage_operands(
    u16* tile, const u16* bank, int start, int valid, int tid
) {
    #pragma unroll
    for (int piece = 0; piece < Tile * dim / (8 * Threads); ++piece) {
        int pos = (piece * Threads + tid) * 8;
        int row = pos / dim;
        int col = pos % dim;
        U4 key{}, val{};
        if (row < valid) {
            key = *reinterpret_cast<const U4*>(bank + (start + row) * dim + col);
            val = *reinterpret_cast<const U4*>(bank + bank_stride + (start + row) * dim + col);
        }
        *reinterpret_cast<U4*>(tile + pos) = key;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int c = col + j;
            tile[Tile * dim + c * Tile + (row ^ ((c & 7) * 4))] = val[j / 2] >> ((j % 2) * 16);
        }
    }
}

// Pack V is already in contraction order. Cooperatively move each vector
// once per workgroup. No transpose or scalar store is needed for a full tile.
template <int Tile, int Threads, bool Full = false>
__device__ __forceinline__ void stage_packed_operands(
    u16* dst, const u16* k, const u16* packed, int start, int valid, int tid
) {
    constexpr int slots = Tile * dim / 8;
    #pragma unroll
    for (int i=0; i<(slots+Threads-1)/Threads; ++i) {
        int item=i*Threads+tid;
        if (item < slots) {
            int offset=item*8;
            int row=offset/dim;
            U4 key{}, value{};
            if (Full || row<valid)
                key=*reinterpret_cast<const U4*>(k+start*dim+offset);
            int first=(offset/(4*dim))*4;
            if (Full || first<valid) {
                value=*reinterpret_cast<const U4*>(packed+start*dim+offset);
                if (!Full && first+4>valid) {
                    u32 low=first+2<=valid ? 0xffffffffU : 0x0000ffffU;
                    u32 high=first+2>=valid ? 0U : 0x0000ffffU;
                    value[0]&=low; value[2]&=low;
                    value[1]&=high; value[3]&=high;
                }
            }
            *reinterpret_cast<U4*>(dst+offset)=key;
            *reinterpret_cast<U4*>(dst+Tile*dim+offset)=value;
        }
    }
}

// K Q^T produces exactly the register layout that V^T P consumes.
// The softmax reduces across the four lane groups and writes no P to LDS.
template <int QPerWave, int Tile, int Mode, int Waves>
__global__ __launch_bounds__(64 * Waves) void transposed_attention(
    const u16* query, const u16* pool, const int* pages, const int* meta,
    float* partial, float* maxima, float* sums, int part_pages, int q_token, int q_head,
    const u16* packed_values
) {
    constexpr int block_q = Waves * QPerWave;
    constexpr int q_tiles = QPerWave / 16;
    constexpr int kv_tiles = Tile / 16;
    constexpr int total_q_blocks = (queries + block_q - 1) / block_q;
    constexpr int group_size = 64 * Waves;
    constexpr bool use_lds = Mode == 1 || Mode == 9;
    int h = blockIdx.x, qb = blockIdx.y, part = blockIdx.z;
    int count = meta[0];
    int first = part * part_pages;
    if (first >= count) return;
    int end = min(first + part_pages, count);
    int tid = threadIdx.x, wave = tid / 64, lane = tid % 64;
    int col = lane % 16, group = lane / 16;
    int query_start = qb * block_q + wave * QPerWave;

    __shared__ __align__(16) u16 lds[use_lds ? 2 * Tile * dim : 1];
    B4 q[q_tiles][4];
    F4 acc[q_tiles][4];
    float my_max[q_tiles], my_sum[q_tiles];
    #pragma unroll
    for (int r = 0; r < q_tiles; ++r) {
        int token = query_start + r * 16 + col;
        my_max[r] = -INFINITY;
        my_sum[r] = 0;
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
            q[r][d] = token < queries
                ? load4(query + token * q_token + h * q_head + d * 16 + group * 4)
                : B4{};
            acc[r][d] = F4{};
        }
    }

    for (int p = first; p < end; ++p) {
        const int64_t page_offset = static_cast<int64_t>(pages[p]) * bank_stride;
        const auto bank = pool + 2 * page_offset + h * page_size * dim;
        const u16* packed_page = nullptr;
        if constexpr (Mode == 9) packed_page = packed_values + page_offset + h * page_size * dim;
        int length = p == count - 1 ? meta[1] : page_size;
        for (int t = 0; t < length; t += Tile) {
            int limit = min(Tile, length - t);
            if constexpr (use_lds) {
                if constexpr (Mode == 9)
                    stage_packed_operands<Tile, group_size>(lds, bank, packed_page, t, limit, tid);
                else
                    stage_operands<Tile, group_size>(lds, bank, t, limit, tid);
                __syncthreads();
            }
            B4 keys[kv_tiles][4], values[kv_tiles][4];
            #pragma unroll
            for (int j = 0; j < kv_tiles; ++j) {
                int row = j * 16 + col;
                #pragma unroll
                for (int d = 0; d < 4; ++d) {
                    int channel = d * 16 + col;
                    if constexpr (use_lds) {
                        keys[j][d] = load4(lds + row * dim + d * 16 + group * 4);
                        if constexpr (Mode == 9)
                            values[j][d] = load4(lds + Tile*dim + ((j*4+group)*dim+channel)*4);
                        else
                            values[j][d] = load4(lds + Tile * dim + channel * Tile
                                                    + ((j * 16 + group * 4) ^ ((channel & 7) * 4)));
                    } else {
                        keys[j][d] = row < limit
                            ? load4(bank + (t + row) * dim + d * 16 + group * 4)
                            : B4{};
                        if constexpr (Mode == 2) {
                            values[j][d] = v_register_transpose(
                                bank + bank_stride + t * dim, j * 16, limit, d * 16, lane
                            );
                        } else {
                            B4 fragment{};
                            #pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                int token = j * 16 + group * 4 + i;
                                if (token < limit) fragment[i] = bank[bank_stride + (t + token) * dim + channel];
                            }
                            values[j][d] = fragment;
                        }
                    }
                }
            }

            #pragma unroll
            for (int r = 0; r < q_tiles; ++r) {
                F4 scores[kv_tiles];
                float peak = -INFINITY;
                #pragma unroll
                for (int j = 0; j < kv_tiles; ++j) {
                    F4 x{};
                    #pragma unroll
                    for (int d = 0; d < 4; ++d) x = mfma(keys[j][d], q[r][d], x);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        x[i] = j * 16 + group * 4 + i < limit ? x[i] * log2_scale : -INFINITY;
                        peak = fmaxf(peak, x[i]);
                    }
                    scores[j] = x;
                }

                peak = fmaxf(peak, __shfl_xor(peak, 16));
                peak = fmaxf(peak, __shfl_xor(peak, 32));
                peak = fmaxf(peak, my_max[r]);
                float alpha = exp2f(my_max[r] - peak);
                B4 probabilities[kv_tiles];
                float total = 0;
                #pragma unroll
                for (int j = 0; j < kv_tiles; ++j) {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        float probability = exp2f(scores[j][i] - peak);
                        total += probability;
                        probabilities[j][i] = bf16(probability);
                    }
                }
                total += __shfl_xor(total, 16);
                total += __shfl_xor(total, 32);
                my_max[r] = peak;
                my_sum[r] = my_sum[r] * alpha + total;
                #pragma unroll
                for (int d = 0; d < 4; ++d) {
                    F4 x = acc[r][d] * alpha;
                    #pragma unroll
                    for (int j = 0; j < kv_tiles; ++j) x = mfma(values[j][d], probabilities[j], x);
                    acc[r][d] = x;
                }
            }
            if constexpr (use_lds) __syncthreads();
        }
    }

    int base = ((part * total_q_blocks + qb) * heads + h) * block_q + wave * QPerWave;
    #pragma unroll
    for (int r = 0; r < q_tiles; ++r) {
        int row = base + r * 16 + col;
        if (!group) {
            maxima[row] = my_max[r];
            sums[row] = my_sum[r];
        }
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
            *reinterpret_cast<F4*>(partial + row * dim + d * 16 + group * 4) = acc[r][d];
        }
    }
}

__device__ __forceinline__ float operand_exp2(float x) {
#ifdef MAP2_PV_NATIVE_EXP
    float y;
    asm("v_exp_f32 %0, %1" : "=v"(y) : "v"(x));
    return y;
#else
    return exp2f(x);
#endif
}

template <bool IsFull> struct TileBound {
    static constexpr bool full = IsFull;
};

using F16 = float __attribute__((ext_vector_type(16)));

__device__ __forceinline__ F16 mfma32(B4 a, B4 b, F16 c) {
    return __builtin_amdgcn_mfma_f32_32x32x8bf16_1k(a, b, c, 0, 0, 0);
}

__device__ __forceinline__ F16 pv_mfma32(B4 a, B4 b, F16 c) {
#ifdef MAP2_PV_AGPR
    F16 value;
    asm("v_mfma_f32_32x32x8_bf16 %0, %1, %2, %3"
        : "=a"(value) : "v"(a), "v"(b), "a"(c));
    return value;
#else
    return mfma32(a, b, c);
#endif
}

// In the 32x32 MFMA result, lane l holds D[8*j+4*(l/32)+i][l%32]
// in register 4*j+i. Each consecutive group of four is a B operand
// for the following 8-wide contraction. Probability transport is free.
template <int Tile, int Mode, int Waves>
__global__ __launch_bounds__(64 * Waves) void transposed_attention32(
    const u16* query, const u16* pool, const int* pages, const int* meta,
    float* partial, float* maxima, float* sums, int part_pages, int q_token, int q_head,
    const u16* packed_values, const u16* packed_keys
) {
    constexpr int block_q = Waves * 32;
    constexpr int q_blocks = (queries + block_q - 1) / block_q;
    constexpr int groups = Tile / 32;
    constexpr bool use_lds = Mode == 4 || Mode == 8;
    int head = blockIdx.x, qb = blockIdx.y, part = blockIdx.z;
    int count = meta[0], first = part * part_pages;
    if (first >= count) return;
    int end = min(first + part_pages, count);
    int tid = threadIdx.x, lane = tid % 64, col = lane % 32, paired = lane / 32;
    int query_id = qb * block_q + tid / 64 * 32 + col;

    __shared__ __align__(16) u16 lds[use_lds ? 2 * Tile * dim : 1];
    B4 q[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        q[i] = query_id < queries
            ? load4(query + query_id * q_token + head * q_head + i * 8 + paired * 4)
            : B4{};
    }
    F16 output[2]{};
    float prev_max = -INFINITY;
    float prev_sum = 0;
    for (int p = first; p < end; ++p) {
        int page = pages[p];
        const auto bank = pool + static_cast<int64_t>(page) * 2 * bank_stride + head * page_size * dim;
        const u16* packed_page = nullptr;
        const u16* packed_key = nullptr;
        if constexpr (Mode >= 6) {
            auto offset = static_cast<int64_t>(page) * bank_stride + head * page_size * dim;
            packed_page = packed_values + offset;
            if constexpr (Mode == 7) packed_key = packed_keys + offset;
        }
#ifdef MAP2_ATT_TILE_LOOKAHEAD
        B4 next_key[MAP2_ATT_TILE_LOOKAHEAD];
#endif
        int length = p == count - 1 ? meta[1] : page_size;
        for (int t = 0; t < length; t += Tile) {
            int limit = min(Tile, length - t);
            auto process_tile = [&](auto bound) {
            constexpr bool full = decltype(bound)::full;
            if constexpr (use_lds) {
                if constexpr (Mode == 8)
                    stage_packed_operands<Tile,64*Waves,full>(lds,bank,packed_page,t,limit,tid);
                else
                    stage_operands<Tile,64*Waves>(lds,bank,t,limit,tid);
                __syncthreads();
            }
            auto load_key = [&](int j, int i) {
                int row = j * 32 + col;
                    B4 k;
                    if constexpr (use_lds) k = load4(lds + row * dim + i * 8 + paired * 4);
                    else if constexpr (Mode == 7)
                        k = (full || row < limit) ? load4(packed_key + ((i * 2 + paired) * page_size + t + row) * 4) : B4{};
                    else k = (full || row < limit) ? load4(bank + (t + row) * dim + i * 8 + paired * 4) : B4{};
                return k;
            };
            auto load_value = [&](int d, int j) {
                int c = d * 32 + col;
                    B4 v{};
                    int start = j * 8 + paired * 4;
                    if constexpr (Mode == 8) {
                        v = load4(lds + Tile * dim + (start / 4 * dim + c) * 4);
                    } else if constexpr (use_lds) {
                        v = load4(lds + Tile * dim + c * Tile + (start ^ ((c & 7) * 4)));
                    } else if constexpr (Mode >= 6) {
                        // Packed as [page, head, token_group_of_4, channel, token_in_group].
                        const u16* src = packed_page + ((t + start) / 4 * dim + c) * 4;
                        if (full || start + 4 <= limit) {
                            v = load4(src);
                        } else if (start < limit) {
                            #pragma unroll
                            for (int i = 0; i < 4; ++i)
                                if (full || start + i < limit) v[i] = src[i];
                        }
                    } else if constexpr (Mode == 5) {
                        // 4x4 transpose in registers: each wave has two independent 32-lane groups.
                        int row = start + col % 4;
                        B4 z = (full || row < limit)
                            ? load4(bank + bank_stride + (t + row) * dim + d * 32 + (col / 4) * 4)
                            : B4{};
                        u32 lo = static_cast<u16>(z[0]) | (static_cast<u32>(static_cast<u16>(z[1])) << 16);
                        u32 hi = static_cast<u16>(z[2]) | (static_cast<u32>(static_cast<u16>(z[3])) << 16);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            int lane = paired * 32 + (col / 4) * 4 + i;
                            u32 a = __shfl(lo, lane), b = __shfl(hi, lane);
                            v[i] = ((col & 2) ? b : a) >> ((col & 1) * 16);
                        }
                    } else {
                        #pragma unroll
                        for (int i = 0; i < 4; ++i)
                            if (full || start + i < limit)
                                v[i] = bank[bank_stride + (t + start + i) * dim + c];
                    }
                return v;
            };
#ifdef MAP2_ATT_PREFETCH_K
            B4 early_k[groups][8];
            #pragma unroll
            for (int j = 0; j < groups; ++j) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) early_k[j][i] = load_key(j, i);
            }
            __builtin_amdgcn_sched_barrier(0);
#endif
            F16 scores[groups];
#ifdef MAP2_PV_ENABLE_TREE
            F4 maximum_part{-INFINITY, -INFINITY, -INFINITY, -INFINITY};
#else
            float maximum = -INFINITY;
#endif
            #pragma unroll
            for (int j = 0; j < groups; ++j) {
                F16 result{};
#ifdef MAP2_PV_QK_ILP
                F16 secondary{};
#endif
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    B4 k;
#ifdef MAP2_ATT_PREFETCH_K
                    k = early_k[j][i];
#else
#ifdef MAP2_ATT_TILE_LOOKAHEAD
                    if constexpr (Mode == 6 && full) {
                        if (t > 0 && j == 0 && i < MAP2_ATT_TILE_LOOKAHEAD)
                            k = next_key[i];
                        else
                            k = load_key(j, i);
                    } else
#endif
                    k = load_key(j, i);
#endif
#ifdef MAP2_PV_QK_ILP
                    // Independent dependency chains let the compiler overlap consecutive MFMA.
                    if (i & 1)
                        secondary = mfma32(k, q[i], secondary);
                    else
                        result = mfma32(k, q[i], result);
#else
                    result = mfma32(k, q[i], result);
#endif
                }
#ifdef MAP2_PV_QK_ILP
                result += secondary;
#endif
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    int token = j * 32 + 8 * (i / 4) + paired * 4 + i % 4;
                    result[i] = (full || token < limit) ? result[i] * log2_scale : -INFINITY;
#ifdef MAP2_PV_ENABLE_TREE
                    maximum_part[i % 4] = fmaxf(maximum_part[i % 4], result[i]);
#else
                    maximum = fmaxf(maximum, result[i]);
#endif
                }
                scores[j] = result;
            }
#ifdef MAP2_PV_ENABLE_TREE
            float maximum = fmaxf(fmaxf(maximum_part[0], maximum_part[1]),
                                  fmaxf(maximum_part[2], maximum_part[3]));
#endif
#ifdef MAP2_ATT_PREFETCH_V
            B4 early_v[2][Tile / 8];
            #pragma unroll
            for (int d = 0; d < 2; ++d) {
                #pragma unroll
                for (int j = 0; j < Tile / 8; ++j) early_v[d][j] = load_value(d, j);
            }
            __builtin_amdgcn_sched_barrier(0);
#endif
#ifdef MAP2_ATT_FIRST_V
            B4 first_value = load_value(0, 0);
            __builtin_amdgcn_sched_barrier(0);
#endif
            maximum = fmaxf(prev_max, fmaxf(maximum, __shfl_xor(maximum, 32)));
            float scale = operand_exp2(prev_max - maximum);
#ifdef MAP2_PV_ENABLE_TREE
            F4 sum_part{};
#else
            float local_sum = 0;
#endif
            B4 probability[Tile / 8];
            #pragma unroll
            for (int j = 0; j < groups; ++j) {
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    float x = operand_exp2(scores[j][i] - maximum);
                    probability[j * 4 + i / 4][i % 4] = bf16(x);
#ifdef MAP2_PV_ENABLE_TREE
                    sum_part[i % 4] += x;
#else
                    local_sum += x;
#endif
                }
            }
#ifdef MAP2_PV_ENABLE_TREE
            float local_sum = (sum_part[0] + sum_part[1]) + (sum_part[2] + sum_part[3]);
#endif
            prev_sum = prev_sum * scale + (local_sum + __shfl_xor(local_sum, 32));
            prev_max = maximum;
#ifdef MAP2_ATT_TILE_LOOKAHEAD
            // A uniform page-local check avoids prefetching into a partial
            // tail or the next physical page. All waves compute PV while the
            // first K operands for the next tile are in flight.
            if constexpr (Mode == 6 && full) {
                if (t + 2 * Tile <= length) {
                    #pragma unroll
                    for (int i=0; i<MAP2_ATT_TILE_LOOKAHEAD; ++i) {
                        next_key[i] = load4(
                            bank + (t + Tile + col) * dim + i * 8 + paired * 4
                        );
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
#endif

            #pragma unroll
            for (int d = 0; d < 2; ++d) {
                F16 value = output[d] * scale;
                #pragma unroll
                for (int j = 0; j < Tile / 8; ++j) {
                    B4 v;
#ifdef MAP2_ATT_PREFETCH_V
                    v = early_v[d][j];
#else
#ifdef MAP2_ATT_FIRST_V
                    v = (d == 0 && j == 0) ? first_value : load_value(d, j);
#else
                    v = load_value(d, j);
#endif
#endif
                    value = pv_mfma32(v, probability[j], value);
                }
                output[d] = value;
            }
            if constexpr (use_lds) __syncthreads();
            };
#ifdef MAP2_ATT_FULL_TILE
            if (limit == Tile) process_tile(TileBound<true>{});
            else
#endif
                process_tile(TileBound<false>{});

        }
    }
    int row = ((part * q_blocks + qb) * heads + head) * block_q + tid / 64 * 32 + col;
    if (!paired) {
        maxima[row] = prev_max;
        sums[row] = prev_sum;
    }
    #pragma unroll
    for (int d = 0; d < 2; ++d) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            F4 x{output[d][4*j],output[d][4*j+1],output[d][4*j+2],output[d][4*j+3]};
            *reinterpret_cast<F4*>(partial + row * dim + d * 32 + 8 * j + paired * 4) = x;
        }
    }
}

extern "C" int paged_partition(
    const void* q, const void* kv, const void* pages, const void* meta,
    void* partial, void* maximum, void* sums, int parts, int part_pages,
    int stride_q, int stride_h, int q_block, int tile, int mode, void* stream
) {
    if (mode < 0 || mode > 5 || part_pages <= 0) return hipErrorInvalidValue;
    dim3 grid(heads, (queries + q_block - 1) / q_block, parts);
#define LAUNCH(Q,T,S,W) hipLaunchKernelGGL((transposed_attention<Q,T,S,W>), grid, dim3(64*W), 0, \
    static_cast<hipStream_t>(stream), static_cast<const u16*>(q), static_cast<const u16*>(kv), \
    static_cast<const int*>(pages), static_cast<const int*>(meta), static_cast<float*>(partial), \
    static_cast<float*>(maximum), static_cast<float*>(sums), part_pages, stride_q, stride_h, nullptr)
#define LAUNCH32(T,S,W) hipLaunchKernelGGL((transposed_attention32<T,S,W>), grid, dim3(64*W), 0, \
    static_cast<hipStream_t>(stream), static_cast<const u16*>(q), static_cast<const u16*>(kv), \
    static_cast<const int*>(pages), static_cast<const int*>(meta), static_cast<float*>(partial), \
    static_cast<float*>(maximum), static_cast<float*>(sums), part_pages, stride_q, stride_h, nullptr, nullptr)
#define PICK32(T,W) if (mode==3) {LAUNCH32(T,3,W);} else if (mode==4) {LAUNCH32(T,4,W);} else {LAUNCH32(T,5,W);}
    if (mode >= 3) {
        if (q_block == 64 && tile == 32) {PICK32(32,2)}
        else if (q_block == 64 && tile == 64) {PICK32(64,2)}
        else if (q_block == 128 && tile == 32) {PICK32(32,4)}
        else if (q_block == 128 && tile == 64) {PICK32(64,4)}
        else return hipErrorInvalidValue;
        return hipGetLastError();
    }
#undef PICK32
#undef LAUNCH32
#define PICK(Q,T,W) if (mode==0) {LAUNCH(Q,T,0,W);} else if (mode==1) {LAUNCH(Q,T,1,W);} else {LAUNCH(Q,T,2,W);}
    if (q_block==32 && tile==32) {PICK(16,32,2)}
    else if(q_block==64 && tile==32) {PICK(16,32,4)}
    else if(q_block==64 && tile==64) {PICK(16,64,4)}
    else if(q_block==128 && tile==32) {PICK(32,32,4)}
    else if(q_block==128 && tile==64) {PICK(32,64,4)}
    else return hipErrorInvalidValue;
#undef PICK
#undef LAUNCH
    return hipGetLastError();
}


extern "C" int paged_partition_packed_v(
    const void* q, const void* kv, const void* packed, const void* pages, const void* meta,
    void* partial, void* maximum, void* sums, int parts, int part_pages,
    int stride_q, int stride_h, int q_block, int tile, void* stream, const void* packed_keys
) {
    if (part_pages <= 0 || q_block <= 0) return hipErrorInvalidValue;
    dim3 grid(heads, (queries + q_block - 1) / q_block, parts);
#define LAUNCH_IMPL(T,W,M) hipLaunchKernelGGL((transposed_attention32<T,M,W>), grid, dim3(64*W), 0, \
    static_cast<hipStream_t>(stream), static_cast<const u16*>(q), static_cast<const u16*>(kv), \
    static_cast<const int*>(pages), static_cast<const int*>(meta), static_cast<float*>(partial), \
    static_cast<float*>(maximum), static_cast<float*>(sums), part_pages, stride_q, stride_h, \
    static_cast<const u16*>(packed), static_cast<const u16*>(packed_keys))
#define LAUNCH_PACKED(T,W) if (packed_keys) {LAUNCH_IMPL(T,W,7);} else {LAUNCH_IMPL(T,W,6);}
    if (q_block == 64 && tile == 32) {LAUNCH_PACKED(32,2);}
    else if (q_block == 64 && tile == 64) {LAUNCH_PACKED(64,2);}
    else if (q_block == 128 && tile == 32) {LAUNCH_PACKED(32,4);}
    else if (q_block == 128 && tile == 64) {LAUNCH_PACKED(64,4);}
    else return hipErrorInvalidValue;
#undef LAUNCH_PACKED
#undef LAUNCH_IMPL
    return hipGetLastError();
}

extern "C" int paged_partition_cooperative_v(
    const void* q, const void* kv, const void* packed, const void* pages, const void* meta,
    void* partial, void* maximum, void* sums, int parts, int part_pages,
    int stride_q, int stride_h, int q_block, int tile, void* stream, const void*
) {
    if (part_pages <= 0 || q_block <= 0) return hipErrorInvalidValue;
    dim3 grid(heads, (queries + q_block - 1) / q_block, parts);
#define LAUNCH_COOP(T,W) hipLaunchKernelGGL((transposed_attention32<T,8,W>), grid, dim3(64*W), 0, \
    static_cast<hipStream_t>(stream), static_cast<const u16*>(q), static_cast<const u16*>(kv), \
    static_cast<const int*>(pages), static_cast<const int*>(meta), static_cast<float*>(partial), \
    static_cast<float*>(maximum), static_cast<float*>(sums), part_pages, stride_q, stride_h, \
    static_cast<const u16*>(packed), nullptr)
    if (q_block == 64 && tile == 32) {LAUNCH_COOP(32,2);}
    else if (q_block == 64 && tile == 64) {LAUNCH_COOP(64,2);}
    else if (q_block == 128 && tile == 32) {LAUNCH_COOP(32,4);}
    else if (q_block == 128 && tile == 64) {LAUNCH_COOP(64,4);}
    else if (q_block == 256 && tile == 32) {LAUNCH_COOP(32,8);}
    else if (q_block == 256 && tile == 64) {LAUNCH_COOP(64,8);}
    else return hipErrorInvalidValue;
#undef LAUNCH_COOP
    return hipGetLastError();
}

extern "C" int paged_partition_cooperative_v16(
    const void* q, const void* kv, const void* packed, const void* pages, const void* meta,
    void* partial, void* maximum, void* sums, int parts, int part_pages,
    int stride_q, int stride_h, int q_block, int tile, void* stream, const void*
) {
    if (part_pages <= 0 || q_block <= 0) return hipErrorInvalidValue;
    dim3 grid(heads, (queries + q_block - 1) / q_block, parts);
#define LAUNCH_COOP16(Q,T,W) hipLaunchKernelGGL((transposed_attention<Q,T,9,W>),grid,dim3(64*W),0, \
    static_cast<hipStream_t>(stream), static_cast<const u16*>(q), static_cast<const u16*>(kv), \
    static_cast<const int*>(pages), static_cast<const int*>(meta), static_cast<float*>(partial), \
    static_cast<float*>(maximum), static_cast<float*>(sums), part_pages, stride_q, stride_h, \
    static_cast<const u16*>(packed))
    if (q_block == 64 && tile == 32) {LAUNCH_COOP16(16,32,4);}
    else if (q_block == 64 && tile == 64) {LAUNCH_COOP16(16,64,4);}
    else if (q_block == 128 && tile == 32) {LAUNCH_COOP16(32,32,4);}
    else if (q_block == 128 && tile == 64) {LAUNCH_COOP16(32,64,4);}
    else return hipErrorInvalidValue;
#undef LAUNCH_COOP16
    return hipGetLastError();
}
