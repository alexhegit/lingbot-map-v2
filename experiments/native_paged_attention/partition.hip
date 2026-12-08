#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>

using u16 = uint16_t;
using u32 = uint32_t;
using B4 = short __attribute__((ext_vector_type(4)));
using F4 = float __attribute__((ext_vector_type(4)));
using U4 = uint32_t __attribute__((ext_vector_type(4)));

constexpr int Q_COUNT = 581, HEADS = 16, D = 64, PAGE = 576;
constexpr int BANK = PAGE * HEADS * D;
constexpr float LOG2_SCALE = 0.18033688011112042f;

__device__ __forceinline__ B4 load4(const u16* ptr) {
    return *reinterpret_cast<const B4*>(ptr);
}

__device__ __forceinline__ u16 bf16(float value) {
    union {float f; u32 u;} bits{value};
    return (bits.u + 0x7fffU + ((bits.u >> 16) & 1)) >> 16;
}

__device__ __forceinline__ F4 mfma(B4 x, B4 y, F4 z) {
    return __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(x,y,z,0,0,0);
}

template <int Tile>
__device__ __forceinline__ void read_stage(
    const u16* bank, int offset, int rows, int tid, U4 (&next)[Tile/32][2]
) {
    #pragma unroll
    for (int i=0;i<Tile/32;++i) {
        int packed = tid+i*256;
        int row = packed / 8;
        int col = (packed % 8)*8;
        // Reads are independent of the current tile's MFMA and softmax.
        next[i][0] = row < rows ? *reinterpret_cast<const U4*>(bank+(offset+row)*D+col) : U4{};
        next[i][1] = row < rows ? *reinterpret_cast<const U4*>(bank+BANK+(offset+row)*D+col) : U4{};
    }
}

template <int Tile, bool Transposed>
__device__ __forceinline__ void store_stage(u16* stage, int tid, const U4 (&next)[Tile/32][2]) {
    #pragma unroll
    for (int i=0;i<Tile/32;++i) {
        int offset=(tid+i*256)*8;
        *reinterpret_cast<U4*>(stage+offset)=next[i][0];
        if constexpr(Transposed) {
            int row=offset/D;
            int channel=offset%D;
            #pragma unroll
            for(int j=0;j<8;++j) {
                const int c=channel+j;
                const u16 value=next[i][1][j/2] >> ((j%2)*16);
                stage[Tile*D+c*Tile+(row^((c&7)*4))]=value;
            }
        } else {
            *reinterpret_cast<U4*>(stage+Tile*D+offset)=next[i][1];
        }
    }
}

template <int QPerWave, int Tile, int Schedule>
__global__ __launch_bounds__((Schedule==3||Schedule==5)?512:256) void partition(
    const u16* query, const u16* pool, const int* pages, const int* meta,
    float* partial, float* max_out, float* sum_out,
    int physical_part_pages, int q_token, int q_head
) {
    constexpr bool Producer=Schedule==3 || Schedule==5;
    constexpr bool Transposed=Schedule>=4;
    constexpr bool Synchronous=Schedule==1 || Schedule==4;
    constexpr int BlockQ=4*QPerWave;
    constexpr int Qt=QPerWave/16;
    constexpr int Nt=Tile/16;
    constexpr int Rows=(Q_COUNT+BlockQ-1)/BlockQ;
    int head=blockIdx.x, qb=blockIdx.y, part=blockIdx.z;
    int count=meta[0], last=meta[1];
    int first=part*physical_part_pages;
    if(first>=count) return;
    bool consumer=!Producer || threadIdx.x<256;
    int tid=threadIdx.x%256, wave=tid/64, lane=tid%64, col=lane%16, group=lane/16;
    int qbase=qb*BlockQ+wave*QPerWave;

    __shared__ __align__(16) u16 probs[4][Qt][16][Tile];
    __shared__ __align__(16) u16 lds[Schedule ? ((Schedule == 2 || Producer) ? 2 : 1) * 2*Tile*D : 1];
    B4 q[Qt][4];
    F4 maxima[Qt], sums[Qt], accum[Qt][4];
    if(consumer) {
    #pragma unroll
    for(int r=0;r<Qt;++r) {
        maxima[r]=F4{-INFINITY,-INFINITY,-INFINITY,-INFINITY};
        sums[r]=F4{};
        #pragma unroll
        for(int d=0;d<4;++d) {
            int token=qbase+r*16+col;
            q[r][d]=token<Q_COUNT ?
                load4(query+token*q_token+head*q_head+d*16+group*4) : B4{};
            accum[r][d]=F4{};
        }
    }

    }
    int end=(first+physical_part_pages<count)?first+physical_part_pages:count;
    for(int page=first;page<end;++page) {
        auto bank=pool+static_cast<int64_t>(pages[page])*2*BANK+head*PAGE*D;
        int len=(page==count-1)?last:PAGE;
        int active=len<Tile?len:Tile;
        int ping=0;
        if constexpr(Schedule==2) {
            U4 initial[Tile/32][2];
            read_stage<Tile>(bank,0,active,tid,initial);
            store_stage<Tile,Transposed>(lds,tid,initial);
            __syncthreads();
        }
        if constexpr(Producer) {
            // Four producer waves stage tile zero while consumers prepare Q.
            if(!consumer) {
                U4 initial[Tile/32][2];
                read_stage<Tile>(bank,0,active,tid,initial);
                store_stage<Tile,Transposed>(lds,tid,initial);
            }
            __syncthreads();
        }
        for(int t=0;t<len;t+=Tile) {
            int limit=(len-t<Tile)?len-t:Tile;
            U4 ahead[Tile/32][2];
            bool prefetch=(t+Tile<len);
            if constexpr(Synchronous) {
                read_stage<Tile>(bank,t,limit,tid,ahead);
                store_stage<Tile,Transposed>(lds,tid,ahead);
                __syncthreads();
            }
            if constexpr(Schedule==2) {
                if(prefetch) {
                    const int next_rows=(len-t-Tile<Tile)?len-t-Tile:Tile;
                    read_stage<Tile>(bank,t+Tile,next_rows,tid,ahead);
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
            if constexpr(Producer) {
                // Only producer waves touch the alternate LDS tile during this iteration.
                if(!consumer && prefetch) {
                    int next_rows=(len-t-Tile<Tile)?len-t-Tile:Tile;
                    read_stage<Tile>(bank,t+Tile,next_rows,tid,ahead);
                    store_stage<Tile,Transposed>(lds+(ping^1)*2*Tile*D,tid,ahead);
                }
            }
            auto stage=lds+ping*2*Tile*D;
            if(consumer) {
            #pragma unroll
            for(int rt=0;rt<Qt;++rt) {
                F4 scores[Nt];
                F4 local_max=F4{-INFINITY,-INFINITY,-INFINITY,-INFINITY};
                #pragma unroll
                for(int ct=0;ct<Nt;++ct) {
                    F4 value{};
                    int key=ct*16+col;
                    #pragma unroll
                    for(int d=0;d<4;++d) {
                        B4 k;
                        if constexpr(Schedule) k=load4(stage+key*D+d*16+group*4);
                        else k=key<limit?load4(bank+(t+key)*D+d*16+group*4):B4{};
                        value=mfma(q[rt][d],k,value);
                    }
                    scores[ct]=key<limit?value*LOG2_SCALE:F4{-INFINITY,-INFINITY,-INFINITY,-INFINITY};
                    #pragma unroll
                    for(int i=0;i<4;++i) local_max[i]=fmaxf(local_max[i],scores[ct][i]);
                }

                F4 next_max{}, alpha{}, local_sum{};
                #pragma unroll
                for(int i=0;i<4;++i) {
                    float m=local_max[i];
                    #pragma unroll
                    for(int distance=8;distance>=1;distance>>=1) m=fmaxf(m,__shfl_xor(m,distance));
                    next_max[i]=fmaxf(maxima[rt][i],m);
                    alpha[i]=exp2f(maxima[rt][i]-next_max[i]);
                }
                #pragma unroll
                for(int ct=0;ct<Nt;++ct) {
                    #pragma unroll
                    for(int i=0;i<4;++i) {
                        float value=exp2f(scores[ct][i]-next_max[i]);
                        int logical=ct*16+col;
                        if constexpr(Transposed) logical^=((group*4+i)&7)*4;
                        probs[wave][rt][group*4+i][logical]=bf16(value);
                        local_sum[i]+=value;
                    }
                }
                __builtin_amdgcn_wave_barrier();

                #pragma unroll
                for(int i=0;i<4;++i) {
                    float sum=local_sum[i];
                    #pragma unroll
                    for(int distance=8;distance>=1;distance>>=1) sum+=__shfl_xor(sum,distance);
                    sums[rt][i]=sums[rt][i]*alpha[i]+sum;
                }
                maxima[rt]=next_max;
                B4 p_regs[Nt];
                #pragma unroll
                for(int ct=0;ct<Nt;++ct) {
                    int logical=ct*16+group*4;
                    if constexpr(Transposed) logical^=(col&7)*4;
                    p_regs[ct]=load4(&probs[wave][rt][col][logical]);
                }

                #pragma unroll
                for(int d=0;d<4;++d) {
                    F4 value=accum[rt][d]*alpha;
                    #pragma unroll
                    for(int ct=0;ct<Nt;++ct) {
                        B4 v{};
                        if constexpr(Transposed) {
                            const int c=d*16+col;
                            v=load4(stage+Tile*D+c*Tile+((ct*16+group*4)^((c&7)*4)));
                        } else {
                            #pragma unroll
                            for(int i=0;i<4;++i) {
                                int row=ct*16+group*4+i;
                                if constexpr(Schedule) v[i]=stage[Tile*D+row*D+d*16+col];
                                else if(row<limit) v[i]=bank[BANK+(t+row)*D+d*16+col];
                            }
                        }
                        value=mfma(p_regs[ct],v,value);
                    }
                    accum[rt][d]=value;
                }
                __builtin_amdgcn_wave_barrier();
            }
            }
            if constexpr(Producer) {
                __syncthreads();
                ping ^= 1;
            }
            if constexpr(Synchronous) __syncthreads();
            if constexpr(Schedule==2) {
                if(prefetch) {
                    ping ^= 1;
                    store_stage<Tile,Transposed>(lds+ping*2*Tile*D,tid,ahead);
                    __syncthreads();
                }
            }
        }
        if constexpr(Schedule==2) __syncthreads();
    }

    if(!consumer) return;
    int base=((part*Rows+qb)*HEADS+head)*BlockQ+wave*QPerWave;
    #pragma unroll
    for(int rt=0;rt<Qt;++rt) {
        #pragma unroll
        for(int i=0;i<4;++i) {
            int row=base+rt*16+group*4+i;
            if(col==0) {
                max_out[row]=maxima[rt][i];
                sum_out[row]=sums[rt][i];
            }
            #pragma unroll
            for(int d=0;d<4;++d) partial[row*D+d*16+col]=accum[rt][d][i];
        }
    }
}

extern "C" int paged_partition(const void* q,const void* kv,const void* pages,const void* meta,
    void* partial,void* maximum,void* sums,int parts,int part_pages,int stride_q,int stride_h,
    int q_block,int tile,int schedule,void* stream) {
    const dim3 grid(HEADS,(Q_COUNT+q_block-1)/q_block,parts);
    const dim3 threads(schedule==3||schedule==5?512:256);
#define DISPATCH(Q,T,S) hipLaunchKernelGGL((partition<Q,T,S>),grid,threads,0,static_cast<hipStream_t>(stream), \
    static_cast<const u16*>(q),static_cast<const u16*>(kv),static_cast<const int*>(pages),static_cast<const int*>(meta), \
    static_cast<float*>(partial),static_cast<float*>(maximum),static_cast<float*>(sums),part_pages,stride_q,stride_h)
#define PICK(Q,T) if(schedule==0){DISPATCH(Q,T,0);}else if(schedule==1){DISPATCH(Q,T,1);}else if(schedule==2){DISPATCH(Q,T,2);}else if(schedule==3){DISPATCH(Q,T,3);}else if(schedule==4){DISPATCH(Q,T,4);}else{DISPATCH(Q,T,5);}
    if(schedule<0 || schedule>5) return hipErrorInvalidValue;
    if(q_block==64&&tile==32){PICK(16,32)}
    else if(q_block==64&&tile==64){PICK(16,64)}
    else if(q_block==128&&tile==32){PICK(32,32)}
    else if(q_block==128&&tile==64){PICK(32,64)}
    else return hipErrorInvalidValue;
    return hipGetLastError();
#undef PICK
#undef DISPATCH
}
