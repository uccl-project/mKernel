#pragma once
/**
 * @file sync.cuh
 * @brief Flag / barrier / vector helpers for the SM120 PCIe path.
 *
 * Intra-node assumptions (RTX PRO 6000D nodes, no NVLink / NVSwitch):
 *   - no multimem / multicast objects (cuMulticastCreate needs NVLS),
 *   - peer memory reachable through CUDA IPC + PCIe P2P,
 *   - NO peer atomics: cudaDevP2PAttrNativeAtomicSupported is 0 on PCIe, so
 *     the Hopper path's tma::store_add_async / red.global into peer memory is
 *     replaced by "write a private slot on the peer, then a flag".
 *
 * Every cross-GPU handoff is:  plain stores -> fence.sc.sys -> bar.sync ->
 * one st.release.sys of the epoch value. Readers spin with ld.acquire.sys and
 * then read the payload with ld.global.cg / cp.async.cg (L1 bypass).
 *
 * Flags are monotonic epochs, never reset: a wait succeeds when
 * (int32)(flag - epoch) >= 0, so stale values from earlier launches are
 * harmless and no host-side memset can race with in-flight peer writes.
 */

#include <cuda_bf16.h>
#include <cstdint>

namespace mk120 {

constexpr int MAX_LOCAL = 8;

// Big broadcast blocks (A row tiles, K/V chunks) move as slices, so the copy is
// spread over many CTAs and receivers can forward them piece by piece.
constexpr size_t SLICE_BYTES = 64 * 1024;

__device__ __forceinline__ void st_release_sys(uint32_t* p, uint32_t v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint32_t ld_acquire_sys(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void st_release_gpu(uint32_t* p, uint32_t v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint32_t ld_acquire_gpu(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ bool epoch_reached(uint32_t v, uint32_t epoch) {
    return (int32_t)(v - epoch) >= 0;
}

// A schedule bug or a dead peer must end in an error, not in CTAs spinning on
// shared cards forever: a wait longer than MK120_WAIT_TIMEOUT_S traps (0 = off).
#ifndef MK120_WAIT_TIMEOUT_S
#define MK120_WAIT_TIMEOUT_S 60
#endif
__device__ __forceinline__ uint64_t global_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
__device__ __forceinline__ void wait_watchdog(uint64_t& t0, uint32_t& spins) {
#if MK120_WAIT_TIMEOUT_S > 0
    if ((++spins & 1023u) != 0) return;  // read the timer rarely
    const uint64_t now = global_ns();
    if (t0 == 0) t0 = now;
    else if (now - t0 > (uint64_t)MK120_WAIT_TIMEOUT_S * 1000000000ull) __trap();
#endif
}
__device__ __forceinline__ void wait_sys(const uint32_t* p, uint32_t epoch) {
    uint64_t t0 = 0;
    uint32_t spins = 0;
    while (!epoch_reached(ld_acquire_sys(p), epoch)) {
        __nanosleep(64);
        wait_watchdog(t0, spins);
    }
}
__device__ __forceinline__ void wait_gpu(const uint32_t* p, uint32_t epoch) {
    uint64_t t0 = 0;
    uint32_t spins = 0;
    while (!epoch_reached(ld_acquire_gpu(p), epoch)) {
        __nanosleep(32);
        wait_watchdog(t0, spins);
    }
}

/** L1-bypassing 16 B load (payload written by a peer GPU or the NIC). */
__device__ __forceinline__ int4 ld_cg16(const void* p) {
    int4 v;
    asm volatile("ld.global.cg.v4.s32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ void acc8_add(float (&acc)[8], const int4& v) {
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(h[i]);
        acc[2 * i] += f.x;
        acc[2 * i + 1] += f.y;
    }
}
__device__ __forceinline__ int4 acc8_pack(const float (&acc)[8]) {
    int4 out;
    __nv_bfloat162* h = reinterpret_cast<__nv_bfloat162*>(&out);
#pragma unroll
    for (int i = 0; i < 4; ++i) h[i] = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
    return out;
}

/**
 * Publish: every thread of the CTA has finished its payload stores. All
 * threads fence at system scope, the CTA syncs, then thread 0 releases the
 * flag(s). Caller passes up to MAX_LOCAL flag pointers (nullptr = skip).
 */
__device__ __forceinline__ void cta_publish(uint32_t* const* flags, int nflags, uint32_t epoch) {
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x < nflags && flags[threadIdx.x] != nullptr) {
        st_release_sys(flags[threadIdx.x], epoch);
    }
    __syncthreads();
}

// ---------------------------------------------------------------------------
// Arena control block (first 4 KB of every per-GPU IPC arena)
// ---------------------------------------------------------------------------
constexpr int CTRL_BYTES = 4096;
constexpr int CTRL_BAR_OFF = 0;      // MAX_LOCAL x 128 B, written by peers
constexpr int CTRL_GO_OFF = 1024;    // local "barrier passed" word
constexpr int CTRL_RAIL_OFF = 1536;  // written by my direct-rail peer
constexpr int CTRL_CNT_OFF = 2048;   // scratch counters (local atomics only)

__device__ __forceinline__ uint32_t* ctrl_bar(uint8_t* arena, int src) {
    return reinterpret_cast<uint32_t*>(arena + CTRL_BAR_OFF + src * 128);
}
__device__ __forceinline__ uint32_t* ctrl_go(uint8_t* arena) {
    return reinterpret_cast<uint32_t*>(arena + CTRL_GO_OFF);
}

struct IntraView {
    int L;       // GPUs per node taking part (<= MAX_LOCAL)
    int g;       // my local index
    int R;       // number of nodes
    int n;       // my node index
    uint8_t* arena[MAX_LOCAL];  // arena[p] = peer p's arena mapped here; arena[g] is mine
    uint8_t* rail;              // direct rail: the rail peer's arena mapped here, else nullptr
};

__device__ __forceinline__ uint32_t* ctrl_rail(uint8_t* arena) {
    return reinterpret_cast<uint32_t*>(arena + CTRL_RAIL_OFF);
}

/**
 * Intra-node start barrier. Guarantees every local peer (and a direct-rail
 * peer) has *started* this epoch's kernel, i.e. finished the previous one,
 * before anybody overwrites shared slots. CTA 0 talks to the peers; the other
 * CTAs wait on a local word.
 */
__device__ __forceinline__ void intra_start_barrier(const IntraView& iv, uint32_t epoch) {
    uint8_t* mine = iv.arena[iv.g];
    if (blockIdx.x == 0) {
        if (threadIdx.x < iv.L) st_release_sys(ctrl_bar(iv.arena[threadIdx.x], iv.g), epoch);
        if (iv.rail != nullptr && threadIdx.x == iv.L) st_release_sys(ctrl_rail(iv.rail), epoch);
        if (threadIdx.x < iv.L) wait_sys(ctrl_bar(mine, threadIdx.x), epoch);
        if (iv.rail != nullptr && threadIdx.x == iv.L) wait_sys(ctrl_rail(mine), epoch);
        __syncthreads();
        if (threadIdx.x == 0) st_release_gpu(ctrl_go(mine), epoch);
    } else {
        if (threadIdx.x == 0) wait_gpu(ctrl_go(mine), epoch);
    }
    __syncthreads();
}

}  // namespace mk120
