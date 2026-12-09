// Stand-in for comm/internode/session.h in a -DMK120_NO_INTERNODE build: one node
// only (R == 1), no libibverbs / rdma-core. Covers what mkernel_sm120.cu and
// ep_ops.inc touch; anything that needs a second node throws.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

#include "comm/internode/d2h_fifo.cuh"

namespace internode {

struct SessionConfig {
    int rank = 0;
    int num_peers = 0;
    const char* const* peer_ips = nullptr;
    const int* peer_tcp_ports = nullptr;
    void* local_gpu_buf = nullptr;
    size_t local_gpu_buf_size = 0;
    void* external_recv_buf = nullptr;
    size_t recv_buf_size = 0;
    int num_tiles = 0;
    int fifo_capacity = 0;
    int device_id = 0;
    int max_inflight = 0;
    int num_qps = 0;
    int num_proxy_threads = 1;
    const char* nic_name = nullptr;
};

struct Session {
    D2HFifoDeviceBundle fifo_bundle{};
    int num_qps = 0;
};

inline Session* create_session(const SessionConfig&) {
    throw std::runtime_error("sm120: built with NO_INTERNODE=1, R == 2 is not available");
}
inline void destroy_session(Session*) {}
inline void prepare_epoch(Session*) {}
inline void commit_epoch(Session*, uint32_t) {}
inline uint32_t* get_arrival_device_ptr(const Session*) { return nullptr; }

}  // namespace internode
