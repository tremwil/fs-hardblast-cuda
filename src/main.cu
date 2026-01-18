#include <cstdint>
#include <cstring>

#include <array>
#include <iostream>
#include <chrono>
#include <span>

#include <cuda/atomic>
#include <cuda_runtime.h>

#include "helper_cuda.h"

#define RELEASE_ASSERT(expr)                              \
  if (!(expr)) {                                          \
    std::cerr << "Assertion failed: " #expr << std::endl; \
    abort();                                              \
  }

using hash_t = uint32_t;

constexpr const hash_t FNV_PRIME = 37;

constexpr const uint8_t PREFIX[] = "/other/";
const uint8_t SUFFIX[] = ".dcx";

constexpr const uint8_t ALPHABET_CPU[] = ".0123456789_abcdefghijklmnopqrstuvwxyz";
__constant__ const uint8_t ALPHABET_GPU[] = ".0123456789_abcdefghijklmnopqrstuvwxyz";
constexpr const size_t ALPHABET_SIZE = sizeof(ALPHABET_CPU) - 1;

constexpr const size_t CPU_LEN = 4; // will generate ALPHABET_SIZE**CPU_LEN hashes to be fed to the gpu
constexpr const size_t GPU_LEN = 3; // max search depth (len - 1) on each gpu thread
constexpr const size_t TOTAL_LEN = CPU_LEN + GPU_LEN + 1; // total search space length

constexpr const hash_t TARGET = 0xd7255946;

bool __host__ __device__ in_alphabet(hash_t solution) {
    if (solution > 'z') return false;
    if (solution < '.') return false;
    if (solution >= 'a') return true;
    if (solution > '_') return false;
    if (solution == '_') return true;
    if (solution > '9') return false;
    return solution != '/'; // only char between . and 0
}

hash_t fnv_hash(const uint8_t* data) {
    hash_t hash = 0;
    for (uint8_t c = *data; c != 0; c = *(++data)) hash = (hash * FNV_PRIME) + c;
    return hash;
}

std::array<uint8_t, CPU_LEN+1> cpu_string_from_index(size_t index) {
    std::array<uint8_t, CPU_LEN+1> arr;

    for (size_t i = 0; i < CPU_LEN; i++) {
        arr[i] = ALPHABET_CPU[index % ALPHABET_SIZE];
        index /= ALPHABET_SIZE;
    }

    return arr;
}

struct PrecomputedSuffix {
    hash_t hash;
    hash_t mult;
    hash_t shift;

    PrecomputedSuffix(const uint8_t* suffix, hash_t target_hash) {
        // 32/64-bit modular inverse using 3/4 Newton-Raphson iterations :)
        // From https://arxiv.org/abs/2204.04342
        auto minv = [](hash_t a) -> hash_t {
            RELEASE_ASSERT(a % 2 == 1);

            hash_t x = (3 * a) ^ 2;
            hash_t y = 1 - a * x;

            x = x * (1 + y);
            y *= y;
            x = x * (1 + y);
            y *= y;

            if constexpr (sizeof(hash_t) > 4) {
                x = x * (1 + y);
                y *= y;
            }

            return x * (1 + y);
        };

        mult = 1;
        for (size_t i = 0; suffix[i]; i++) mult *= FNV_PRIME;

        hash = fnv_hash(suffix);
        shift = (target_hash - hash) * minv(mult);
    }
};

#pragma pack(1)

struct Collision {
    uint32_t thread_index;
    uint8_t gpu_part[0];

    uint32_t size() {
        return sizeof(Collision) + strlen((const char*)gpu_part) + 1;
    }

    // unaligned memory accesses are UB in PTX, so do the write byte-wise
    void __device__ write_thread_index(uint32_t tindex) {
        auto desired_tindex_array = (std::array<uint8_t, 4>*)&tindex;
        auto this_tindex_array = (std::array<uint8_t, 4>*)&this->thread_index;
        *this_tindex_array = *desired_tindex_array;
    }

    static uint32_t __host__ __device__ size_for_depth(int32_t depth) {
        // +1 as 0 depth = 1 char, +1 for solved char and +1 for nul terminator
        return sizeof(Collision) + depth + 3;
    }
};

#pragma pop(pack)

__global__ void find_collisions_gpu(
    std::span<hash_t> prefix_hashes,
    std::span<uint8_t> results,
    uint32_t& results_size_out,
    hash_t suffix_shift
) {
    static_assert(GPU_LEN > 0, "GPU_LEN must be at least 1");

    uint32_t w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= prefix_hashes.size()) {
        return;
    }

    const hash_t prefix_hash = prefix_hashes[w];
    hash_t base_hashes[GPU_LEN] { prefix_hash * FNV_PRIME };
    uint8_t char_indices[GPU_LEN];
    int32_t depth = 0;

    for (size_t i = 0; i < GPU_LEN; i++)
        char_indices[i] = UINT8_MAX;

    while (depth >= 0) {
        uint8_t i = ++char_indices[depth];
        if (i >= ALPHABET_SIZE) {
            char_indices[depth--] = UINT8_MAX;
            continue;
        }
        
        hash_t base_hash = (base_hashes[depth] + ALPHABET_GPU[i]) * FNV_PRIME;
        hash_t solution = suffix_shift - base_hash;
        if (in_alphabet(solution)) {
            cuda::atomic_ref<uint32_t, cuda::thread_scope_device> atomic_rsize(results_size_out);
            uint32_t csize = Collision::size_for_depth(depth); 

            uint32_t offset = atomic_rsize.fetch_add(csize, cuda::memory_order_relaxed);
            if (offset + csize < results.size()) {
                // write result and null-terminate it
                Collision* c = (Collision*)(results.data() + offset);
                c->write_thread_index(w);
                for (int32_t j = 0; j <= depth; j++) {
                    c->gpu_part[j] = ALPHABET_GPU[char_indices[j]];
                }
                c->gpu_part[depth+1] = (uint8_t)solution;
                c->gpu_part[depth+2] = 0;
            }
        }

        if (depth < GPU_LEN - 1) {
            base_hashes[++depth] = base_hash; 
        }
    }
}

int main(int argc, const char** argv) {
    int dev = findCudaDevice(argc, argv);

    uint64_t num_threads = 1;
    for (uint64_t i = 0; i < CPU_LEN; i++) num_threads *= ALPHABET_SIZE;
    RELEASE_ASSERT(num_threads <= UINT32_MAX);

    int min_grid_size;
    int block_size;
    checkCudaErrors(cudaOccupancyMaxPotentialBlockSize(&min_grid_size, &block_size, find_collisions_gpu));

    int grid_size = (num_threads + block_size - 1) / block_size;

    printf("min effective grid size: %d\n", min_grid_size);
    printf("actual grid size: %d\n", grid_size);
    printf("block size: %d\n", block_size);

    printf("\nsearching for collisions from %zu to %zu characters\n", CPU_LEN + 1, TOTAL_LEN);
    printf("computing GPU inputs...\n");

    hash_t* prefix_hashes_ptr = nullptr;
    uint8_t* results_ptr = nullptr;

    // the expected number of collisions is the search space divided by the hash size
    // compute this as a double, round and add a safety margin
    size_t expected_results = pow((double)ALPHABET_SIZE, TOTAL_LEN) / pow((double)2, 8*sizeof(hash_t));
    size_t results_buf_size = Collision::size_for_depth(GPU_LEN - 1) * ((size_t)(1.5 * expected_results) + 1000);

    checkCudaErrors(cudaMallocManaged(&prefix_hashes_ptr, sizeof(hash_t) * num_threads));
    checkCudaErrors(cudaMallocManaged(&results_ptr, results_buf_size));

    auto pre_compute_time = std::chrono::steady_clock::now();

    uint32_t& results_size = *(uint32_t*)results_ptr;
    results_size = 0;

    std::span<hash_t> prefix_hashes { prefix_hashes_ptr, num_threads };
    std::span<uint8_t> results { results_ptr + 4, results_buf_size };

    hash_t prefix_hash = fnv_hash(PREFIX);
    for (size_t p = 0; p < num_threads; p++) {
        hash_t hash = prefix_hash;

        size_t ext_prefix = p;
        for (size_t i = 0; i < CPU_LEN; i++) {
            hash = hash * FNV_PRIME + ALPHABET_CPU[ext_prefix % ALPHABET_SIZE];
            ext_prefix /= ALPHABET_SIZE;
        }

        prefix_hashes[p] = hash;
    }
    
    PrecomputedSuffix suffix(SUFFIX, TARGET);

    std::chrono::duration<double> cpu_compute_time = std::chrono::steady_clock::now() - pre_compute_time;

    printf("launching GPU kernel...\n");
    find_collisions_gpu<<<num_threads, block_size>>>(prefix_hashes, results, results_size, suffix.shift);
    cudaDeviceSynchronize();

    std::chrono::duration<double> compute_time = std::chrono::steady_clock::now() - pre_compute_time;

    printf("collecting collisions...\n\n");
    size_t total_collisions = 0;

    uint32_t offset = 0;
    uint8_t collision_str[sizeof(PREFIX) + sizeof(SUFFIX) + TOTAL_LEN];

    while (offset < results_size) {
        Collision* collision = (Collision*)(results.data() + offset);

        auto cpu = cpu_string_from_index(collision->thread_index);
        sprintf((char*)collision_str, "%s%s%s%s", PREFIX, cpu.begin(), collision->gpu_part, SUFFIX);
        printf("%s\n", collision_str);    

        hash_t actual_hash = fnv_hash(collision_str);
        RELEASE_ASSERT(actual_hash == TARGET);
        
        offset += collision->size();
        total_collisions++;
    }

    printf("\nfound %lu collisions in %.3fs (%.3fs on cpu)\n", total_collisions, compute_time.count(), cpu_compute_time.count());
    cudaFree(&prefix_hashes_ptr);
    cudaFree(&results_ptr);
}