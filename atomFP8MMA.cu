#include <iostream>
#include <cuda_runtime.h>
#include <cute/tensor.hpp>

// ==========================================
// 1. 修正：定义 Enum 显式赋值为 1
// ==========================================
namespace GMMA {
    // 【关键修正】PTX 要求 FP8 的 scale 必须是 1 或 -1 (不能是 0)
    enum class ScaleIn : int32_t { One = 1, NegOne = -1 }; 
    
    // ScaleOut 通常用于累加器的缩放 (0 或 1)
    enum class ScaleOut : int32_t { Zero = 0, One = 1 };
}

// 确保在 SM90a 架构下开启代码路径
#ifndef CUTE_ARCH_MMA_SM90A_ENABLED
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define CUTE_ARCH_MMA_SM90A_ENABLED
#endif
#endif

// ==========================================
// 2. 辅助函数：手动生成描述符 (保持不变)
// ==========================================
__device__ uint64_t make_smem_desc_custom(void const* ptr, uint32_t stride_bytes) {
    uint32_t smem_addr;
    asm("{ .reg .u64 u64addr; cvta.to.shared.u64 u64addr, %1; cvt.u32.u64 %0, u64addr; }" 
        : "=r"(smem_addr) : "l"(ptr));

    uint64_t desc = 0;
    desc |= ((uint64_t)(smem_addr >> 4) & 0x3FFF);
    desc |= (((uint64_t)(stride_bytes >> 4) & 0x3FFF) << 16);
    return desc;
}

// ==========================================
// 3. 你的 Cutlass 结构体 (无需修改逻辑，仅依赖上面的 Enum)
// ==========================================
template <
  GMMA::ScaleIn  scaleA = GMMA::ScaleIn::One,
  GMMA::ScaleIn  scaleB = GMMA::ScaleIn::One
>
struct MMA_64x8x32_F32E4M3E4M3_SS_TN
{
  using DRegisters = void;
  using ARegisters = uint64_t[1];
  using BRegisters = uint64_t[1];
  using CRegisters = float[4];

  __device__ static void
  fma(uint64_t const& desc_a,
      uint64_t const& desc_b,
      float         & d0, float         & d1, float         & d2, float         & d3,
      GMMA::ScaleOut const scale_D = GMMA::ScaleOut::One)
  {
#if defined(CUTE_ARCH_MMA_SM90A_ENABLED)
    asm volatile(
    "{\n"
      ".reg .pred p;\n"
      "setp.ne.b32 p, %6, 0;\n"
      "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 "
      "{%0,  %1,  %2,  %3},"
      " %4,"
      " %5,"
      " p,   %7,  %8;\n"
    "}\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      :  "l"(desc_a),
         "l"(desc_b),
         "r"(int32_t(scale_D)), 
         "n"(int32_t(scaleA)), // 这里现在会传入 1
         "n"(int32_t(scaleB))); // 这里现在会传入 1
#else
    printf("Error: ARCH < SM90a\n");
#endif
  }
};

// ==========================================
// 4. Kernel 函数
// ==========================================
__global__ void test_wgmma_kernel() {
    using namespace cute;

    extern __shared__ uint8_t smem[];
    
    // 初始化 Shared Memory
    if (threadIdx.x == 0) {
        for (int i = 0; i < 4096; ++i) smem[i] = 0; 
    }
    __syncthreads();

    uint8_t* ptrA = smem;
    uint8_t* ptrB = smem + (64 * 32); 

    // 生成描述符
    uint64_t desc_a = make_smem_desc_custom(ptrA, 32);
    uint64_t desc_b = make_smem_desc_custom(ptrB, 32);

    // 准备累加器
    float d0 = 0.0f; float d1 = 0.0f; float d2 = 0.0f; float d3 = 0.0f;

    // 调用接口
    MMA_64x8x32_F32E4M3E4M3_SS_TN<>::fma(desc_a, desc_b, d0, d1, d2, d3);

    // 【修正】Wait 指令必须加 .sync.aligned
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::); 

    // 打印
    if (threadIdx.x == 0) {
        printf("MMA Computation Finished.\n");
        printf("Result C[0..3]: %f, %f, %f, %f\n", d0, d1, d2, d3);
    }
}

int main() {
    test_wgmma_kernel<<<1, 32, 4096>>>();
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        std::cerr << "CUDA Error: " << cudaGetErrorString(err) << std::endl;
        return -1;
    }
    return 0;
}