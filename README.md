# CUDA Benchmark Project (Rust + cudarc)

NVIDIA DGX A100 시스템에서 Rust를 이용한 CUDA 벤치마크 프로젝트

## 시스템 환경

| 항목 | 값 |
|------|-----|
| 플랫폼 | NVIDIA DGX A100 |
| GPU | 8x NVIDIA A100-SXM4-40GB |
| Compute Capability | 8.0 |
| CUDA Toolkit | 12.9.1 |
| CUDA Driver | 12.5 (NVIDIA 555.42.06) |
| OS | Ubuntu 20.04.6 LTS |
| Rust | Edition 2021 |

## CUDA 버전 호환성 문제

### 문제점
- CUDA Toolkit 12.9로 컴파일 시 PTX 8.8 생성
- NVIDIA Driver 555.42.06은 CUDA 12.5까지만 지원 (PTX 8.5)
- PTX 버전 불일치로 커널 로드 실패

### 해결책
```bash
# PTX 버전 다운그레이드 (8.8 → 8.5)
nvcc -ptx -arch=sm_80 kernel.cu -o kernel.ptx
sed 's/.version 8.8/.version 8.5/' kernel.ptx > kernel_compat.ptx
```

### DGX 시스템 드라이버 업그레이드 제한
- DGX 전용 apt 저장소가 우선순위 600으로 고정
- 일반 `apt install nvidia-driver-xxx` 명령으로 업그레이드 불가
- DGX OS ISO를 통한 전체 시스템 업그레이드 필요
- 참고: https://docs.nvidia.com/datacenter/nvsm/latest/pdf/nvsm-user-guide.pdf

## 프로젝트 구조

```
/raid/users/paul/CUDA/Test/
├── Cargo.toml              # Rust 프로젝트 설정
├── src/
│   └── main.rs             # TUI 벤치마크 애플리케이션
├── kernel.cu               # CUDA 커널 소스
├── kernel.ptx              # 컴파일된 PTX (8.8)
├── kernel_compat.ptx       # 호환 PTX (8.5)
└── README.md               # 이 문서
```

## 의존성

```toml
[dependencies]
cudarc = { version = "0.18", features = ["cuda-12050", "nvrtc", "cublas"] }
ratatui = "0.29"
crossterm = "0.28"
```

## CUDA 커널 구현

### 1. Vector Addition
```cuda
extern "C" __global__ void vector_add(float* a, float* b, float* c, int n)
```
- 기본 벡터 덧셈 커널
- 검증용 테스트

### 2. Matrix Multiplication - Naive
```cuda
extern "C" __global__ void matrix_mul(float* a, float* b, float* c, int n)
```
- Global memory 직접 접근
- 기준선 성능 측정용

### 3. Matrix Multiplication - Shared Memory Tiling
```cuda
extern "C" __global__ void matrix_mul_shared(float* a, float* b, float* c, int n)
```
- 32x32 타일 사용
- Shared memory로 메모리 접근 최적화

### 4. Matrix Multiplication - Shared Memory V2
```cuda
extern "C" __global__ void matrix_mul_shared_v2(float* __restrict__ a, ...)
```
- Bank conflict 방지를 위한 패딩 (+1)
- FMA (Fused Multiply-Add) 사용: `fmaf()`
- `__restrict__` 포인터 최적화

### 5. Tensor Core WMMA (FP16)
```cuda
extern "C" __global__ void matrix_mul_wmma_simple(
    const half* __restrict__ a,
    const half* __restrict__ b,
    float* __restrict__ c,
    int M, int N, int K)
```
- NVIDIA Tensor Core 활용
- WMMA (Warp Matrix Multiply Accumulate) API
- FP16 입력, FP32 누적
- 16x16x16 타일 단위 연산

### 6. FP32 ↔ FP16 변환
```cuda
extern "C" __global__ void convert_fp32_to_fp16(const float* input, half* output, int n)
extern "C" __global__ void convert_fp16_to_fp32(const half* input, float* output, int n)
```

## 벤치마크 결과

### Matrix Multiplication (2048x2048)

| 커널 | Time (ms) | GFLOPS | Speedup | cuBLAS 대비 |
|------|-----------|--------|---------|-------------|
| Naive (Global Memory) | 6.95 | 2,471 | 1.00x | 14.1% |
| Shared Memory Tiling | 4.11 | 4,181 | 1.69x | 23.8% |
| Shared Mem + FMA | 4.11 | 4,179 | 1.69x | 23.8% |
| **Tensor Core WMMA (FP16)** | **1.07** | **16,114** | **6.52x** | **91.7%** |
| cuBLAS SGEMM | 0.98 | 17,573 | 7.11x | 100% |

### 최적화 효과
- Shared Memory: Naive 대비 **1.7배** 향상
- Tensor Core: Naive 대비 **6.5배** 향상
- Tensor Core는 cuBLAS의 **91.7%** 성능 달성

## TUI 애플리케이션

### 실행
```bash
cargo build --release
./target/release/cuda_test
```

### 기능
| 탭 | 내용 |
|---|------|
| [1] System Info | CUDA 버전 정보 (Driver, Runtime, Toolkit, cuBLAS, PTX, cudarc) |
| [2] GPU Devices | 모든 GPU 디바이스 상세 정보 테이블 |
| [3] Benchmarks | Matrix Multiplication 벤치마크 결과 |

### 조작법
| 키 | 동작 |
|----|------|
| `1`, `2`, `3` | 탭 전환 |
| `←`, `→` | 탭 이동 |
| `R` | 벤치마크 실행 |
| `Q`, `Esc` | 종료 |

## 빌드 방법

### 1. PTX 컴파일
```bash
# CUDA 커널 컴파일
/usr/local/cuda/bin/nvcc -ptx -arch=sm_80 kernel.cu -o kernel.ptx

# PTX 버전 다운그레이드 (Driver 호환성)
sed 's/.version 8.8/.version 8.5/' kernel.ptx > kernel_compat.ptx
```

### 2. Rust 빌드
```bash
cargo build --release
```

### 3. 실행
```bash
./target/release/cuda_test
```

## 주요 기술 스택

### cudarc (Rust CUDA 바인딩)
- Version: 0.18
- Features: `cuda-12050`, `nvrtc`, `cublas`
- API: `CudaContext`, `CudaSlice`, `LaunchConfig`, `PushKernelArg`

### CUDA 최적화 기법
1. **Shared Memory Tiling**: Global memory 접근 감소
2. **Bank Conflict Avoidance**: 패딩으로 bank conflict 방지
3. **FMA Instructions**: `fmaf()` 사용으로 연산 융합
4. **Tensor Core WMMA**: 하드웨어 가속 행렬 연산
5. **Memory Coalescing**: 연속 메모리 접근 패턴

### ratatui (TUI 프레임워크)
- Version: 0.29
- crossterm backend 사용
- 탭 기반 UI 구성

## 참고 자료

- [cudarc Documentation](https://docs.rs/cudarc)
- [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [WMMA API](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#wmma)
- [cuBLAS Documentation](https://docs.nvidia.com/cuda/cublas/)
- [ratatui Documentation](https://docs.rs/ratatui)
- [NVSM User Guide](https://docs.nvidia.com/datacenter/nvsm/latest/pdf/nvsm-user-guide.pdf)

## 라이선스

이 프로젝트는 학습 및 벤치마크 목적으로 작성되었습니다.
