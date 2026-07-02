# CUDA-Dynamic-Graph-Source-Propagation
Dynamic directed graph generation and source propagation using C and CUDA, with sequential and progressively optimized parallel implementations.

University project developed to study the advantages and limitations of CUDA parallelization applied to the dynamic generation of a directed graph and to the computation of the source nodes associated with each generated node.

The project includes one sequential implementation in C, three progressively optimized CUDA implementations, execution-time measurements, graphical comparisons, and debug output for validating the generated graph.

## Project overview

The program dynamically generates a directed acyclic graph.

At each iteration:

1. a new node is generated;
2. a random subset of predecessors is selected among the already visited nodes;
3. with a small probability, the new node has no predecessors and becomes a new source;
4. the set of sources associated with the new node is computed as the union of the source sets of all its predecessors;
5. duplicate sources are removed.

Since each new node can only select predecessors among already visited nodes, all edges point from an older node to a newer node. This guarantees that the generated graph is acyclic.

## Implementations

### Sequential version

The sequential version is implemented in C and runs entirely on the CPU. For every predecessor, the algorithm scans its source list and inserts each value into the source list of the new node, checking whether it is already present.

### CUDA Base

The first CUDA implementation is a naive parallel version. At every iteration, the CPU collects predecessor sources, builds a compact temporary array, allocates GPU memory, transfers the data to VRAM, initializes a presence vector, launches the kernel, copies the result back, and releases GPU memory.

### CUDA Update

The second CUDA version reduces repeated memory-management costs. CUDA buffers are allocated only once, GPU memory is reused across iterations, a progressive mark avoids resetting the presence vector, `atomicExch` prevents duplicates, `atomicAdd` assigns unique output positions, and only the final compact source vector is copied back to the CPU.

### CUDA Definitive

The definitive version keeps the complete matrix of node source vectors resident in GPU memory. The kernel directly accesses predecessor sources from VRAM, so the CPU no longer builds or transfers a temporary predecessor-source array at every iteration. Only the source vector of the newly generated node is copied back to RAM. When a new source is generated, the corresponding GPU entry is updated through a dedicated CUDA function.

## CUDA duplicate removal

Each thread processes one source value and performs:

```cpp
int previous = atomicExch(&presence[source], currentMark);
```

If the previous value differs from the current mark, the source has not yet been inserted during the current iteration. The thread then obtains a unique output position through:

```cpp
int position = atomicAdd(&output->count, 1);
```

This guarantees duplicate removal even when multiple CUDA threads process the same source concurrently.

## Project structure

```text
CUDA-Dynamic-Graph-Source-Propagation/
├── config.h
├── Makefile
├── nextSeq.c
├── mainparallel.cu
├── nextPar.cu
├── mainparallelUpdate.cu
├── nextParUpdate.cu
├── mainparallelDefinitivo.cu
├── nextParDefinitivo.cu
├── tempistiche/
├── versioni precedenti/
└── bin/
```

## Requirements

- GCC
- NVIDIA CUDA Toolkit
- `nvcc`
- NVIDIA CUDA-compatible GPU
- GNU Make or MinGW Make on Windows

## Compilation and execution

Compile all versions:

```bash
make
```

Run the individual implementations:

```bash
make run-seq
make run-base
make run-update
make run-definitivo
```

On Windows with MinGW, replace `make` with `mingw32-make`.

Clean and rebuild:

```bash
make clean
make rebuild
```

## Performance results

| Version | Median execution time |
|---|---:|
| Sequential | 10,500 ns |
| CUDA Base | 660,700 ns |
| CUDA Update | 109,100 ns |
| CUDA Definitive | 71,900 ns |

The definitive CUDA version reduces execution time by approximately 89% compared with CUDA Base and 34% compared with CUDA Update. However, the sequential version remains faster.

## Performance analysis

The workload performed during each iteration is relatively small. The GPU must still pay the cost of kernel launch, CPU-GPU synchronization, atomic operations, and transferring the result from VRAM to RAM.

Even in the definitive implementation, the source vector of the new node must be copied back to the CPU after each iteration. The computational granularity is therefore too small to compensate for CUDA overhead.

The CUDA approach would become more advantageous with larger source vectors, more predecessors, batched node processing, fewer synchronizations, and larger workloads per kernel launch.

## Technical environment

Tests were executed locally on:

- Intel Core i7-9700K
- 16 GB DDR4 RAM
- NVIDIA GeForce RTX 2080
- 8 GB GDDR6 VRAM
- 2,944 CUDA cores
- 46 Streaming Multiprocessors
- CUDA Compute Capability 7.5

The CUDA kernels use blocks of 256 threads, while the number of blocks is calculated dynamically according to the number of predecessor sources to process.

## Conclusions

The project demonstrates that GPU parallelization is not automatically faster than sequential execution. The optimized CUDA versions significantly reduce repeated allocations, memory initializations, and CPU-GPU transfers, but the workload per iteration remains too small to fully exploit the GPU.

The experiment confirms that CUDA is most effective when the parallel workload is large enough to amortize kernel-launch, synchronization, and memory-transfer costs.

## Educational purpose

This project was developed for educational purposes as part of a university course on parallel programming. Its main goals are to analyze GPU memory management, thread-level parallelism, atomic operations, CPU-GPU communication, performance measurement, optimization strategies, and the limits of parallel execution.

## Author

Marco Catanzaro
