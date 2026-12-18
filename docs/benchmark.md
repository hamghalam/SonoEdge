# Benchmark methodology and results

## Test configuration

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce GTX 1660 Ti, 6 GB |
| TensorRT | 11.5.0.63 |
| CUDA Toolkit | 12.9 |
| Engine precision | FP16 |
| Input | 1 × 3 × 640 × 640 |
| Warm-up | 10 iterations |
| Timed iterations | 100 |
| Execution | Serial calls; each inference synchronizes before return |

## Existing desktop benchmark

These values were measured before switching the input image to ultrasound. They are retained as historical baseline measurements and must not be represented as ultrasound-specific model performance.

| Metric | Mean | Median | P95 |
|---|---:|---:|---:|
| C++ inference wall-time | 7.563 ms | 6.595 ms | 11.017 ms |
| H2D | 1.258 ms | 1.158 ms | 1.782 ms |
| TensorRT GPU execution | 4.518 ms | 3.558 ms | 7.612 ms |
| D2H | 0.909 ms | 0.866 ms | 1.280 ms |
| CUDA total | 6.685 ms | 5.665 ms | 10.121 ms |

Mean serial inference wall-time corresponds to approximately 132.2 calls/s under this test setup. It is not an end-to-end ultrasound application frame rate.

## Interpretation notes

- `FPS = 1000 / mean latency` is a derived serial-call rate.
- CUDA event measurements are device-timeline measurements and are affected by the memory type and synchronization design.
- Preprocessing and postprocessing timings from a single image are not a repeated end-to-end benchmark.
- Re-run the benchmark with the public ultrasound sample and update this page only with measured values.
- Keep `trtexec` model-only benchmarks separate from C++ measurements that include transfers and host overhead.
