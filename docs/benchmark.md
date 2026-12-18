# SonoEdge Benchmark Report

## 1. Objective

Evaluate FP32 versus FP16 TensorRT inference for YOLO11n on an NVIDIA GeForce GTX 1660 Ti.

The objective is to quantify the impact of reduced-precision inference on GPU execution latency, processing-pipeline latency, and TensorRT engine size.

## 2. Hardware and Software

| Component | Configuration |
|---|---|
| GPU | NVIDIA GeForce GTX 1660 Ti (6 GB) |
| GPU Compute Capability | 7.5 |
| CUDA Toolkit | 12.9 |
| TensorRT | 11.5.0.63 |
| OpenCV | 4.5.3 |
| Compiler | MSVC / Visual Studio 2022 |
| Model | YOLO11n |
| Input resolution | 640 × 640 |
| Batch size | 1 |

## 3. Benchmark Methodology

- 3 independent benchmark runs per precision.
- 10 warm-up iterations per run.
- 100 measured iterations per run.
- 300 measured iterations per precision.
- FP32 and FP16 runs alternated to reduce systematic run-order effects.
- The same input image and inference configuration were used.

The reported aggregate statistics are calculated from all 300 per-iteration CSV measurements for each precision.

## 4. Results

### 4.1 Latency

| Metric | FP32 | FP16 | Improvement |
|---|---:|---:|---:|
| TensorRT GPU execution (mean) | 4.58 ms | 3.48 ms | 24.0% lower |
| CUDA total (mean) | 7.08 ms | 5.46 ms | 22.9% lower |
| Processing pipeline (mean) | 13.39 ms | 10.61 ms | 20.8% lower |
| Processing pipeline (median) | 12.21 ms | 10.45 ms | 14.4% lower |
| Processing pipeline (P95) | 18.84 ms | 12.87 ms | 31.7% lower |

### 4.2 Variability

| Metric | FP32 | FP16 |
|---|---:|---:|
| Pipeline standard deviation | 5.06 ms | 1.29 ms |
| Pipeline coefficient of variation | 37.75% | 12.17% |

FP16 showed lower observed variability in these benchmark runs. This is an experimental observation and should not be interpreted as a guarantee of lower variance on other systems.

### 4.3 Engine Size

| Precision | Engine size |
|---|---:|
| FP32 | 168.26 MB |
| FP16 | 67.54 MB |
| Reduction | 59.9% |

## 5. Pipeline Definition

Processing-pipeline latency is calculated per iteration as:

`preprocess_ms + wall_ms + postprocess_ms`

It excludes image loading, image saving, and application startup.

CUDA total represents the measured host-to-device transfer, TensorRT GPU execution, and device-to-host transfer.

The reciprocal of mean pipeline latency is approximately 74.7 images/s for FP32 and 94.3 images/s for FP16. These are latency-derived single-stream equivalents, not measurements of concurrent multi-stream throughput.

## 6. Dataset and Model Limitations

The input is a B-mode ultrasound image. The YOLO11n weights used in this benchmark are pretrained on COCO, not on ultrasound data.

Zero detections on the ultrasound image are expected and do not indicate successful ultrasound-object recognition.

This benchmark evaluates inference deployment and runtime performance only. It does not establish medical diagnostic performance, clinical validity, or ultrasound-specific detection accuracy.

## 7. Reproducibility

Raw per-iteration measurements are stored in:

- `results/validation_fp32_run1.csv`
- `results/validation_fp32_run2.csv`
- `results/validation_fp32_run3.csv`
- `results/validation_fp16_run1.csv`
- `results/validation_fp16_run2.csv`
- `results/validation_fp16_run3.csv`

Each CSV contains 100 measured iterations.

The benchmark was conducted on a single GPU system. Results may vary with GPU clocks, thermals, background workload, driver versions, and software configuration.