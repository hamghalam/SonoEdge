# SonoEdge

### C++ Edge AI Inference Optimization with TensorRT

SonoEdge is a C++ inference deployment and optimization project focused on accelerating neural-network inference using NVIDIA TensorRT, CUDA, and OpenCV.

The project evaluates FP32 vs FP16 inference on an NVIDIA GeForce GTX 1660 Ti (6 GB), measuring GPU execution latency, end-to-end processing-pipeline latency, and serialized TensorRT engine size.

## FP32 vs FP16 Benchmark Results

**Hardware:** NVIDIA GeForce GTX 1660 Ti (6 GB)  
**Inference runtime:** TensorRT 11.5.0.63  
**Input:** 640 × 640, batch size 1

| Metric | FP32 | FP16 | Improvement |
|---|---:|---:|---:|
| TensorRT GPU execution (mean) | 4.58 ms | 3.48 ms | **24.0% lower** |
| CUDA total (mean) | 7.08 ms | 5.46 ms | **22.9% lower** |
| Pipeline latency (mean) | 13.39 ms | 10.61 ms | **20.8% lower** |
| Pipeline latency (median) | 12.21 ms | 10.45 ms | **14.4% lower** |
| Pipeline latency (P95) | 18.84 ms | 12.87 ms | **31.7% lower** |
| Serialized TensorRT engine size | 168.26 MB | 67.54 MB | **59.9% smaller** |

### Benchmark Methodology

- 3 independent runs per precision.
- 10 warm-up iterations per run.
- 100 measured iterations per run.
- 300 measured iterations per precision.
- FP32 and FP16 runs alternated.
- Batch size: 1.
- Input tensor: 1 × 3 × 640 × 640.
- Same input image, model architecture, and inference configuration.

Pipeline latency is calculated as:

`preprocess_ms + wall_ms + postprocess_ms`

It includes preprocessing, inference wall time, and postprocessing. Image loading, image saving, and application startup are excluded.

These are serial per-image latency measurements, not concurrent multi-stream throughput measurements.

See the [Detailed Benchmark Report](docs/benchmark.md) and raw CSV measurements in [`results/`](results/).

## Current Implementation

- C++ inference using NVIDIA TensorRT.
- ONNX-to-TensorRT deployment workflow.
- FP32 and FP16 engine execution.
- CUDA stream-based inference and CUDA event timing.
- OpenCV image loading, preprocessing, and visualization.
- YOLO11n detection postprocessing and Non-Maximum Suppression (NMS).
- Configurable command-line interface.
- Repeated inference benchmarking with CSV export.
- Mean, median, P95 latency, and variability analysis.

## Technology Stack

| Component | Configuration |
|---|---|
| Language | C++ |
| GPU | NVIDIA GeForce GTX 1660 Ti (6 GB) |
| GPU Compute Capability | 7.5 |
| Inference Runtime | TensorRT 11.5.0.63 |
| CUDA Toolkit | 12.9 |
| Computer Vision | OpenCV 4.5.3 |
| Compiler | MSVC 19.44 / Visual Studio 2022 |
| Model | YOLO11n |
| Input Resolution | 640 × 640 |
| Batch Size | 1 |

## Build

Development environment: Windows, Visual Studio 2022, CMake, CUDA Toolkit, TensorRT, and OpenCV.

```powershell
cmake -S . -B build-opencv
cmake --build build-opencv --config Release
```

## Run

Run from the repository root:

```powershell
.\build-opencv\Release\sonoedge.exe `
  --input data/test.jpg `
  --engine models/yolo11n_fp16.engine `
  --output results/output.jpg `
  --csv results/benchmark.csv
```

Use `--help` to display the available command-line options.

Model weights, TensorRT engines, and dataset files are not committed to this repository.

## Ultrasound Sample Data

The initial public sample is a B-mode muscle ultrasound image from:

Seynnes, O.; Cronin, N. (2019). *Data for: Simple Muscle Architecture Analysis (SMA): an ImageJ macro tool to automate measurements in B-mode ultrasound scans*. Mendeley Data, Version 2.

[Dataset DOI: 10.17632/dpmf9bz8pt.2](https://doi.org/10.17632/dpmf9bz8pt.2)

Dataset license: CC BY 4.0. Cite the dataset and retain attribution when redistributing any sample image.

Download the dataset from the [official Mendeley Data page](https://data.mendeley.com/datasets/dpmf9bz8pt/2).

See [docs/dataset.md](docs/dataset.md) for dataset details and attribution instructions.

## Limitations and Scope

- The current YOLO11n weights are pretrained on COCO, not ultrasound data.
- Ultrasound images are used as inference-pipeline smoke-test inputs, not as evidence of ultrasound-specific detection capability.
- Detections on ultrasound images are not anatomical findings and must not be interpreted clinically.
- No ultrasound-specific detection accuracy or clinical performance is claimed.
- GTX 1660 Ti testing represents desktop-GPU evaluation, not embedded-device validation.
- This project does not provide diagnosis, clinical validation, or a medical device.

## Roadmap

1. Public B-mode image smoke test with dataset attribution.
2. Reproducible FP32/FP16 deployment benchmarks.
3. Ultrasound-specific pretrained model integration (segmentation or classification).
4. INT8 calibration and accuracy/latency trade-off study.
5. Embedded GPU validation (e.g., NVIDIA Jetson), when hardware is available.

## Benchmark Notes

The C++ benchmark performs warm-up iterations before timed iterations. Each inference call is synchronized before returning, so reported wall time represents serial per-image latency.

CUDA event timings separate host-to-device (H2D) transfer, TensorRT GPU execution, and device-to-host (D2H) transfer. Pageable host memory and synchronization overhead can affect transfer measurements.

Do not compare C++ end-to-end wall time directly with `trtexec` model-only latency unless measurement conditions match.

See [docs/benchmark.md](docs/benchmark.md) for detailed results and methodology.

## Citation

If you use the sample dataset, cite:

Seynnes, O., & Cronin, N. (2019). *Data for: Simple Muscle Architecture Analysis (SMA): an ImageJ macro tool to automate measurements in B-mode ultrasound scans* (Version 2). Mendeley Data.

https://doi.org/10.17632/dpmf9bz8pt.2

## License

The source-code license for this repository should be selected separately from the dataset license. Dataset images retain their original CC BY 4.0 attribution and license.