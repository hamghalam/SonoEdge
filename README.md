# SonoEdge
### Edge-Oriented Ultrasound AI Inference

SonoEdge is a C++ inference-deployment prototype for evaluating neural-network execution on B-mode ultrasound images using NVIDIA TensorRT, CUDA, and OpenCV.

> **Scope and safety:** The initial milestone demonstrates an inference software pipeline on a public ultrasound image. The current YOLO11n model is pretrained on COCO, not ultrasound data. Its detections on ultrasound images are not anatomical findings and must not be interpreted clinically. This repository does not provide diagnosis, clinical validation, or a medical device.

## Current implementation

- C++ inference using NVIDIA TensorRT
- ONNX-to-TensorRT deployment workflow
- FP32 and FP16 engine benchmarking
- CUDA stream execution and CUDA-event timing
- OpenCV image loading, preprocessing, and visualization
- Repeated inference benchmark (warm-up + 100 iterations)
- Mean, median, P95 latency and derived FPS reporting

## Hardware used for the initial benchmark

- GPU: NVIDIA GeForce GTX 1660 Ti (6 GB)
- CUDA Toolkit: 12.9
- TensorRT: 11.5.0.63
- OpenCV: record the exact installed version
- Compiler: MSVC 19.44 / Visual Studio 2022 toolchain

## Ultrasound sample data

The initial public sample is intended to be one anonymized B-mode muscle ultrasound image from:

Seynnes, O.; Cronin, N. (2019). *Data for: Simple Muscle Architecture Analysis (SMA): an ImageJ macro tool to automate measurements in B-mode ultrasound scans*. Mendeley Data, Version 2. https://doi.org/10.17632/dpmf9bz8pt.2

Dataset licence: CC BY 4.0. Cite the dataset and retain attribution when redistributing any sample image. The dataset contains anonymized gastrocnemius medialis and tibialis anterior ultrasound scans.

Download the dataset from the [official Mendeley Data page](https://data.mendeley.com/datasets/dpmf9bz8pt/2). Select one sample image from `SampleDataA.zip` or `SampleDataB.zip`, verify the archive contents and attribution, then place a copy at:

`data/sample/ultrasound_sample.<extension>`

Do not commit the full dataset. Keep only a single sample image if redistribution under the dataset licence and attribution requirements is confirmed. Otherwise, leave the sample out of Git and document the download instructions.

See [docs/dataset.md](docs/dataset.md).

## Build

The current development environment is Windows 10/11, Visual Studio 2022 Build Tools, CMake, OpenCV, CUDA Toolkit, and TensorRT.

```powershell
cmake -S . -B build-opencv
cmake --build build-opencv --config Release
```

Run from the repository root so relative paths such as `models/` and `data/` resolve:

```powershell
.\build-opencv\Release\edgevision.exe
```

The executable name and source paths should be renamed consistently to `sonoedge` as part of the repository integration.

## Benchmark methodology

The C++ benchmark performs warm-up iterations before timed iterations. Each `infer()` call is synchronized before returning, so reported wall-time is serial per-image latency, not concurrent multi-stream throughput.

CUDA event timings separate H2D transfer, TensorRT GPU execution, and D2H transfer. Pageable host memory and synchronization overhead can affect transfer measurements.

Do not compare the C++ wall-time directly with `trtexec` model-only latency unless the measurement conditions match. Record input shape, precision, batch size, transfer settings, warm-up count, timed iteration count, and GPU.

See [docs/benchmark.md](docs/benchmark.md).

## Roadmap

1. Public B-mode image smoke test with correct dataset attribution.
2. Reproducible FP32/FP16 deployment benchmarks.
3. Ultrasound-specific pretrained model integration (segmentation or classification).
4. INT8 calibration and accuracy/latency trade-off study.
5. Embedded GPU validation (e.g. Jetson), when hardware is available.

## Limitations

- The current YOLO11n weights are COCO-pretrained and are not trained or validated for ultrasound.
- An ultrasound image is currently an input-domain smoke test, not evidence of ultrasound understanding.
- GTX 1660 Ti testing is desktop-GPU testing, not handheld or embedded-device validation.
- No clinical claims or diagnostic conclusions are made.

## Citation

If you use the sample dataset, cite:

Seynnes, O., & Cronin, N. (2019). *Data for: Simple Muscle Architecture Analysis (SMA): an ImageJ macro tool to automate measurements in B-mode ultrasound scans* (Version 2). Mendeley Data. https://doi.org/10.17632/dpmf9bz8pt.2

## License

The source-code licence for this repository should be selected separately from the dataset licence. Dataset images retain their original CC BY 4.0 attribution and licence.
