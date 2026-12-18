# SonoEdge

### C++ Edge AI Inference Optimization with NVIDIA TensorRT

SonoEdge is a C++ inference deployment and optimization project focused on accelerating deep learning inference using NVIDIA TensorRT, CUDA, and OpenCV.

The project evaluates FP32 versus FP16 inference on an NVIDIA GeForce GTX 1660 Ti (6 GB), measuring GPU execution latency, CUDA execution time, end-to-end processing-pipeline latency, and serialized TensorRT engine size.

## FP32 vs FP16 Benchmark Results

**Hardware:** NVIDIA GeForce GTX 1660 Ti (6 GB)

**Inference runtime:** NVIDIA TensorRT 11.5.0.63

**Input:** 640 × 640, batch size 1

| Metric | FP32 | FP16 | Improvement |
|---|---:|---:|---:|
| TensorRT GPU execution (mean) | 4.58 ms | 3.48 ms | **24.0% lower** |
| CUDA total (mean) | 7.08 ms | 5.46 ms | **22.9% lower** |
| Pipeline latency (mean) | 13.39 ms | 10.61 ms | **20.8% lower** |
| Pipeline latency (median) | 12.21 ms | 10.45 ms | **14.4% lower** |
| Pipeline latency (P95) | 18.84 ms | 12.87 ms | **31.7% lower** |
| Serialized TensorRT engine size | 168.26 MB | 67.54 MB | **59.9% smaller** |

The results show that FP16 precision reduced average GPU execution and end-to-end pipeline latency while substantially reducing the serialized engine size.

## Example Ultrasound Input

The following anonymized B-mode ultrasound image from a public dataset is included as a representative input for demonstrating the image-processing and inference pipeline.

![B-mode ultrasound sample](docs/images/ultrasound_sample.png)

*Gastrocnemius medialis B-mode ultrasound sample.*

**Important:** The YOLO11n model used in this project is pretrained on COCO (80 object classes), not ultrasound data. The ultrasound image is used for pipeline testing only. This project does not claim ultrasound-specific object detection, diagnostic performance, or clinical validation.

## Project Features

- C++ inference deployment using NVIDIA TensorRT.
- FP32 and FP16 inference engine comparison.
- CUDA-based GPU inference execution.
- OpenCV image loading and preprocessing.
- YOLO11n inference and postprocessing pipeline.
- Detection rendering and output image generation.
- Command-line interface for configurable inference.
- CSV-based performance benchmarking.
- GPU execution, host-to-device transfer, device-to-host transfer, and pipeline latency measurements.
- TensorRT serialized engine size comparison.

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | C++ |
| GPU acceleration | NVIDIA CUDA 12.9 |
| Inference runtime | NVIDIA TensorRT 11.5.0.63 |
| Image processing | OpenCV 4.5.3 |
| Compiler | Microsoft Visual C++ 19.44 |
| Build system | CMake |
| GPU | NVIDIA GeForce GTX 1660 Ti, 6 GB |

## Benchmark Methodology

The FP32 and FP16 comparison was conducted using:

- Three independent runs per precision.
- 100 measured iterations per run.
- 10 warm-up iterations per run.
- 300 measured iterations per precision.
- Alternating FP32 and FP16 runs.
- Batch size of 1.
- Input resolution of 640 × 640.

Reported statistics include mean, median, 95th percentile (P95), standard deviation, and coefficient of variation.

Pipeline latency is calculated as:

`Pipeline latency = Preprocessing + Inference wall time + Postprocessing`

The pipeline measurement excludes image loading, output image saving, and application startup.

The benchmark represents serial single-image inference latency. It does not measure concurrent multi-stream throughput.

## Running the Application

The application accepts configurable input images, TensorRT engines, output images, and CSV benchmark files.

Example:

```powershell
.\build-opencv\Release\sonoedge.exe --help
```

Example inference:

```powershell
.\build-opencv\Release\sonoedge.exe `
    --input data/test.jpg `
    --engine models/yolo11n_fp16.engine `
    --output results/output.jpg `
    --csv results/inference.csv
```

The TensorRT engine and model weights are not included in this repository. They must be generated or obtained separately using a compatible environment.

## Repository Structure

```text
SonoEdge/
├── docs/
│   └── images/
│       └── ultrasound_sample.png
├── results/
│   ├── README.md
│   ├── validation_fp16_run1.csv
│   ├── validation_fp16_run2.csv
│   ├── validation_fp16_run3.csv
│   ├── validation_fp32_run1.csv
│   ├── validation_fp32_run2.csv
│   └── validation_fp32_run3.csv
├── src/
│   ├── main.cpp
│   ├── TensorRTInference.cpp
│   └── TensorRTInference.h
├── CMakeLists.txt
└── README.md
```

## Dataset and Attribution

The ultrasound sample image is from:

Seynnes & Cronin (2019), *Data for: Simple Muscle Architecture Analysis (SMA): an ImageJ macro tool to automate measurements in B-mode ultrasound scans.*

[Mendeley Data – Version 2](https://doi.org/10.17632/dpmf9bz8pt.2)

License: Creative Commons Attribution 4.0 International (CC BY 4.0).

## Limitations

- The YOLO11n model is pretrained on COCO and has not been trained or fine-tuned on ultrasound images.
- The ultrasound sample is used to demonstrate the inference pipeline, not to establish ultrasound detection performance.
- No clinical validation or diagnostic claims are made.
- Benchmarks were performed on a desktop NVIDIA GTX 1660 Ti GPU; embedded-device performance has not been evaluated.
- Results are hardware-, software-, and workload-dependent.

## Future Work

- Evaluate additional TensorRT optimization strategies.
- Investigate CUDA memory-transfer and preprocessing overhead.
- Benchmark additional model architectures and input resolutions.
- Explore deployment on embedded NVIDIA platforms.
- Evaluate quantization and inference optimization under different hardware constraints.

## License

See the repository license file for project licensing information.

