\# Resume Entry — SonoEdge



\*\*SonoEdge | C++ Edge AI Inference Optimization\*\*



\- Developed a C++ inference deployment pipeline using NVIDIA TensorRT, CUDA, and OpenCV for YOLO11.

\- Optimized FP32 inference to FP16 on an NVIDIA GTX 1660 Ti, achieving \*\*24% lower GPU execution latency\*\* and \*\*20.8% lower processing-pipeline latency\*\* across 300 measured iterations per precision.

\- Reduced TensorRT engine size by \*\*59.9%\*\* (168.3 MB to 67.5 MB) and improved P95 pipeline latency by \*\*31.7%\*\*.

\- Implemented image preprocessing, detection postprocessing, configurable command-line execution, and a 100-iteration benchmarking framework with CSV performance reporting.



\*\*Technologies:\*\* C++, CUDA, TensorRT 11.5, OpenCV, CMake, Python.



\*\*Project:\*\* https://github.com/hamghalam/SonoEdge



\*\*Benchmark qualification:\*\* Performance measurements use COCO-pretrained YOLO11n weights with an ultrasound image as the inference input. The project demonstrates deployment and runtime optimization, not validated ultrasound detection or clinical performance.

