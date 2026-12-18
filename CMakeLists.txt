
cmake_minimum_required(VERSION 3.21)

project(SonoEdge
    VERSION 1.0.0
    DESCRIPTION "Real-Time Edge AI Inference Engine"
    LANGUAGES CXX
)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# -----------------------------------------------------
# OpenCV
# -----------------------------------------------------

find_package(OpenCV CONFIG REQUIRED)

# -----------------------------------------------------
# CUDA Toolkit
# -----------------------------------------------------

find_package(CUDAToolkit REQUIRED)

# -----------------------------------------------------
# TensorRT
# -----------------------------------------------------

set(TENSORRT_ROOT "D:/projects/sonoedge/third_party/TensorRT/TensorRT-11.5.0.63")

find_path(TENSORRT_INCLUDE_DIR
    NvInfer.h
    PATHS "${TENSORRT_ROOT}/include"
    REQUIRED
)

find_library(TENSORRT_LIBRARY
    NAMES nvinfer_11
    PATHS "${TENSORRT_ROOT}/lib"
    REQUIRED
)

# -----------------------------------------------------
# Executable
# -----------------------------------------------------

add_executable(sonoedge
    src/main.cpp
    src/TensorRTInference.cpp
)

target_include_directories(sonoedge PRIVATE
    ${OpenCV_INCLUDE_DIRS}
    ${TENSORRT_INCLUDE_DIR}
    "${CMAKE_SOURCE_DIR}/src"
)

target_link_libraries(sonoedge PRIVATE
    ${OpenCV_LIBS}
    ${TENSORRT_LIBRARY}
    CUDA::cudart
)

if(MSVC)
    target_compile_options(sonoedge PRIVATE /W4)
endif()

