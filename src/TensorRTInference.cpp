
#include "TensorRTInference.h"

#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <memory>
#include <numeric>
#include <algorithm>

// =====================================================
// بررسی خطاهای CUDA
// =====================================================

#define CUDA_CHECK(call)                                      \
    do                                                        \
    {                                                         \
        cudaError_t status = (call);                          \
        if (status != cudaSuccess)                            \
        {                                                     \
            throw std::runtime_error(                         \
                std::string("CUDA Error: ") +                 \
                cudaGetErrorString(status));                  \
        }                                                     \
    } while (0)

// =====================================================
// TensorRT Logger Implementation
// =====================================================

void TRTLogger::log(
    Severity severity,
    const char* message) noexcept
{
    if (severity <= Severity::kWARNING)
    {
        std::cout << "[TensorRT] " << message << std::endl;
    }
}

// =====================================================
// محاسبه تعداد عناصر یک Tensor
// =====================================================

static std::size_t tensorVolume(const nvinfer1::Dims& dims)
{
    std::size_t volume = 1;

    for (int i = 0; i < dims.nbDims; ++i)
    {
        if (dims.d[i] <= 0)
        {
            throw std::runtime_error(
                "Dynamic or invalid tensor dimensions are not supported yet.");
        }

        volume *= static_cast<std::size_t>(dims.d[i]);
    }

    return volume;
}

// =====================================================
// Constructor
// بارگذاری و آماده‌سازی TensorRT Engine
// =====================================================

TensorRTInference::TensorRTInference(
    const std::string& enginePath)
{
    try
    {
        // -------------------------------------------------
        // 1. خواندن فایل Engine
        // -------------------------------------------------

        std::ifstream file(
            enginePath,
            std::ios::binary | std::ios::ate);

        if (!file)
        {
            throw std::runtime_error(
                "Could not open engine file: " + enginePath);
        }

        const std::streamsize fileSize = file.tellg();

        if (fileSize <= 0)
        {
            throw std::runtime_error("Invalid engine file size.");
        }

        file.seekg(0, std::ios::beg);

        std::vector<char> engineData(
            static_cast<std::size_t>(fileSize));

        if (!file.read(engineData.data(), fileSize))
        {
            throw std::runtime_error("Failed to read engine file.");
        }

        std::cout << "Engine file loaded: "
                  << enginePath << std::endl;

        // -------------------------------------------------
        // 2. ساخت TensorRT Runtime
        // -------------------------------------------------

        runtime_ = nvinfer1::createInferRuntime(logger_);

        if (!runtime_)
        {
            throw std::runtime_error(
                "Failed to create TensorRT Runtime.");
        }

        // -------------------------------------------------
        // 3. Deserialize کردن Engine
        // -------------------------------------------------

        engine_ = runtime_->deserializeCudaEngine(
            engineData.data(),
            static_cast<std::size_t>(fileSize));

        if (!engine_)
        {
            throw std::runtime_error(
                "Failed to deserialize TensorRT Engine.");
        }

        // -------------------------------------------------
        // 4. ساخت Execution Context
        // -------------------------------------------------

        context_ = engine_->createExecutionContext();

        if (!context_)
        {
            throw std::runtime_error(
                "Failed to create Execution Context.");
        }

        // -------------------------------------------------
        // 5. شناسایی Input و Output Tensor
        // -------------------------------------------------

        for (int i = 0; i < engine_->getNbIOTensors(); ++i)
        {
            const char* tensorName =
                engine_->getIOTensorName(i);

            const auto mode =
                engine_->getTensorIOMode(tensorName);

            if (mode == nvinfer1::TensorIOMode::kINPUT)
            {
                inputName_ = tensorName;

                inputSize_ = tensorVolume(
                    engine_->getTensorShape(tensorName));

                if (engine_->getTensorDataType(tensorName) !=
                    nvinfer1::DataType::kFLOAT)
                {
                    throw std::runtime_error(
                        "This implementation expects FP32 input.");
                }
            }
            else if (mode == nvinfer1::TensorIOMode::kOUTPUT)
            {
                outputName_ = tensorName;

                outputSize_ = tensorVolume(
                    engine_->getTensorShape(tensorName));

                if (engine_->getTensorDataType(tensorName) !=
                    nvinfer1::DataType::kFLOAT)
                {
                    throw std::runtime_error(
                        "This implementation expects FP32 output.");
                }
            }
        }

        if (inputName_.empty() || outputName_.empty())
        {
            throw std::runtime_error(
                "Could not identify input/output tensors.");
        }

        std::cout << "Input Tensor: " << inputName_
                  << " | Elements: " << inputSize_ << std::endl;

        std::cout << "Output Tensor: " << outputName_
                  << " | Elements: " << outputSize_ << std::endl;

        // -------------------------------------------------
        // 6. ساخت CUDA Stream اختصاصی
        // -------------------------------------------------

        CUDA_CHECK(cudaStreamCreate(&stream_));

        // -------------------------------------------------
        // 7. ساخت CUDA Events برای Performance Profiling
        // -------------------------------------------------

        CUDA_CHECK(cudaEventCreate(&eventStart_));
        CUDA_CHECK(cudaEventCreate(&eventAfterH2D_));
        CUDA_CHECK(cudaEventCreate(&eventAfterInference_));
        CUDA_CHECK(cudaEventCreate(&eventAfterD2H_));

        // -------------------------------------------------
        // 8. تخصیص حافظه GPU
        // -------------------------------------------------

        CUDA_CHECK(cudaMalloc(
            &inputDevice_,
            inputSize_ * sizeof(float)));

        CUDA_CHECK(cudaMalloc(
            &outputDevice_,
            outputSize_ * sizeof(float)));

        // -------------------------------------------------
        // 9. اتصال حافظه به TensorRT Context
        // -------------------------------------------------

        if (!context_->setTensorAddress(
                inputName_.c_str(), inputDevice_))
        {
            throw std::runtime_error(
                "Failed to set input tensor address.");
        }

        if (!context_->setTensorAddress(
                outputName_.c_str(), outputDevice_))
        {
            throw std::runtime_error(
                "Failed to set output tensor address.");
        }

        std::cout << "TensorRT initialization successful."
                  << std::endl;
    }
    catch (...)
    {
        release();
        throw;
    }
}

// =====================================================
// Destructor
// آزادسازی منابع
// =====================================================

TensorRTInference::~TensorRTInference()
{
    release();
}

// =====================================================
// Release
// آزادسازی حافظه GPU، CUDA Events و Stream
// =====================================================

void TensorRTInference::release() noexcept
{
    // ابتدا CUDA Events آزاد می‌شوند

    if (eventStart_)
    {
        cudaEventDestroy(eventStart_);
        eventStart_ = nullptr;
    }

    if (eventAfterH2D_)
    {
        cudaEventDestroy(eventAfterH2D_);
        eventAfterH2D_ = nullptr;
    }

    if (eventAfterInference_)
    {
        cudaEventDestroy(eventAfterInference_);
        eventAfterInference_ = nullptr;
    }

    if (eventAfterD2H_)
    {
        cudaEventDestroy(eventAfterD2H_);
        eventAfterD2H_ = nullptr;
    }

    // آزادسازی حافظه GPU

    if (inputDevice_)
    {
        cudaFree(inputDevice_);
        inputDevice_ = nullptr;
    }

    if (outputDevice_)
    {
        cudaFree(outputDevice_);
        outputDevice_ = nullptr;
    }

    // آزادسازی CUDA Stream

    if (stream_)
    {
        cudaStreamDestroy(stream_);
        stream_ = nullptr;
    }

    // آزادسازی TensorRT Objects

    delete context_;
    context_ = nullptr;

    delete engine_;
    engine_ = nullptr;

    delete runtime_;
    runtime_ = nullptr;
}

// =====================================================
// Inference + CUDA Performance Profiling
// =====================================================

std::vector<float> TensorRTInference::infer(
    const float* inputData,
    std::size_t inputElements)
{
    if (!inputData)
    {
        throw std::invalid_argument("Input pointer is null.");
    }

    if (inputElements != inputSize_)
    {
        throw std::invalid_argument(
            "Input tensor size does not match engine input.");
    }

    // -------------------------------------------------
    // آماده‌سازی حافظه خروجی در CPU
    // -------------------------------------------------

    std::vector<float> output(outputSize_);

    const std::size_t inputBytes =
        inputSize_ * sizeof(float);

    const std::size_t outputBytes =
        outputSize_ * sizeof(float);

    // -------------------------------------------------
    // 1. شروع اندازه‌گیری CUDA
    // -------------------------------------------------

    CUDA_CHECK(cudaEventRecord(
        eventStart_,
        stream_));

    // -------------------------------------------------
    // 2. Host-to-Device Transfer
    // انتقال ورودی از CPU به GPU
    // -------------------------------------------------

    CUDA_CHECK(cudaMemcpyAsync(
        inputDevice_,
        inputData,
        inputBytes,
        cudaMemcpyHostToDevice,
        stream_));

    CUDA_CHECK(cudaEventRecord(
        eventAfterH2D_,
        stream_));

    // -------------------------------------------------
    // 3. TensorRT GPU Inference
    // اجرای مدل روی GPU
    // -------------------------------------------------

    if (!context_->enqueueV3(stream_))
    {
        throw std::runtime_error(
            "TensorRT inference execution failed.");
    }

    CUDA_CHECK(cudaEventRecord(
        eventAfterInference_,
        stream_));

    // -------------------------------------------------
    // 4. Device-to-Host Transfer
    // انتقال خروجی از GPU به CPU
    // -------------------------------------------------

    CUDA_CHECK(cudaMemcpyAsync(
        output.data(),
        outputDevice_,
        outputBytes,
        cudaMemcpyDeviceToHost,
        stream_));

    CUDA_CHECK(cudaEventRecord(
        eventAfterD2H_,
        stream_));

    // -------------------------------------------------
    // 5. Synchronization
    // انتظار برای تکمیل عملیات GPU
    // -------------------------------------------------

    CUDA_CHECK(cudaStreamSynchronize(stream_));

    // -------------------------------------------------
    // 6. محاسبه زمان هر مرحله
    // واحد اندازه‌گیری: Milliseconds
    // -------------------------------------------------

    CUDA_CHECK(cudaEventElapsedTime(
        &lastPerformance_.h2dMs,
        eventStart_,
        eventAfterH2D_));

    CUDA_CHECK(cudaEventElapsedTime(
        &lastPerformance_.inferenceMs,
        eventAfterH2D_,
        eventAfterInference_));

    CUDA_CHECK(cudaEventElapsedTime(
        &lastPerformance_.d2hMs,
        eventAfterInference_,
        eventAfterD2H_));

    CUDA_CHECK(cudaEventElapsedTime(
        &lastPerformance_.totalMs,
        eventStart_,
        eventAfterD2H_));

    return output;
}

// =====================================================
// Tensor Information
// =====================================================

std::size_t TensorRTInference::getInputSize() const
{
    return inputSize_;
}

std::size_t TensorRTInference::getOutputSize() const
{
    return outputSize_;
}

// =====================================================
// دریافت آخرین نتایج Performance Profiling
// =====================================================

TRTPerformance TensorRTInference::getLastPerformance() const
{
    return lastPerformance_;
}
