
#pragma once

#include <NvInfer.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <string>
#include <vector>

// =====================================================
// TensorRT Logger
// دریافت پیام‌های TensorRT
// =====================================================

class TRTLogger : public nvinfer1::ILogger
{
public:
    void log(Severity severity, const char* message) noexcept override;
};

struct TRTPerformance
{
    float h2dMs = 0.0f;
    float inferenceMs = 0.0f;
    float d2hMs = 0.0f;
    float totalMs = 0.0f;
};

// =====================================================
// TensorRT Inference Class
// مدیریت Engine، حافظه GPU و اجرای inference
// =====================================================

class TensorRTInference
{
public:
    explicit TensorRTInference(const std::string& enginePath);

    ~TensorRTInference();

    // جلوگیری از کپی شدن منابع GPU و TensorRT
    TensorRTInference(const TensorRTInference&) = delete;
    TensorRTInference& operator=(const TensorRTInference&) = delete;

    // اجرای inference روی یک Tensor ورودی
    std::vector<float> infer(const float* inputData, std::size_t inputElements);

    // دریافت مشخصات ورودی و خروجی
    std::size_t getInputSize() const;
    std::size_t getOutputSize() const;

    TRTPerformance getLastPerformance() const;

private:
    TRTLogger logger_;
    cudaEvent_t eventStart_ = nullptr;
cudaEvent_t eventAfterH2D_ = nullptr;
cudaEvent_t eventAfterInference_ = nullptr;
cudaEvent_t eventAfterD2H_ = nullptr;

TRTPerformance lastPerformance_;

    nvinfer1::IRuntime* runtime_ = nullptr;
    nvinfer1::ICudaEngine* engine_ = nullptr;
    nvinfer1::IExecutionContext* context_ = nullptr;

    cudaStream_t stream_ = nullptr;

    void* inputDevice_ = nullptr;
    void* outputDevice_ = nullptr;

    std::string inputName_;
    std::string outputName_;

    std::size_t inputSize_ = 0;
    std::size_t outputSize_ = 0;

    void release() noexcept;
};
