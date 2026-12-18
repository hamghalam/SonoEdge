
#include <iostream>
#include <iomanip>
#include <vector>
#include <string>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <stdexcept>
#include <chrono>
#include <filesystem>
#include <fstream>

#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>

#include "TensorRTInference.h"

constexpr int INPUT_WIDTH = 640;
constexpr int INPUT_HEIGHT = 640;

constexpr int NUM_CLASSES = 80;
constexpr int NUM_CANDIDATES = 8400;

constexpr float CONFIDENCE_THRESHOLD = 0.25f;
constexpr float NMS_THRESHOLD = 0.45f;

constexpr int WARMUP_ITERATIONS = 10;
constexpr int BENCHMARK_ITERATIONS = 100;

using Clock = std::chrono::steady_clock;

struct TimingStats
{
    double mean = 0.0;
    double median = 0.0;
    double p95 = 0.0;
};

double elapsedMs(
    const Clock::time_point& start,
    const Clock::time_point& end)
{
    return std::chrono::duration<double, std::milli>(
        end - start).count();
}

double calculateMean(const std::vector<double>& values)
{
    if (values.empty())
        return 0.0;

    return std::accumulate(
        values.begin(), values.end(), 0.0) / values.size();
}

TimingStats calculateStats(const std::vector<double>& values)
{
    TimingStats stats;

    if (values.empty())
        return stats;

    std::vector<double> sorted = values;
    std::sort(sorted.begin(), sorted.end());

    stats.mean = calculateMean(sorted);

    const size_t n = sorted.size();

    stats.median = n % 2 == 0
        ? (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
        : sorted[n / 2];

    const size_t p95Index =
        static_cast<size_t>(std::ceil(0.95 * n)) - 1;

    stats.p95 = sorted[p95Index];

    return stats;
}

void printBenchmarkStatistics(
    const std::string& title,
    const std::vector<double>& times)
{
    const TimingStats s = calculateStats(times);

    std::cout << "\n" << title << "\n";
    std::cout << "----------------------------------------\n";
    std::cout << std::fixed << std::setprecision(3);

    std::cout << "Mean:   " << s.mean << " ms\n";
    std::cout << "Median: " << s.median << " ms\n";
    std::cout << "P95:    " << s.p95 << " ms\n";
    std::cout << "FPS:    "
              << (s.mean > 0.0 ? 1000.0 / s.mean : 0.0)
              << "\n";
}

struct PreprocessInfo
{
    float scale = 1.0f;
    int padX = 0;
    int padY = 0;
};

struct Detection
{
    int classId;
    float confidence;
    cv::Rect box;
};

std::vector<float> preprocessImage(
    const cv::Mat& image,
    PreprocessInfo& info)
{
    if (image.empty())
        throw std::runtime_error("Input image is empty.");

    const int originalWidth = image.cols;
    const int originalHeight = image.rows;

    // حفظ نسبت تصویر هنگام تغییر اندازه
    const float scale = std::min(
        static_cast<float>(INPUT_WIDTH) / originalWidth,
        static_cast<float>(INPUT_HEIGHT) / originalHeight);

    const int resizedWidth =
        static_cast<int>(std::round(originalWidth * scale));

    const int resizedHeight =
        static_cast<int>(std::round(originalHeight * scale));

    info.scale = scale;

    const int padX = (INPUT_WIDTH - resizedWidth) / 2;
    const int padY = (INPUT_HEIGHT - resizedHeight) / 2;

    info.padX = padX;
    info.padY = padY;

    cv::Mat resized;

    cv::resize(
        image,
        resized,
        cv::Size(resizedWidth, resizedHeight),
        0,
        0,
        cv::INTER_LINEAR);

    // ایجاد تصویر مربعی با padding خاکستری
    cv::Mat letterboxed(
        INPUT_HEIGHT,
        INPUT_WIDTH,
        CV_8UC3,
        cv::Scalar(114, 114, 114));

    resized.copyTo(
        letterboxed(cv::Rect(
            padX,
            padY,
            resizedWidth,
            resizedHeight)));

    // OpenCV: BGR -> RGB
    cv::Mat rgb;

    cv::cvtColor(
        letterboxed,
        rgb,
        cv::COLOR_BGR2RGB);

    // تبدیل HWC به NCHW و نرمال‌سازی به بازه [0, 1]
    const std::size_t imageSize =
        static_cast<std::size_t>(INPUT_WIDTH) * INPUT_HEIGHT;

    std::vector<float> blob(3 * imageSize);

    for (int y = 0; y < INPUT_HEIGHT; ++y)
    {
        for (int x = 0; x < INPUT_WIDTH; ++x)
        {
            const cv::Vec3b pixel = rgb.at<cv::Vec3b>(y, x);

            const std::size_t index =
                static_cast<std::size_t>(y) * INPUT_WIDTH + x;

            blob[index] =
                static_cast<float>(pixel[0]) / 255.0f;

            blob[imageSize + index] =
                static_cast<float>(pixel[1]) / 255.0f;

            blob[2 * imageSize + index] =
                static_cast<float>(pixel[2]) / 255.0f;
        }
    }

    return blob;
}

// ============================================================
// 4. Detection structure
// ============================================================


std::vector<Detection> postprocess(
    const std::vector<float>& output,
    const PreprocessInfo& preprocessInfo,
    const cv::Size& originalImageSize)
{
    const std::size_t expectedOutputSize =
        static_cast<std::size_t>(NUM_CLASSES + 4) *
        NUM_CANDIDATES;

    if (output.size() != expectedOutputSize)
    {
        throw std::runtime_error(
            "Unexpected TensorRT output size: " +
            std::to_string(output.size()));
    }

    std::vector<cv::Rect> boxes;
    std::vector<float> scores;
    std::vector<int> classIds;

    boxes.reserve(NUM_CANDIDATES);
    scores.reserve(NUM_CANDIDATES);
    classIds.reserve(NUM_CANDIDATES);

    // خروجی YOLO11:
    // [1, 84, 8400]
    //
    // 4 کانال اول: cx, cy, width, height
    // 80 کانال بعدی: class scores
    //
    // در YOLO11 خروجی objectness جداگانه نداریم.

    for (int i = 0; i < NUM_CANDIDATES; ++i)
    {
        const float cx =
            output[0 * NUM_CANDIDATES + i];

        const float cy =
            output[1 * NUM_CANDIDATES + i];

        const float width =
            output[2 * NUM_CANDIDATES + i];

        const float height =
            output[3 * NUM_CANDIDATES + i];

        float maxScore = 0.0f;
        int bestClassId = -1;

        for (int c = 0; c < NUM_CLASSES; ++c)
        {
            const float score =
                output[(4 + c) * NUM_CANDIDATES + i];

            if (score > maxScore)
            {
                maxScore = score;
                bestClassId = c;
            }
        }

        if (maxScore < CONFIDENCE_THRESHOLD)
            continue;

        // تبدیل center-based box به corner-based box
        float x1 = cx - width / 2.0f;
        float y1 = cy - height / 2.0f;
        float x2 = cx + width / 2.0f;
        float y2 = cy + height / 2.0f;

        // حذف padding و برگرداندن مختصات به تصویر اصلی
        x1 = (x1 - preprocessInfo.padX) / preprocessInfo.scale;
        y1 = (y1 - preprocessInfo.padY) / preprocessInfo.scale;
        x2 = (x2 - preprocessInfo.padX) / preprocessInfo.scale;
        y2 = (y2 - preprocessInfo.padY) / preprocessInfo.scale;

        // محدود کردن مختصات به ابعاد تصویر اصلی
        x1 = std::clamp(x1, 0.0f,
            static_cast<float>(originalImageSize.width));

        y1 = std::clamp(y1, 0.0f,
            static_cast<float>(originalImageSize.height));

        x2 = std::clamp(x2, 0.0f,
            static_cast<float>(originalImageSize.width));

        y2 = std::clamp(y2, 0.0f,
            static_cast<float>(originalImageSize.height));

        const int boxWidth =
            static_cast<int>(std::round(x2 - x1));

        const int boxHeight =
            static_cast<int>(std::round(y2 - y1));

        if (boxWidth <= 0 || boxHeight <= 0)
            continue;

        boxes.emplace_back(
            static_cast<int>(std::round(x1)),
            static_cast<int>(std::round(y1)),
            boxWidth,
            boxHeight);

        scores.push_back(maxScore);
        classIds.push_back(bestClassId);
    }

    // NMS جداگانه برای هر کلاس
    std::vector<Detection> detections;

    for (int classId = 0; classId < NUM_CLASSES; ++classId)
    {
        std::vector<cv::Rect> classBoxes;
        std::vector<float> classScores;
        std::vector<int> originalIndices;

        for (std::size_t i = 0; i < boxes.size(); ++i)
        {
            if (classIds[i] == classId)
            {
                classBoxes.push_back(boxes[i]);
                classScores.push_back(scores[i]);
                originalIndices.push_back(
                    static_cast<int>(i));
            }
        }

        if (classBoxes.empty())
            continue;

        std::vector<int> keptIndices;

        cv::dnn::NMSBoxes(
            classBoxes,
            classScores,
            CONFIDENCE_THRESHOLD,
            NMS_THRESHOLD,
            keptIndices);

        for (const int keptIndex : keptIndices)
        {
            const int originalIndex =
                originalIndices[keptIndex];

            Detection detection;

            detection.classId = classId;
            detection.confidence = scores[originalIndex];
            detection.box = boxes[originalIndex];

            detections.push_back(detection);
        }
    }

    std::sort(
        detections.begin(),
        detections.end(),
        [](const Detection& a, const Detection& b)
        {
            return a.confidence > b.confidence;
        });

    return detections;
}

// ============================================================
// 6. Draw detections
// ============================================================


void drawDetections(
    cv::Mat& image,
    const std::vector<Detection>& detections)
{
    for (const Detection& detection : detections)
    {
        cv::rectangle(
            image,
            detection.box,
            cv::Scalar(0, 255, 0),
            2);

        std::string label =
            "Class " + std::to_string(detection.classId) +
            " " +
            cv::format("%.3f", detection.confidence);

        int baseline = 0;

        const cv::Size textSize = cv::getTextSize(
            label,
            cv::FONT_HERSHEY_SIMPLEX,
            0.6,
            2,
            &baseline);

        const int labelY = std::max(
            detection.box.y,
            textSize.height + 5);

        cv::rectangle(
            image,
            cv::Point(
                detection.box.x,
                labelY - textSize.height - 5),
            cv::Point(
                detection.box.x + textSize.width + 5,
                labelY + baseline),
            cv::Scalar(0, 255, 0),
            cv::FILLED);

        cv::putText(
            image,
            label,
            cv::Point(detection.box.x + 2, labelY - 2),
            cv::FONT_HERSHEY_SIMPLEX,
            0.6,
            cv::Scalar(0, 0, 0),
            2);
    }
}

// ============================================================
// 7. Print detection results
// ============================================================


void printDetections(
    const std::vector<Detection>& detections)
{
    std::cout << "\nDetections\n";
    std::cout << "----------------------------------------\n";

    std::cout << "Number of detections: "
              << detections.size() << "\n";

    for (const Detection& detection : detections)
    {
        std::cout
            << "Class ID: " << detection.classId
            << " | Confidence: "
            << std::fixed << std::setprecision(4)
            << detection.confidence
            << " | Box: ("
            << detection.box.x << ", "
            << detection.box.y << ", "
            << detection.box.width << ", "
            << detection.box.height << ")"
            << "\n";
    }
}

// ============================================================
// 8. Main
// ============================================================



struct Arguments
{
    std::string input = "data/test.jpg";
    std::string engine = "models/yolo11n_fp16.engine";
    std::string output = "results/sonoedge_detection.jpg";
    std::string csv = "results/benchmark.csv";
};

Arguments parseArguments(int argc, char* argv[])
{
    Arguments args;

    for (int i = 1; i < argc; ++i)
    {
        const std::string option = argv[i];

        if (option == "--help")
        {
            std::cout
                << "SonoEdge - TensorRT Inference\n\n"
                << "Options:\n"
                << "  --input PATH   Input image\n"
                << "  --engine PATH  TensorRT engine\n"
                << "  --output PATH  Output visualization\n"
                << "  --csv PATH     Benchmark CSV\n"
                << "  --help         Show help\n";

            std::exit(0);
        }

        if (i + 1 >= argc)
            throw std::runtime_error(
                "Missing value for option: " + option);

        const std::string value = argv[++i];

        if (option == "--input")
            args.input = value;
        else if (option == "--engine")
            args.engine = value;
        else if (option == "--output")
            args.output = value;
        else if (option == "--csv")
            args.csv = value;
        else
            throw std::runtime_error(
                "Unknown option: " + option);
    }

    return args;
}

void saveBenchmarkCSV(
    const std::string& path,
    const std::vector<double>& wall,
    const std::vector<double>& h2d,
    const std::vector<double>& gpu,
    const std::vector<double>& d2h,
    const std::vector<double>& cudaTotal,
    const std::vector<double>& preprocess,
    const std::vector<double>& postprocessTimes)
{
    const auto parent =
        std::filesystem::path(path).parent_path();

    if (!parent.empty())
        std::filesystem::create_directories(parent);

    std::ofstream file(path);

    if (!file)
        throw std::runtime_error(
            "Could not create benchmark CSV: " + path);

    file << "iteration,preprocess_ms,wall_ms,h2d_ms,"
         << "gpu_ms,d2h_ms,cuda_total_ms,postprocess_ms\n";

    for (size_t i = 0; i < wall.size(); ++i)
    {
        file << i + 1 << ","
             << preprocess[i] << ","
             << wall[i] << ","
             << h2d[i] << ","
             << gpu[i] << ","
             << d2h[i] << ","
             << cudaTotal[i] << ","
             << postprocessTimes[i] << "\n";
    }

    std::cout << "\nBenchmark CSV saved to: "
              << path << "\n";
}

int main(int argc, char* argv[])
{
    try
    {
        const Arguments args = parseArguments(argc, argv);

        std::cout
            << "========================================\n"
            << " SonoEdge - TensorRT FP16 Inference\n"
            << "========================================\n";

        // 1. Load image

        const auto loadStart = Clock::now();

        cv::Mat image = cv::imread(
            args.input,
            cv::IMREAD_COLOR);

        const auto loadEnd = Clock::now();

        if (image.empty())
            throw std::runtime_error(
                "Could not load image: " + args.input);

        const double imageLoadMs =
            elapsedMs(loadStart, loadEnd);

        std::cout << "\nInput: " << args.input
                  << "\nImage size: "
                  << image.cols << " x " << image.rows
                  << "\n";

        // 2. Load TensorRT engine

        std::cout << "\nLoading engine: "
                  << args.engine << "\n";

        TensorRTInference model(args.engine);

        // 3. Warm-up

        PreprocessInfo preprocessInfo;

        std::vector<double> preprocessTimes;
        std::vector<double> wallTimes;
        std::vector<double> h2dTimes;
        std::vector<double> gpuTimes;
        std::vector<double> d2hTimes;
        std::vector<double> cudaTotalTimes;
        std::vector<double> postprocessTimes;

        std::vector<float> output;
        std::vector<float> blob;

        std::cout << "\nWarm-up: "
                  << WARMUP_ITERATIONS << " iterations\n";

        for (int i = 0; i < WARMUP_ITERATIONS; ++i)
        {
            blob = preprocessImage(image, preprocessInfo);

            output = model.infer(
                blob.data(), blob.size());
        }

        // 4. Repeated end-to-end processing benchmark
        //
        // Each iteration measures preprocessing, inference,
        // and postprocessing. Image decoding is excluded.

        std::cout << "Benchmark: "
                  << BENCHMARK_ITERATIONS << " iterations\n";

        for (int i = 0; i < BENCHMARK_ITERATIONS; ++i)
        {
            const auto preprocessStart = Clock::now();

            blob = preprocessImage(image, preprocessInfo);

            const auto preprocessEnd = Clock::now();

            preprocessTimes.push_back(
                elapsedMs(preprocessStart, preprocessEnd));

            const auto inferenceStart = Clock::now();

            output = model.infer(
                blob.data(), blob.size());

            const auto inferenceEnd = Clock::now();

            wallTimes.push_back(
                elapsedMs(inferenceStart, inferenceEnd));

            const TRTPerformance perf =
                model.getLastPerformance();

            h2dTimes.push_back(perf.h2dMs);
            gpuTimes.push_back(perf.inferenceMs);
            d2hTimes.push_back(perf.d2hMs);
            cudaTotalTimes.push_back(perf.totalMs);

            const auto postStart = Clock::now();

            std::vector<Detection> detections =
                postprocess(output, preprocessInfo, image.size());

            const auto postEnd = Clock::now();

            postprocessTimes.push_back(
                elapsedMs(postStart, postEnd));
        }

        // 5. Final detection result

        std::vector<Detection> detections =
            postprocess(output, preprocessInfo, image.size());

        // 6. Benchmark report

        std::cout
            << "\n========================================\n"
            << " BENCHMARK RESULTS\n"
            << "========================================\n";

        printBenchmarkStatistics(
            "Preprocessing", preprocessTimes);

        printBenchmarkStatistics(
            "Inference Wall-Time (CPU)", wallTimes);

        printBenchmarkStatistics(
            "Host-to-Device Transfer", h2dTimes);

        printBenchmarkStatistics(
            "TensorRT GPU Execution", gpuTimes);

        printBenchmarkStatistics(
            "Device-to-Host Transfer", d2hTimes);

        printBenchmarkStatistics(
            "CUDA Total Time", cudaTotalTimes);

        printBenchmarkStatistics(
            "Postprocessing", postprocessTimes);

        // 7. Pipeline statistics

        std::vector<double> pipelineTimes;

        for (size_t i = 0; i < wallTimes.size(); ++i)
        {
            pipelineTimes.push_back(
                preprocessTimes[i] +
                wallTimes[i] +
                postprocessTimes[i]);
        }

        printBenchmarkStatistics(
            "Processing Pipeline (excluding image loading)",
            pipelineTimes);

        // 8. Save detection visualization

        cv::Mat resultImage = image.clone();

        drawDetections(resultImage, detections);

        const auto outputParent =
            std::filesystem::path(args.output).parent_path();

        if (!outputParent.empty())
            std::filesystem::create_directories(outputParent);

        if (!cv::imwrite(args.output, resultImage))
            throw std::runtime_error(
                "Could not save output image: " + args.output);

        // 9. Save benchmark CSV

        saveBenchmarkCSV(
            args.csv,
            wallTimes,
            h2dTimes,
            gpuTimes,
            d2hTimes,
            cudaTotalTimes,
            preprocessTimes,
            postprocessTimes);

        std::cout
            << "\nDetections: " << detections.size()
            << "\nImage loading: " << imageLoadMs << " ms"
            << "\nOutput: " << args.output
            << "\nSonoEdge completed successfully.\n";

        return 0;
    }
    catch (const std::exception& e)
    {
        std::cerr << "\nERROR: " << e.what() << "\n";
        return 1;
    }
}
