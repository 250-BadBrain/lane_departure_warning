#include "LaneDetector.h"
#include "VehicleDetector.h"

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace {
enum class PreviewMode {
    Original,
    Edges,
    RoiEdges
};

struct Options {
    std::string input;
    std::string output;
    std::string vehicleModel = "yolo11n.onnx";
    PreviewMode previewMode = PreviewMode::RoiEdges;
    bool noDisplay = false;
    bool vehicleDetectionEnabled = true;
    int vehicleDetectionInterval = 5;
};

void printUsage(const char* program) {
    std::cout
        << "Usage:\n"
        << "  " << program
        << " <video_path|camera_index> [output_video] "
           "[--preview=original|edges|roi] [--vehicle-model=<onnx_path>] "
           "[--vehicle-interval=<frames>] [--no-vehicle-detection] [--debug] "
           "[--no-display]\n\n"
        << "Examples:\n"
        << "  " << program << " road.mp4\n"
        << "  " << program << " road.mp4 result.mp4 --preview=roi\n"
        << "  " << program << " road.mp4 --preview=original\n"
        << "  " << program << " 0 --debug\n\n"
        << "Keyboard:\n"
        << "  V: cycle Original -> Edges -> ROI edges\n"
        << "  O/E/R: select Original/Edges/ROI edges directly\n"
        << "  Q or Esc: quit\n";
}

std::optional<PreviewMode> parsePreviewMode(const std::string& value) {
    if (value == "original") {
        return PreviewMode::Original;
    }
    if (value == "edges") {
        return PreviewMode::Edges;
    }
    if (value == "roi") {
        return PreviewMode::RoiEdges;
    }
    return std::nullopt;
}

std::optional<Options> parseOptions(int argc, char** argv) {
    if (argc < 2) {
        return std::nullopt;
    }

    Options options;
    options.input = argv[1];
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--debug") {
            // Keep compatibility with the previous command line. The ROI edge
            // view is the most useful proof of frame-by-frame processing.
            options.previewMode = PreviewMode::RoiEdges;
        } else if (arg == "--no-display") {
            options.noDisplay = true;
        } else if (arg == "--no-vehicle-detection") {
            options.vehicleDetectionEnabled = false;
        } else if (arg.rfind("--vehicle-model=", 0) == 0) {
            options.vehicleModel = arg.substr(std::string("--vehicle-model=").size());
            if (options.vehicleModel.empty()) {
                std::cerr << "Vehicle model path cannot be empty\n";
                return std::nullopt;
            }
        } else if (arg.rfind("--vehicle-interval=", 0) == 0) {
            try {
                options.vehicleDetectionInterval = std::stoi(
                    arg.substr(std::string("--vehicle-interval=").size()));
            } catch (const std::exception&) {
                options.vehicleDetectionInterval = 0;
            }
            if (options.vehicleDetectionInterval < 1) {
                std::cerr << "Vehicle detection interval must be at least 1\n";
                return std::nullopt;
            }
        } else if (arg.rfind("--preview=", 0) == 0) {
            const std::string value = arg.substr(std::string("--preview=").size());
            const auto mode = parsePreviewMode(value);
            if (!mode.has_value()) {
                std::cerr << "Invalid preview mode: " << value << '\n';
                return std::nullopt;
            }
            options.previewMode = *mode;
        } else if (options.output.empty()) {
            options.output = arg;
        } else {
            std::cerr << "Unknown argument: " << arg << '\n';
            return std::nullopt;
        }
    }
    return options;
}

bool isCameraIndex(const std::string& value) {
    return !value.empty() &&
           std::all_of(value.begin(), value.end(),
                       [](unsigned char c) { return std::isdigit(c) != 0; });
}

int chooseFourcc(const std::string& outputPath) {
    const std::string extension =
        std::filesystem::path(outputPath).extension().string();
    if (extension == ".avi" || extension == ".AVI") {
        return cv::VideoWriter::fourcc('M', 'J', 'P', 'G');
    }
    return cv::VideoWriter::fourcc('m', 'p', '4', 'v');
}

const char* previewModeName(PreviewMode mode) {
    switch (mode) {
        case PreviewMode::Original:
            return "ORIGINAL FRAME";
        case PreviewMode::Edges:
            return "EDGE FEATURES";
        case PreviewMode::RoiEdges:
            return "ROI EDGE FEATURES";
    }
    return "UNKNOWN";
}

PreviewMode nextPreviewMode(PreviewMode mode) {
    switch (mode) {
        case PreviewMode::Original:
            return PreviewMode::Edges;
        case PreviewMode::Edges:
            return PreviewMode::RoiEdges;
        case PreviewMode::RoiEdges:
            return PreviewMode::Original;
    }
    return PreviewMode::Original;
}

cv::Mat toBgr(const cv::Mat& image) {
    if (image.empty()) {
        return {};
    }
    if (image.channels() == 3) {
        return image.clone();
    }

    cv::Mat output;
    cv::cvtColor(image, output, cv::COLOR_GRAY2BGR);
    return output;
}

std::string formatTimestamp(double milliseconds) {
    if (!std::isfinite(milliseconds) || milliseconds < 0.0) {
        milliseconds = 0.0;
    }

    const long long totalMs = static_cast<long long>(std::llround(milliseconds));
    const long long minutes = totalMs / 60000;
    const long long seconds = (totalMs / 1000) % 60;
    const long long millis = totalMs % 1000;

    std::ostringstream stream;
    stream << std::setfill('0') << std::setw(2) << minutes << ':'
           << std::setw(2) << seconds << '.' << std::setw(3) << millis;
    return stream.str();
}

void drawLiveMetrics(cv::Mat& image,
                     const std::string& title,
                     std::size_t frameNumber,
                     double sourceTimestampMs,
                     double processingMs,
                     double processingFps) {
    if (image.empty()) {
        return;
    }

    const int panelHeight = std::max(72, image.rows / 10);
    cv::Mat overlay = image.clone();
    cv::rectangle(overlay, cv::Point(0, 0),
                  cv::Point(image.cols - 1, panelHeight),
                  cv::Scalar(0, 0, 0), cv::FILLED);
    cv::addWeighted(overlay, 0.72, image, 0.28, 0.0, image);

    const double titleScale = std::clamp(image.cols / 1200.0, 0.55, 1.0);
    const double infoScale = std::clamp(image.cols / 1700.0, 0.42, 0.72);
    const int titleY = std::max(27, panelHeight / 2 - 4);
    const int infoY = std::max(55, panelHeight - 13);

    cv::putText(image, title, cv::Point(18, titleY),
                cv::FONT_HERSHEY_SIMPLEX, titleScale,
                cv::Scalar(0, 255, 0), 2, cv::LINE_AA);

    std::ostringstream metrics;
    metrics << "frame=" << frameNumber
            << "  video_time=" << formatTimestamp(sourceTimestampMs)
            << "  process=" << std::fixed << std::setprecision(2)
            << processingMs << " ms"
            << "  throughput=" << std::setprecision(1)
            << processingFps << " FPS";

    cv::putText(image, metrics.str(), cv::Point(18, infoY),
                cv::FONT_HERSHEY_SIMPLEX, infoScale,
                cv::Scalar(230, 230, 230), 1, cv::LINE_AA);
}

cv::Mat makeProcessingPreview(const cv::Mat& frame,
                              const LaneDetectionResult& result,
                              PreviewMode mode,
                              std::size_t frameNumber,
                              double sourceTimestampMs,
                              double processingMs,
                              double processingFps) {
    cv::Mat preview;
    switch (mode) {
        case PreviewMode::Original:
            preview = frame.clone();
            break;
        case PreviewMode::Edges:
            preview = toBgr(result.edgeImage);
            break;
        case PreviewMode::RoiEdges:
            preview = toBgr(result.roiImage);
            break;
    }

    drawLiveMetrics(preview, previewModeName(mode), frameNumber,
                    sourceTimestampMs, processingMs, processingFps);
    return preview;
}

cv::Mat makeDetectionPreview(const LaneDetectionResult& result,
                             std::size_t frameNumber,
                             double sourceTimestampMs,
                             double processingMs,
                             double processingFps) {
    cv::Mat preview = result.annotatedFrame.clone();

    // Put timing evidence at the bottom because LaneDetector already uses the
    // top-left area for warning state and confidence.
    const int barHeight = std::max(38, preview.rows / 22);
    cv::Mat overlay = preview.clone();
    cv::rectangle(overlay,
                  cv::Point(0, std::max(0, preview.rows - barHeight)),
                  cv::Point(preview.cols - 1, preview.rows - 1),
                  cv::Scalar(0, 0, 0), cv::FILLED);
    cv::addWeighted(overlay, 0.68, preview, 0.32, 0.0, preview);

    std::ostringstream text;
    text << "SYNCHRONIZED RESULT  |  frame=" << frameNumber
         << "  video_time=" << formatTimestamp(sourceTimestampMs)
         << "  process=" << std::fixed << std::setprecision(2)
         << processingMs << " ms"
         << "  throughput=" << std::setprecision(1)
         << processingFps << " FPS";

    const double scale = std::clamp(preview.cols / 1700.0, 0.42, 0.72);
    cv::putText(preview, text.str(),
                cv::Point(18, preview.rows - std::max(10, barHeight / 4)),
                cv::FONT_HERSHEY_SIMPLEX, scale,
                cv::Scalar(230, 230, 230), 1, cv::LINE_AA);
    return preview;
}

void drawVehicleDetections(cv::Mat& image,
                           const std::vector<VehicleDetection>& detections) {
    for (const VehicleDetection& detection : detections) {
        const cv::Scalar color(255, 220, 0);
        cv::rectangle(image, detection.box, color, 2, cv::LINE_AA);

        std::ostringstream label;
        label << VehicleDetector::className(detection.classId) << ' '
              << std::fixed << std::setprecision(2) << detection.confidence;
        const std::string text = label.str();
        int baseline = 0;
        const cv::Size textSize = cv::getTextSize(
            text, cv::FONT_HERSHEY_SIMPLEX, 0.55, 1, &baseline);
        const int textY = std::max(textSize.height + 4, detection.box.y);
        cv::rectangle(image,
                      cv::Point(detection.box.x, textY - textSize.height - 5),
                      cv::Point(detection.box.x + textSize.width + 6, textY + 2),
                      color, cv::FILLED);
        cv::putText(image, text, cv::Point(detection.box.x + 3, textY - 3),
                    cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(20, 20, 20),
                    1, cv::LINE_AA);
    }
}

void initializeWindows(const cv::Size& frameSize) {
    constexpr const char* kProcessingWindow = "1 - Frame Processing";
    constexpr const char* kResultWindow = "2 - Lane Detection Result";

    cv::namedWindow(kProcessingWindow, cv::WINDOW_NORMAL);
    cv::namedWindow(kResultWindow, cv::WINDOW_NORMAL);

    const int displayWidth = std::min(820, frameSize.width);
    const int displayHeight = std::max(
        300, static_cast<int>(std::lround(
                 displayWidth * frameSize.height /
                 static_cast<double>(std::max(1, frameSize.width)))));

    cv::resizeWindow(kProcessingWindow, displayWidth, displayHeight);
    cv::resizeWindow(kResultWindow, displayWidth, displayHeight);

    // This is supported on Windows and makes the synchronized pair obvious.
    cv::moveWindow(kProcessingWindow, 20, 40);
    cv::moveWindow(kResultWindow, displayWidth + 55, 40);
}
}  // namespace

int main(int argc, char** argv) {
    const std::optional<Options> parsed = parseOptions(argc, argv);
    if (!parsed.has_value()) {
        printUsage(argv[0]);
        return 2;
    }
    Options options = *parsed;

    cv::VideoCapture capture;
    const bool cameraInput = isCameraIndex(options.input);
    if (cameraInput) {
        capture.open(std::stoi(options.input));
    } else {
        capture.open(options.input);
    }

    if (!capture.isOpened()) {
        std::cerr << "Failed to open input: " << options.input << '\n';
        return 1;
    }

    double fps = capture.get(cv::CAP_PROP_FPS);
    if (!std::isfinite(fps) || fps < 1.0 || fps > 240.0) {
        fps = 25.0;
    }

    LaneDetector detector;
    std::optional<AsyncVehicleDetector> vehicleDetector;
    VehicleTracker vehicleTracker;
    std::uint64_t latestVehicleSnapshot = 0;
    if (options.vehicleDetectionEnabled) {
        vehicleDetector.emplace(options.vehicleModel);
        if (!vehicleDetector->isReady()) {
            std::cerr << "Vehicle model load failed: "
                      << vehicleDetector->error() << '\n';
            return 1;
        }
    }
    cv::VideoWriter writer;
    bool writerInitialized = false;
    bool windowsInitialized = false;
    std::size_t frameCount = 0;
    double smoothedProcessingFps = 0.0;

    const auto cameraStart = std::chrono::steady_clock::now();

    cv::Mat frame;
    while (capture.read(frame)) {
        const auto processingStart = std::chrono::steady_clock::now();
        LaneDetectionResult result = detector.process(frame);
        if (vehicleDetector.has_value()) {
            if (frameCount % static_cast<std::size_t>(options.vehicleDetectionInterval) == 0U) {
                vehicleDetector->submit(frame);
            }
            const VehicleDetectionSnapshot snapshot = vehicleDetector->latestSnapshot();
            if (snapshot.sequence != latestVehicleSnapshot) {
                vehicleTracker.reset(snapshot);
                latestVehicleSnapshot = snapshot.sequence;
            }
            vehicleTracker.track(frame);
            drawVehicleDetections(result.annotatedFrame, vehicleTracker.detections());
        }
        const auto processingEnd = std::chrono::steady_clock::now();

        if (result.annotatedFrame.empty()) {
            continue;
        }

        const double processingMs =
            std::chrono::duration<double, std::milli>(processingEnd - processingStart)
                .count();
        const double instantaneousProcessingFps =
            processingMs > 0.001 ? 1000.0 / processingMs : 0.0;
        smoothedProcessingFps = smoothedProcessingFps <= 0.0
                                    ? instantaneousProcessingFps
                                    : 0.12 * instantaneousProcessingFps +
                                          0.88 * smoothedProcessingFps;

        ++frameCount;

        double sourceTimestampMs = 0.0;
        if (cameraInput) {
            sourceTimestampMs =
                std::chrono::duration<double, std::milli>(processingEnd - cameraStart)
                    .count();
        } else {
            sourceTimestampMs = capture.get(cv::CAP_PROP_POS_MSEC);
        }

        if (!options.output.empty() && !writerInitialized) {
            writer.open(options.output, chooseFourcc(options.output), fps,
                        result.annotatedFrame.size(), true);
            if (!writer.isOpened()) {
                std::cerr << "Failed to open output video: "
                          << options.output << '\n';
                return 1;
            }
            writerInitialized = true;
        }

        if (writerInitialized) {
            // Keep the exported video clean; live proof metrics are display-only.
            writer.write(result.annotatedFrame);
        }

        if (!options.noDisplay) {
            if (!windowsInitialized) {
                initializeWindows(frame.size());
                windowsInitialized = true;
            }

            cv::Mat processingPreview = makeProcessingPreview(
                frame, result, options.previewMode, frameCount,
                sourceTimestampMs, processingMs, smoothedProcessingFps);
            cv::Mat detectionPreview = makeDetectionPreview(
                result, frameCount, sourceTimestampMs,
                processingMs, smoothedProcessingFps);

            cv::imshow("1 - Frame Processing", processingPreview);
            cv::imshow("2 - Lane Detection Result", detectionPreview);

            // Compensate for processing time so file playback stays close to the
            // source frame rate instead of adding a full frame delay afterwards.
            const int targetFrameMs =
                cameraInput ? 1
                            : std::max(1, static_cast<int>(
                                              std::lround(1000.0 / fps)));
            const int delayMs = cameraInput
                                    ? 1
                                    : std::max(1, targetFrameMs -
                                                      static_cast<int>(
                                                          std::lround(processingMs)));
            const int key = cv::waitKey(delayMs) & 0xff;
            if (key == 27 || key == 'q' || key == 'Q') {
                break;
            }
            if (key == 'v' || key == 'V') {
                options.previewMode = nextPreviewMode(options.previewMode);
                std::cout << "Preview mode: "
                          << previewModeName(options.previewMode) << '\n';
            } else if (key == 'o' || key == 'O') {
                options.previewMode = PreviewMode::Original;
            } else if (key == 'e' || key == 'E') {
                options.previewMode = PreviewMode::Edges;
            } else if (key == 'r' || key == 'R') {
                options.previewMode = PreviewMode::RoiEdges;
            }
        }
    }

    capture.release();
    writer.release();
    if (!options.noDisplay) {
        cv::destroyAllWindows();
    }

    std::cout << "Processed " << frameCount << " frames";
    if (!options.output.empty()) {
        std::cout << ", output: " << options.output;
    }
    std::cout << '\n';
    return 0;
}
