#include "VehicleDetector.h"

#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <sstream>

namespace {
constexpr std::array<int, 4> kVehicleClassIds{2, 3, 5, 7};
constexpr int kModelInputSize = 640;

bool isVehicleClass(int classId) {
    return std::find(kVehicleClassIds.begin(), kVehicleClassIds.end(), classId) !=
           kVehicleClassIds.end();
}

cv::Mat letterbox(const cv::Mat& frame, float& scale, int& padX, int& padY) {
    scale = std::min(kModelInputSize / static_cast<float>(frame.cols),
                     kModelInputSize / static_cast<float>(frame.rows));
    const int resizedWidth = std::max(1, static_cast<int>(std::round(frame.cols * scale)));
    const int resizedHeight = std::max(1, static_cast<int>(std::round(frame.rows * scale)));
    padX = (kModelInputSize - resizedWidth) / 2;
    padY = (kModelInputSize - resizedHeight) / 2;

    cv::Mat resized;
    cv::resize(frame, resized, cv::Size(resizedWidth, resizedHeight));
    cv::Mat padded(kModelInputSize, kModelInputSize, frame.type(),
                   cv::Scalar(114, 114, 114));
    resized.copyTo(padded(cv::Rect(padX, padY, resizedWidth, resizedHeight)));
    return padded;
}
}  // namespace

VehicleDetector::VehicleDetector(const std::string& modelPath,
                                 float confidenceThreshold,
                                 float nmsThreshold)
    : confidenceThreshold_(confidenceThreshold), nmsThreshold_(nmsThreshold) {
    try {
        network_ = cv::dnn::readNetFromONNX(modelPath);
        if (network_.empty()) {
            error_ = "OpenCV returned an empty network for: " + modelPath;
        }
    } catch (const cv::Exception& exception) {
        error_ = exception.what();
    }
}

bool VehicleDetector::isReady() const {
    return error_.empty() && !network_.empty();
}

const std::string& VehicleDetector::error() const {
    return error_;
}

std::vector<VehicleDetection> VehicleDetector::detect(const cv::Mat& frame) {
    if (!isReady() || frame.empty() || frame.cols <= 0 || frame.rows <= 0) {
        return {};
    }

    float scale = 1.0F;
    int padX = 0;
    int padY = 0;
    const cv::Mat input = letterbox(frame, scale, padX, padY);
    const cv::Mat blob = cv::dnn::blobFromImage(input, 1.0 / 255.0,
                                                 cv::Size(kInputSize, kInputSize),
                                                 cv::Scalar(), true, false, CV_32F);

    cv::Mat output;
    try {
        network_.setInput(blob);
        output = network_.forward();
    } catch (const cv::Exception& exception) {
        error_ = exception.what();
        return {};
    }

    if (output.empty() || output.total() != 84U * 8400U) {
        std::ostringstream message;
        message << "Unexpected YOLO output shape; expected 1x84x8400, got dims="
                << output.dims << ", elements=" << output.total();
        error_ = message.str();
        return {};
    }

    cv::Mat predictions = output.reshape(1, 84).t();
    std::vector<cv::Rect> boxes;
    std::vector<float> confidences;
    std::vector<int> classIds;
    boxes.reserve(predictions.rows);

    for (int row = 0; row < predictions.rows; ++row) {
        const float* values = predictions.ptr<float>(row);
        int classId = 0;
        float confidence = values[4];
        for (int classIndex = 1; classIndex < 80; ++classIndex) {
            if (values[4 + classIndex] > confidence) {
                confidence = values[4 + classIndex];
                classId = classIndex;
            }
        }
        if (confidence < confidenceThreshold_ || !isVehicleClass(classId)) {
            continue;
        }

        const float centerX = (values[0] - padX) / scale;
        const float centerY = (values[1] - padY) / scale;
        const float width = values[2] / scale;
        const float height = values[3] / scale;
        const int left = std::max(0, static_cast<int>(std::floor(centerX - width / 2.0F)));
        const int top = std::max(0, static_cast<int>(std::floor(centerY - height / 2.0F)));
        const int right = std::min(frame.cols, static_cast<int>(std::ceil(centerX + width / 2.0F)));
        const int bottom = std::min(frame.rows, static_cast<int>(std::ceil(centerY + height / 2.0F)));
        if (right <= left || bottom <= top) {
            continue;
        }
        boxes.emplace_back(left, top, right - left, bottom - top);
        confidences.push_back(confidence);
        classIds.push_back(classId);
    }

    std::vector<int> indices;
    cv::dnn::NMSBoxes(boxes, confidences, confidenceThreshold_, nmsThreshold_, indices);
    std::vector<VehicleDetection> detections;
    detections.reserve(indices.size());
    for (const int index : indices) {
        detections.push_back({boxes[index], confidences[index], classIds[index]});
    }
    return detections;
}

const char* VehicleDetector::className(int classId) {
    switch (classId) {
        case 2:
            return "car";
        case 3:
            return "motorcycle";
        case 5:
            return "bus";
        case 7:
            return "truck";
        default:
            return "vehicle";
    }
}

AsyncVehicleDetector::AsyncVehicleDetector(const std::string& modelPath,
                                           float confidenceThreshold,
                                           float nmsThreshold)
    : detector_(modelPath, confidenceThreshold, nmsThreshold) {
    if (detector_.isReady()) {
        worker_ = std::thread(&AsyncVehicleDetector::workerLoop, this);
    }
}

AsyncVehicleDetector::~AsyncVehicleDetector() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stopping_ = true;
    }
    workAvailable_.notify_one();
    if (worker_.joinable()) {
        worker_.join();
    }
}

bool AsyncVehicleDetector::isReady() const {
    return detector_.isReady();
}

const std::string& AsyncVehicleDetector::error() const {
    return detector_.error();
}

void AsyncVehicleDetector::submit(const cv::Mat& frame) {
    if (!detector_.isReady() || frame.empty()) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        pendingFrame_ = frame.clone();
        framePending_ = true;
    }
    workAvailable_.notify_one();
}

VehicleDetectionSnapshot AsyncVehicleDetector::latestSnapshot() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return latestSnapshot_;
}

void AsyncVehicleDetector::workerLoop() {
    while (true) {
        cv::Mat frame;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            workAvailable_.wait(lock, [this] { return stopping_ || framePending_; });
            if (stopping_) {
                return;
            }
            frame = pendingFrame_;
            pendingFrame_.release();
            framePending_ = false;
        }

        std::vector<VehicleDetection> detections = detector_.detect(frame);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            latestSnapshot_.detections = std::move(detections);
            latestSnapshot_.sourceFrame = frame;
            ++latestSnapshot_.sequence;
        }
    }
}

std::vector<cv::Point2f> VehicleTracker::makeFeatures(const cv::Mat& gray,
                                                       const cv::Rect& box) {
    const cv::Rect imageBounds(0, 0, gray.cols, gray.rows);
    const cv::Rect clipped = box & imageBounds;
    if (clipped.width < 8 || clipped.height < 8) {
        return {};
    }
    std::vector<cv::Point2f> points;
    cv::goodFeaturesToTrack(gray(clipped), points, 40, 0.01, 4.0);
    for (cv::Point2f& point : points) {
        point += cv::Point2f(static_cast<float>(clipped.x),
                             static_cast<float>(clipped.y));
    }
    return points;
}

void VehicleTracker::reset(const VehicleDetectionSnapshot& snapshot) {
    tracks_.clear();
    previousGray_.release();
    if (snapshot.sourceFrame.empty()) {
        return;
    }
    cv::cvtColor(snapshot.sourceFrame, previousGray_, cv::COLOR_BGR2GRAY);
    for (const VehicleDetection& detection : snapshot.detections) {
        Track track;
        track.detection = detection;
        track.points = makeFeatures(previousGray_, detection.box);
        tracks_.push_back(std::move(track));
    }
}

void VehicleTracker::track(const cv::Mat& frame) {
    if (previousGray_.empty() || frame.empty() || tracks_.empty()) {
        return;
    }
    cv::Mat currentGray;
    cv::cvtColor(frame, currentGray, cv::COLOR_BGR2GRAY);

    const cv::Rect imageBounds(0, 0, currentGray.cols, currentGray.rows);
    for (Track& track : tracks_) {
        if (track.points.size() < 4U) {
            track.points = makeFeatures(previousGray_, track.detection.box);
        }
        if (track.points.size() < 4U) {
            continue;
        }

        std::vector<cv::Point2f> nextPoints;
        std::vector<unsigned char> status;
        std::vector<float> errors;
        cv::calcOpticalFlowPyrLK(previousGray_, currentGray, track.points,
                                 nextPoints, status, errors);

        std::vector<float> dx;
        std::vector<float> dy;
        std::vector<cv::Point2f> validPoints;
        for (std::size_t index = 0; index < status.size(); ++index) {
            if (status[index] == 0 || errors[index] > 30.0F) {
                continue;
            }
            dx.push_back(nextPoints[index].x - track.points[index].x);
            dy.push_back(nextPoints[index].y - track.points[index].y);
            validPoints.push_back(nextPoints[index]);
        }
        if (validPoints.size() < 4U) {
            track.points.clear();
            continue;
        }

        const std::size_t middle = dx.size() / 2U;
        std::nth_element(dx.begin(), dx.begin() + middle, dx.end());
        std::nth_element(dy.begin(), dy.begin() + middle, dy.end());
        cv::Rect moved = track.detection.box + cv::Point(
            static_cast<int>(std::lround(dx[middle])),
            static_cast<int>(std::lround(dy[middle])));
        moved &= imageBounds;
        if (moved.width > 0 && moved.height > 0) {
            track.detection.box = moved;
        }
        track.points = std::move(validPoints);
    }
    previousGray_ = currentGray;
}

std::vector<VehicleDetection> VehicleTracker::detections() const {
    std::vector<VehicleDetection> result;
    result.reserve(tracks_.size());
    for (const Track& track : tracks_) {
        result.push_back(track.detection);
    }
    return result;
}
