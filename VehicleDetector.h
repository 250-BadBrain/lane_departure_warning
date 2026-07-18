#pragma once

#include <opencv2/core.hpp>
#include <opencv2/dnn.hpp>

#include <string>
#include <cstdint>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

struct VehicleDetection {
    cv::Rect box;
    float confidence = 0.0F;
    int classId = -1;
};

struct VehicleDetectionSnapshot {
    std::vector<VehicleDetection> detections;
    cv::Mat sourceFrame;
    std::uint64_t sequence = 0;
};

class VehicleDetector {
public:
    explicit VehicleDetector(const std::string& modelPath,
                             float confidenceThreshold = 0.45F,
                             float nmsThreshold = 0.45F);

    bool isReady() const;
    const std::string& error() const;
    std::vector<VehicleDetection> detect(const cv::Mat& frame);

    static const char* className(int classId);

private:
    static constexpr int kInputSize = 640;

    cv::dnn::Net network_;
    float confidenceThreshold_;
    float nmsThreshold_;
    std::string error_;
};

// Runs expensive DNN inference away from the video and lane-processing thread.
// A new submitted frame replaces an older pending frame, avoiding a backlog.
class AsyncVehicleDetector {
public:
    explicit AsyncVehicleDetector(const std::string& modelPath,
                                  float confidenceThreshold = 0.45F,
                                  float nmsThreshold = 0.45F);
    ~AsyncVehicleDetector();

    AsyncVehicleDetector(const AsyncVehicleDetector&) = delete;
    AsyncVehicleDetector& operator=(const AsyncVehicleDetector&) = delete;

    bool isReady() const;
    const std::string& error() const;
    void submit(const cv::Mat& frame);
    VehicleDetectionSnapshot latestSnapshot() const;

private:
    void workerLoop();

    VehicleDetector detector_;
    std::thread worker_;
    mutable std::mutex mutex_;
    std::condition_variable workAvailable_;
    bool stopping_ = false;
    bool framePending_ = false;
    cv::Mat pendingFrame_;
    VehicleDetectionSnapshot latestSnapshot_;
};

// Cheap per-frame optical-flow tracker. DNN detections periodically reset the
// tracks, while this class moves their boxes on every video frame.
class VehicleTracker {
public:
    void reset(const VehicleDetectionSnapshot& snapshot);
    void track(const cv::Mat& frame);
    std::vector<VehicleDetection> detections() const;

private:
    struct Track {
        VehicleDetection detection;
        std::vector<cv::Point2f> points;
    };

    cv::Mat previousGray_;
    std::vector<Track> tracks_;

    static std::vector<cv::Point2f> makeFeatures(const cv::Mat& gray,
                                                  const cv::Rect& box);
};
