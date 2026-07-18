#pragma once

#include <opencv2/core.hpp>

#include <optional>
#include <string>
#include <vector>

struct LaneDetectorConfig {
    // ROI trapezoid, all values are normalized to image width/height.
    double roiTopY = 0.58;
    double roiTopLeftX = 0.42;
    double roiTopRightX = 0.58;
    double roiBottomLeftX = 0.06;
    double roiBottomRightX = 0.94;

    int cannyLow = 60;
    int cannyHigh = 180;
    bool adaptiveCanny = true;
    double cannyMedianScale = 0.66;
    double cannyHighScale = 1.33;
    double minAbsSlope = 0.45;

    // Local contrast normalization and morphology make markings more visible
    // under glare while suppressing small, high-frequency gravel texture.
    double claheClipLimit = 3.0;
    int adaptiveBlockSize = 31;
    int adaptiveThresholdBias = -6;
    int textureOpenKernel = 3;

    // Dense pixel tracking follows the observed paint instead of extrapolating
    // from a few Hough segment endpoints.
    int slidingWindowCount = 12;
    int slidingWindowHalfWidth = 55;
    int minimumPixelsPerWindow = 18;
    double seedBandHeightRatio = 0.16;
    double leftSeedXRatio = 0.27;
    double rightSeedXRatio = 0.73;

    // Exponential moving average: larger = follows new observations faster.
    double smoothingAlpha = 0.45;
    int maxMissedFrames = 3;
    double maxTrackJumpRatio = 0.12;
    int sustainedMotionFrames = 3;
    int departureConfirmFrames = 3;
    int departureClearFrames = 3;
    double minimumColorSupport = 0.18;
    double trackSearchBandRatio = 0.08;
    int minimumStripeWidthPixels = 3;
    bool dynamicRoi = true;
    double dynamicRoiMarginRatio = 0.10;

    // Offset is normalized by half of the detected lane width.
    // 0.35 means the camera center moved 35% of the center-to-boundary distance.
    double departureThreshold = 0.35;
    double minimumWarningConfidence = 0.62;

    // Compensates for a camera that is not mounted at the vehicle center.
    // Positive values move the assumed vehicle center to the right.
    double cameraCenterOffsetRatio = 0.0;
};

enum class LaneState {
    NoLane,
    PartialLane,
    Tracking,
    DepartingLeft,
    DepartingRight
};

struct LaneDetectionResult {
    cv::Mat annotatedFrame;
    cv::Mat edgeImage;
    cv::Mat roiImage;

    LaneState state = LaneState::NoLane;
    bool leftObserved = false;
    bool rightObserved = false;
    double normalizedOffset = 0.0;
    double confidence = 0.0;
    std::string message;
};

class LaneDetector {
public:
    explicit LaneDetector(LaneDetectorConfig config = {});

    LaneDetectionResult process(const cv::Mat& frame);
    void reset();

private:
    struct CurveModel {
        // Normalized quadratic: x / width = a*(y / height)^2 +
        // b*(y / height) + c.  Normalization avoids resolution-specific fits.
        double a = 0.0;
        double b = 0.0;
        double c = 0.0;
        int missedFrames = 0;
        int inlierCount = 0;
        int sampleCount = 0;
        double meanResidual = 1.0;
        double lastMotion = 0.0;
        int consistentMotionFrames = 0;
    };

    struct Observation {
        std::optional<CurveModel> left;
        std::optional<CurveModel> right;
        int leftSegmentCount = 0;
        int rightSegmentCount = 0;
    };

    LaneDetectorConfig config_;
    std::optional<CurveModel> leftTrack_;
    std::optional<CurveModel> rightTrack_;
    LaneState latchedState_ = LaneState::Tracking;
    int departureEvidenceFrames_ = 0;
    int recoveryEvidenceFrames_ = 0;
    mutable cv::Mat laneColorSupport_;

    cv::Mat buildLaneFeatures(const cv::Mat& frame) const;
    cv::Mat applyRegionOfInterest(const cv::Mat& image) const;
    Observation detectLineObservations(const cv::Mat& roiEdges) const;
    std::vector<cv::Point> collectLanePixels(const cv::Mat& roiEdges,
                                             bool leftSide) const;

    static std::optional<CurveModel> fitCurveModel(
        const std::vector<cv::Point>& points, const cv::Size& imageSize);
    static std::optional<CurveModel> fitStraightModel(
        const std::vector<cv::Vec4i>& segments, const cv::Size& imageSize);
    void updateTrack(std::optional<CurveModel>& track,
                     const std::optional<CurveModel>& observation);

    static double xAtY(const CurveModel& curve, double y,
                       const cv::Size& imageSize);
    static cv::Point clippedPoint(double x, double y, const cv::Size& size);
    static std::string stateText(LaneState state);
};
