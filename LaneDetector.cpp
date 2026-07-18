#include "LaneDetector.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <numeric>
#include <sstream>

LaneDetector::LaneDetector(LaneDetectorConfig config) : config_(config) {}

void LaneDetector::reset() {
    leftTrack_.reset();
    rightTrack_.reset();
    latchedState_ = LaneState::Tracking;
    departureEvidenceFrames_ = 0;
    recoveryEvidenceFrames_ = 0;
}

cv::Mat LaneDetector::buildLaneFeatures(const cv::Mat& frame) const {
    // CLAHE keeps lane paint distinguishable when a part of the image is
    // overexposed, unlike a single global brightness threshold.
    cv::Mat lab;
    cv::cvtColor(frame, lab, cv::COLOR_BGR2Lab);
    std::vector<cv::Mat> labChannels;
    cv::split(lab, labChannels);
    cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(
        std::max(0.1, config_.claheClipLimit), cv::Size(8, 8));
    cv::Mat normalizedL;
    clahe->apply(labChannels[0], normalizedL);

    cv::Mat hls;
    cv::cvtColor(frame, hls, cv::COLOR_BGR2HLS);

    cv::Mat whiteMask;
    cv::Mat yellowMask;
    cv::inRange(hls, cv::Scalar(0, 175, 0), cv::Scalar(180, 255, 150), whiteMask);
    cv::inRange(hls, cv::Scalar(10, 70, 70), cv::Scalar(45, 255, 255), yellowMask);

    cv::Mat laneColorMask;
    cv::bitwise_or(whiteMask, yellowMask, laneColorMask);

    int blockSize = std::max(3, config_.adaptiveBlockSize | 1);
    cv::Mat brightMask;
    cv::adaptiveThreshold(normalizedL, brightMask, 255,
                          cv::ADAPTIVE_THRESH_GAUSSIAN_C, cv::THRESH_BINARY,
                          blockSize, config_.adaptiveThresholdBias);

    cv::Mat blurred;
    cv::GaussianBlur(normalizedL, blurred, cv::Size(5, 5), 0.0);
    cv::Mat edges;
    int cannyLow = config_.cannyLow;
    int cannyHigh = config_.cannyHigh;
    if (config_.adaptiveCanny) {
        int histogram[256]{};
        for (int row = 0; row < blurred.rows; ++row) {
            const uchar* values = blurred.ptr<uchar>(row);
            for (int column = 0; column < blurred.cols; ++column) ++histogram[values[column]];
        }
        const int target = blurred.rows * blurred.cols / 2;
        int cumulative = 0;
        int median = 0;
        for (; median < 256; ++median) {
            cumulative += histogram[median];
            if (cumulative >= target) break;
        }
        cannyLow = std::clamp(static_cast<int>(median * config_.cannyMedianScale), 20, 180);
        cannyHigh = std::clamp(static_cast<int>(median * config_.cannyHighScale),
                               cannyLow + 20, 240);
    }
    cv::Canny(blurred, edges, cannyLow, cannyHigh);

    cv::Mat gradX16, gradientMask;
    cv::Sobel(blurred, gradX16, CV_16S, 1, 0, 3);
    cv::Mat absGradX;
    cv::convertScaleAbs(gradX16, absGradX);
    cv::threshold(absGradX, gradientMask, 45, 255, cv::THRESH_BINARY);

    cv::Mat appearanceMask;
    cv::bitwise_or(laneColorMask, brightMask, appearanceMask);
    cv::dilate(appearanceMask, appearanceMask,
               cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5)));

    // Keep a stricter white/yellow support map for line scoring. Bright road
    // shoulders may pass the adaptive brightness gate, but should not win over
    // actual painted marking evidence.
    cv::dilate(laneColorMask, laneColorSupport_,
               cv::getStructuringElement(cv::MORPH_RECT, cv::Size(9, 9)));

    // A feature must have both marking-like appearance and edge/gradient
    // evidence. This eliminates much of the random texture on gravel roads.
    cv::Mat edgeEvidence;
    cv::bitwise_or(edges, gradientMask, edgeEvidence);
    cv::Mat features;
    cv::bitwise_and(edgeEvidence, appearanceMask, features);

    const int openKernel = std::max(1, config_.textureOpenKernel | 1);
    cv::morphologyEx(features, features, cv::MORPH_OPEN,
                     cv::getStructuringElement(cv::MORPH_RECT,
                                               cv::Size(openKernel, openKernel)));
    cv::morphologyEx(features, features, cv::MORPH_CLOSE,
                     cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 9)));

    return features;
}

cv::Mat LaneDetector::applyRegionOfInterest(const cv::Mat& image) const {
    cv::Mat mask = cv::Mat::zeros(image.size(), CV_8UC1);
    const int w = image.cols;
    const int h = image.rows;

    std::vector<cv::Point> polygon{
        cv::Point(static_cast<int>(config_.roiBottomLeftX * w), h - 1),
        cv::Point(static_cast<int>(config_.roiTopLeftX * w),
                  static_cast<int>(config_.roiTopY * h)),
        cv::Point(static_cast<int>(config_.roiTopRightX * w),
                  static_cast<int>(config_.roiTopY * h)),
        cv::Point(static_cast<int>(config_.roiBottomRightX * w), h - 1),
    };

    if (config_.dynamicRoi && leftTrack_.has_value() && rightTrack_.has_value() &&
        leftTrack_->missedFrames == 0 && rightTrack_->missedFrames == 0) {
        const double topY = config_.roiTopY * h;
        const double margin = config_.dynamicRoiMarginRatio * w;
        const double leftBottom = xAtY(*leftTrack_, h - 1.0, image.size());
        const double rightBottom = xAtY(*rightTrack_, h - 1.0, image.size());
        const double leftTop = xAtY(*leftTrack_, topY, image.size());
        const double rightTop = xAtY(*rightTrack_, topY, image.size());
        if (rightBottom - leftBottom > w * 0.18 && rightTop - leftTop > w * 0.04) {
            polygon = {
                clippedPoint(leftBottom - margin, h - 1.0, image.size()),
                clippedPoint(leftTop - margin * 0.55, topY, image.size()),
                clippedPoint(rightTop + margin * 0.55, topY, image.size()),
                clippedPoint(rightBottom + margin, h - 1.0, image.size()),
            };
        }
    }

    cv::fillConvexPoly(mask, polygon, cv::Scalar(255), cv::LINE_AA);

    cv::Mat output;
    cv::bitwise_and(image, mask, output);
    return output;
}

LaneDetector::Observation LaneDetector::detectLineObservations(
    const cv::Mat& roiEdges) const {
    Observation observation;
    std::vector<cv::Vec4i> segments;
    const int minLineLength = std::max(20, roiEdges.cols / 25);
    const int maxLineGap = std::max(15, roiEdges.cols / 60);
    cv::HoughLinesP(roiEdges, segments, 1.0, CV_PI / 180.0, 25,
                    minLineLength, maxLineGap);

    std::vector<cv::Vec4i> leftSegments;
    std::vector<cv::Vec4i> rightSegments;
    const double centerX = roiEdges.cols * 0.5;
    for (const cv::Vec4i& segment : segments) {
        const double dx = segment[2] - segment[0];
        const double dy = segment[3] - segment[1];
        if (std::abs(dx) < 1e-6) continue;
        const double slope = dy / dx;
        if (!std::isfinite(slope) || std::abs(slope) < config_.minAbsSlope) continue;

        const double midpointX = (segment[0] + segment[2]) * 0.5;
        double colorSupport = 1.0;
        if (!laneColorSupport_.empty() && laneColorSupport_.size() == roiEdges.size()) {
            cv::LineIterator iterator(laneColorSupport_,
                                      cv::Point(segment[0], segment[1]),
                                      cv::Point(segment[2], segment[3]), 8);
            int supported = 0;
            for (int index = 0; index < iterator.count; ++index, ++iterator) {
                if (**iterator > 0) ++supported;
            }
            colorSupport = supported / static_cast<double>(std::max(1, iterator.count));
        }
        if (colorSupport < config_.minimumColorSupport) continue;
        // A painted marking has support across a narrow strip perpendicular to
        // its edge. A road-surface transition is usually a single supported
        // edge, even when it is bright.
        if (!laneColorSupport_.empty()) {
            const double length = std::hypot(dx, dy);
            const double normalX = -dy / length;
            const double normalY = dx / length;
            cv::LineIterator stripeIterator(laneColorSupport_,
                                            cv::Point(segment[0], segment[1]),
                                            cv::Point(segment[2], segment[3]), 8);
            int stripeSamples = 0;
            int stripLikeSamples = 0;
            for (int index = 0; index < stripeIterator.count; ++index, ++stripeIterator) {
                if (index % 4 != 0) continue;
                const cv::Point point = stripeIterator.pos();
                int supportWidth = 0;
                for (int offset = -5; offset <= 5; ++offset) {
                    const int x = std::clamp(static_cast<int>(std::lround(point.x + normalX * offset)),
                                             0, laneColorSupport_.cols - 1);
                    const int y = std::clamp(static_cast<int>(std::lround(point.y + normalY * offset)),
                                             0, laneColorSupport_.rows - 1);
                    if (laneColorSupport_.at<uchar>(y, x) > 0) ++supportWidth;
                }
                ++stripeSamples;
                if (supportWidth >= config_.minimumStripeWidthPixels) ++stripLikeSamples;
            }
            if (stripLikeSamples < stripeSamples * 0.45) continue;
        }
        const std::optional<CurveModel>& prediction =
            slope < 0.0 ? leftTrack_ : rightTrack_;
        if (prediction.has_value() &&
            prediction->missedFrames <= config_.maxMissedFrames) {
            const double predictedX = xAtY(*prediction, (segment[1] + segment[3]) * 0.5,
                                           roiEdges.size());
            if (std::abs(midpointX - predictedX) >
                roiEdges.cols * config_.trackSearchBandRatio) {
                continue;
            }
        }
        if (slope < 0.0 && midpointX < centerX) {
            leftSegments.push_back(segment);
        } else if (slope > 0.0 && midpointX > centerX) {
            rightSegments.push_back(segment);
        }
    }

    observation.leftSegmentCount = static_cast<int>(leftSegments.size());
    observation.rightSegmentCount = static_cast<int>(rightSegments.size());
    observation.left = fitStraightModel(leftSegments, roiEdges.size());
    observation.right = fitStraightModel(rightSegments, roiEdges.size());
    return observation;
}

std::optional<LaneDetector::CurveModel> LaneDetector::fitStraightModel(
    const std::vector<cv::Vec4i>& segments, const cv::Size& imageSize) {
    if (segments.empty() || imageSize.width <= 0 || imageSize.height <= 0) {
        return std::nullopt;
    }

    std::vector<cv::Vec4i> inlierSegments = segments;
    if (segments.size() >= 3) {
        double bestScore = -1.0;
        std::vector<cv::Vec4i> bestInliers;
        const double threshold = imageSize.width * 0.035;
        for (const cv::Vec4i& hypothesis : segments) {
            const double dy = hypothesis[3] - hypothesis[1];
            if (std::abs(dy) < 1e-6) continue;
            const double slope = (hypothesis[2] - hypothesis[0]) / dy;
            const double intercept = hypothesis[0] - slope * hypothesis[1];
            std::vector<cv::Vec4i> inliers;
            double score = 0.0;
            for (const cv::Vec4i& segment : segments) {
                const double error1 = std::abs(segment[0] - (slope * segment[1] + intercept));
                const double error2 = std::abs(segment[2] - (slope * segment[3] + intercept));
                if (std::max(error1, error2) <= threshold) {
                    inliers.push_back(segment);
                    score += std::hypot(segment[2] - segment[0], segment[3] - segment[1]);
                }
            }
            if (score > bestScore) { bestScore = score; bestInliers.swap(inliers); }
        }
        if (bestInliers.size() >= 3) inlierSegments.swap(bestInliers);
    }

    std::vector<cv::Point> points;
    points.reserve(inlierSegments.size() * 2);
    for (const cv::Vec4i& segment : inlierSegments) {
        points.emplace_back(segment[0], segment[1]);
        points.emplace_back(segment[2], segment[3]);
    }

    cv::Vec4f line;
    cv::fitLine(points, line, cv::DIST_L1, 0.0, 0.01, 0.01);
    if (std::abs(line[1]) < 1e-6f) return std::nullopt;

    const double pixelSlope = line[0] / line[1];  // x = pixelSlope*y + intercept
    const double intercept = line[2] - pixelSlope * line[3];
    CurveModel model;
    model.a = 0.0;
    model.b = pixelSlope * imageSize.height / imageSize.width;
    model.c = intercept / imageSize.width;
    model.sampleCount = static_cast<int>(segments.size() * 2);
    model.inlierCount = static_cast<int>(points.size());
    double totalResidual = 0.0;
    for (const cv::Point& point : points) {
        totalResidual += std::abs(point.x - (pixelSlope * point.y + intercept)) /
                         imageSize.width;
    }
    model.meanResidual = totalResidual / points.size();
    return (std::isfinite(model.b) && std::isfinite(model.c))
               ? std::optional<CurveModel>(model)
               : std::nullopt;
}

std::vector<cv::Point> LaneDetector::collectLanePixels(const cv::Mat& roiEdges,
                                                        bool leftSide) const {
    if (roiEdges.empty() || roiEdges.type() != CV_8UC1) return {};

    const int width = roiEdges.cols;
    const int height = roiEdges.rows;
    // Use only the nearest image band for the initial seed. On a bend, a lane
    // marking crosses many columns over the entire lower half; collapsing that
    // whole region into one histogram destroys the actual bottom position.
    const int seedBandHeight = std::clamp(
        static_cast<int>(std::lround(height * config_.seedBandHeightRatio)),
        std::max(12, height / 12), std::max(12, height / 3));
    cv::Mat histogram;
    cv::reduce(roiEdges.rowRange(height - seedBandHeight, height), histogram, 0,
               cv::REDUCE_SUM, CV_32F);
    cv::GaussianBlur(histogram, histogram, cv::Size(15, 1), 0.0);

    // Restrict the seed to the expected lower left/right boundary areas. This
    // prevents central dashed-line fragments from becoming both boundaries.
    const int searchStart = leftSide ?
        std::max(0, static_cast<int>(std::lround(width * config_.roiBottomLeftX))) :
        std::max(0, static_cast<int>(std::lround(width * 0.52)));
    const int searchEnd = leftSide ?
        std::min(width, static_cast<int>(std::lround(width * 0.48))) :
        std::min(width, static_cast<int>(std::lround(width * config_.roiBottomRightX)));
    if (searchEnd <= searchStart) return {};

    const double expectedX = width * (leftSide ? config_.leftSeedXRatio
                                               : config_.rightSeedXRatio);
    int centerX = -1;
    double bestScore = 0.0;
    for (int x = searchStart; x < searchEnd; ++x) {
        const double evidence = histogram.at<float>(0, x);
        if (evidence <= 0.0) continue;
        // A weak positional prior breaks ties between the many columns of a
        // diagonal marking without overriding image evidence.
        const double distancePenalty = std::abs(x - expectedX) / width;
        const double score = evidence * (1.0 - 0.35 * distancePenalty);
        if (score > bestScore) {
            bestScore = score;
            centerX = x;
        }
    }
    if (centerX < 0) return {};

    const cv::Range side = leftSide ? cv::Range(0, width / 2)
                                    : cv::Range(width / 2, width);
    const int windowCount = std::max(4, config_.slidingWindowCount);
    const int windowHeight = std::max(1, height / windowCount);
    const int halfWidth = std::max(8, config_.slidingWindowHalfWidth);
    const int minPixels = std::max(3, config_.minimumPixelsPerWindow);
    std::vector<cv::Point> lanePixels;

    for (int level = 0; level < windowCount; ++level) {
        const int yHigh = height - level * windowHeight;
        const int yLow = level == windowCount - 1 ? 0 : yHigh - windowHeight;
        const int xLow = std::max(side.start, centerX - halfWidth);
        const int xHigh = std::min(side.end, centerX + halfWidth + 1);
        if (xHigh <= xLow || yHigh <= yLow) continue;

        const cv::Rect window(xLow, yLow, xHigh - xLow, yHigh - yLow);
        std::vector<cv::Point> localPixels;
        cv::findNonZero(roiEdges(window), localPixels);
        if (localPixels.empty()) continue;

        std::vector<int> xValues;
        xValues.reserve(localPixels.size());
        for (cv::Point point : localPixels) {
            point += window.tl();
            lanePixels.push_back(point);
            xValues.push_back(point.x);
        }

        // Median is insensitive to a few bright gravel pixels. Recentring only
        // after enough evidence prevents a single noisy level from steering it.
        if (static_cast<int>(xValues.size()) >= minPixels) {
            const std::size_t middle = xValues.size() / 2;
            std::nth_element(xValues.begin(), xValues.begin() + middle,
                             xValues.end());
            centerX = xValues[middle];
        }
    }
    return lanePixels;
}

std::optional<LaneDetector::CurveModel> LaneDetector::fitCurveModel(
    const std::vector<cv::Point>& points, const cv::Size& imageSize) {
    if (points.size() < 6 || imageSize.width <= 0 || imageSize.height <= 0) {
        return std::nullopt;
    }

    std::vector<cv::Point> inliers = points;
    CurveModel model;
    for (int pass = 0; pass < 2; ++pass) {
        cv::Mat design(static_cast<int>(inliers.size()), 3, CV_64F);
        cv::Mat values(static_cast<int>(inliers.size()), 1, CV_64F);
        for (std::size_t i = 0; i < inliers.size(); ++i) {
            const double y = inliers[i].y / static_cast<double>(imageSize.height);
            design.at<double>(static_cast<int>(i), 0) = y * y;
            design.at<double>(static_cast<int>(i), 1) = y;
            design.at<double>(static_cast<int>(i), 2) = 1.0;
            values.at<double>(static_cast<int>(i), 0) =
                inliers[i].x / static_cast<double>(imageSize.width);
        }
        cv::Mat coefficients;
        if (!cv::solve(design, values, coefficients, cv::DECOMP_SVD)) {
            return std::nullopt;
        }
        model.a = coefficients.at<double>(0, 0);
        model.b = coefficients.at<double>(1, 0);
        model.c = coefficients.at<double>(2, 0);

        std::vector<double> residuals;
        residuals.reserve(inliers.size());
        for (const cv::Point& point : inliers) {
            const double y = point.y / static_cast<double>(imageSize.height);
            const double estimate = model.a * y * y + model.b * y + model.c;
            residuals.push_back(std::abs(point.x / static_cast<double>(imageSize.width) - estimate));
        }
        const double meanResidual = std::accumulate(residuals.begin(), residuals.end(), 0.0) /
                                    std::max<std::size_t>(1, residuals.size());
        const double threshold = std::max(0.018, meanResidual * 2.5);
        std::vector<cv::Point> filtered;
        for (std::size_t i = 0; i < inliers.size(); ++i) {
            if (residuals[i] <= threshold) filtered.push_back(inliers[i]);
        }
        model.meanResidual = meanResidual;
        if (filtered.size() < 6 || filtered.size() == inliers.size()) break;
        inliers.swap(filtered);
    }

    model.inlierCount = static_cast<int>(inliers.size());
    model.sampleCount = static_cast<int>(points.size());
    model.missedFrames = 0;
    if (!std::isfinite(model.a) || !std::isfinite(model.b) ||
        !std::isfinite(model.c)) return std::nullopt;
    return model;
}

void LaneDetector::updateTrack(std::optional<CurveModel>& track,
                               const std::optional<CurveModel>& observation) {
    if (observation.has_value()) {
        if (!track.has_value()) {
            track = observation;
        } else {
            const double referenceY = 0.90;
            const double predictedX = track->a * referenceY * referenceY +
                                      track->b * referenceY + track->c;
            const double observedX = observation->a * referenceY * referenceY +
                                     observation->b * referenceY + observation->c;
            const double motion = observedX - predictedX;
            const bool largeJump = std::abs(motion) > config_.maxTrackJumpRatio;
            const bool sameDirection = track->lastMotion * motion > 0.0;
            if (largeJump && (!sameDirection ||
                              track->consistentMotionFrames < config_.sustainedMotionFrames)) {
                track->lastMotion = motion;
                track->consistentMotionFrames = sameDirection
                    ? track->consistentMotionFrames + 1 : 1;
                ++track->missedFrames;
                if (track->missedFrames > config_.maxMissedFrames) track.reset();
                return;
            }
            track->lastMotion = motion;
            track->consistentMotionFrames = sameDirection
                ? track->consistentMotionFrames + 1 : 0;
            const double alpha = std::clamp(config_.smoothingAlpha, 0.0, 1.0);
            track->a = alpha * observation->a + (1.0 - alpha) * track->a;
            track->b = alpha * observation->b + (1.0 - alpha) * track->b;
            track->c = alpha * observation->c + (1.0 - alpha) * track->c;
            track->inlierCount = observation->inlierCount;
            track->sampleCount = observation->sampleCount;
            track->meanResidual = observation->meanResidual;
            track->missedFrames = 0;
        }
        return;
    }

    if (track.has_value()) {
        ++track->missedFrames;
        if (track->missedFrames > config_.maxMissedFrames) {
            track.reset();
        }
    }
}

double LaneDetector::xAtY(const CurveModel& curve, double y,
                          const cv::Size& imageSize) {
    const double normalizedY = y / std::max(1, imageSize.height);
    return imageSize.width * (curve.a * normalizedY * normalizedY +
                              curve.b * normalizedY + curve.c);
}

cv::Point LaneDetector::clippedPoint(double x, double y, const cv::Size& size) {
    const int px = std::clamp(static_cast<int>(std::lround(x)),
                              -size.width, size.width * 2);
    const int py = std::clamp(static_cast<int>(std::lround(y)),
                              0, size.height - 1);
    return cv::Point(px, py);
}

std::string LaneDetector::stateText(LaneState state) {
    switch (state) {
        case LaneState::NoLane:
            return "LANE NOT FOUND";
        case LaneState::PartialLane:
            return "PARTIAL LANE";
        case LaneState::Tracking:
            return "LANE CENTERED";
        case LaneState::DepartingLeft:
            return "WARNING: DEPARTING LEFT";
        case LaneState::DepartingRight:
            return "WARNING: DEPARTING RIGHT";
    }
    return "UNKNOWN";
}

LaneDetectionResult LaneDetector::process(const cv::Mat& frame) {
    LaneDetectionResult result;
    if (frame.empty()) {
        result.message = stateText(result.state);
        return result;
    }

    result.annotatedFrame = frame.clone();
    result.edgeImage = buildLaneFeatures(frame);
    result.roiImage = applyRegionOfInterest(result.edgeImage);

    const Observation observation = detectLineObservations(result.roiImage);
    result.leftObserved = observation.left.has_value();
    result.rightObserved = observation.right.has_value();

    updateTrack(leftTrack_, observation.left);
    updateTrack(rightTrack_, observation.right);

    const int h = frame.rows;
    const int w = frame.cols;
    const double bottomY = h - 1.0;
    const double topY = config_.roiTopY * h;
    const double referenceY = h * 0.90;

    cv::Mat overlay = frame.clone();
    bool leftDrawable = false;
    bool rightDrawable = false;
    std::vector<cv::Point> leftCurve;
    std::vector<cv::Point> rightCurve;
    auto makeCurve = [&](const CurveModel& curve) {
        std::vector<cv::Point> polyline;
        constexpr int kCurveSteps = 48;
        polyline.reserve(kCurveSteps + 1);
        for (int step = 0; step <= kCurveSteps; ++step) {
            const double y = topY + (bottomY - topY) * step / kCurveSteps;
            polyline.push_back(clippedPoint(xAtY(curve, y, frame.size()), y,
                                            frame.size()));
        }
        return polyline;
    };

    if (leftTrack_.has_value()) {
        leftCurve = makeCurve(*leftTrack_);
        leftDrawable = !leftCurve.empty() &&
                       leftCurve.front().x >= 0 && leftCurve.back().x < w;
        if (leftDrawable) {
            cv::polylines(result.annotatedFrame, leftCurve, false,
                          cv::Scalar(0, 255, 255), 6, cv::LINE_AA);
        }
    }

    if (rightTrack_.has_value()) {
        rightCurve = makeCurve(*rightTrack_);
        rightDrawable = !rightCurve.empty() &&
                        rightCurve.front().x >= 0 && rightCurve.back().x < w;
        if (rightDrawable) {
            cv::polylines(result.annotatedFrame, rightCurve, false,
                          cv::Scalar(0, 255, 255), 6, cv::LINE_AA);
        }
    }

    if (leftTrack_.has_value() && rightTrack_.has_value()) {
        const double leftX = xAtY(*leftTrack_, referenceY, frame.size());
        const double rightX = xAtY(*rightTrack_, referenceY, frame.size());
        const double laneWidth = rightX - leftX;

        // Reject geometrically impossible pairings before computing a warning.
        const bool geometryValid = laneWidth > w * 0.20 && laneWidth < w * 0.95 &&
                                   leftX < w * 0.62 && rightX > w * 0.38;
        if (geometryValid) {
            const double laneCenter = (leftX + rightX) * 0.5;
            const double vehicleCenter =
                w * (0.5 + config_.cameraCenterOffsetRatio);
            result.normalizedOffset =
                (vehicleCenter - laneCenter) / (laneWidth * 0.5);

            const int sampleCount = leftTrack_->sampleCount + rightTrack_->sampleCount;
            const int inlierCount = leftTrack_->inlierCount + rightTrack_->inlierCount;
            const double densityScore = std::min(1.0, sampleCount / 24.0);
            const double inlierScore = sampleCount > 0
                                           ? inlierCount / static_cast<double>(sampleCount)
                                           : 0.0;
            const double meanResidual = (leftTrack_->meanResidual +
                                         rightTrack_->meanResidual) * 0.5;
            const double residualScore = std::clamp(1.0 - meanResidual / 0.06,
                                                    0.0, 1.0);
            const double freshnessScore = 1.0 -
                (leftTrack_->missedFrames + rightTrack_->missedFrames) /
                static_cast<double>(2 * (config_.maxMissedFrames + 1));
            result.confidence = std::clamp(0.30 * densityScore + 0.30 * inlierScore +
                                               0.25 * residualScore + 0.15 * freshnessScore,
                                           0.0, 1.0);

            if (result.confidence < config_.minimumWarningConfidence) {
                result.state = LaneState::PartialLane;
            } else if (result.normalizedOffset < -config_.departureThreshold) {
                result.state = LaneState::DepartingLeft;
            } else if (result.normalizedOffset > config_.departureThreshold) {
                result.state = LaneState::DepartingRight;
            } else {
                result.state = LaneState::Tracking;
            }

            if (leftDrawable && rightDrawable) {
                std::vector<cv::Point> lanePolygon = leftCurve;
                lanePolygon.insert(lanePolygon.end(), rightCurve.rbegin(),
                                   rightCurve.rend());
                cv::fillPoly(overlay, std::vector<std::vector<cv::Point>>{lanePolygon},
                             cv::Scalar(0, 180, 0), cv::LINE_AA);
                cv::addWeighted(overlay, 0.24, result.annotatedFrame, 0.76,
                                0.0, result.annotatedFrame);
                // Repaint lines after blending.
                cv::polylines(result.annotatedFrame, leftCurve, false,
                              cv::Scalar(0, 255, 255), 6, cv::LINE_AA);
                cv::polylines(result.annotatedFrame, rightCurve, false,
                              cv::Scalar(0, 255, 255), 6, cv::LINE_AA);
            }
        } else {
            result.state = LaneState::PartialLane;
            result.confidence = 0.25;
        }
    } else if (leftTrack_.has_value() || rightTrack_.has_value()) {
        result.state = LaneState::PartialLane;
        result.confidence = 0.30;
    } else {
        result.state = LaneState::NoLane;
        result.confidence = 0.0;
    }

    // A retained track may keep the overlay continuous through an occlusion,
    // but it is not a fresh observation and must never generate an alert.
    if (!result.leftObserved || !result.rightObserved) {
        result.state = leftTrack_.has_value() || rightTrack_.has_value()
                           ? LaneState::PartialLane : LaneState::NoLane;
    }

    const bool requestedDeparture = result.state == LaneState::DepartingLeft ||
                                   result.state == LaneState::DepartingRight;
    if (requestedDeparture) {
        if (result.state == latchedState_) {
            departureEvidenceFrames_ = config_.departureConfirmFrames;
        } else {
            ++departureEvidenceFrames_;
            if (departureEvidenceFrames_ >= config_.departureConfirmFrames) {
                latchedState_ = result.state;
                recoveryEvidenceFrames_ = 0;
            } else {
                result.state = LaneState::Tracking;
            }
        }
    } else {
        departureEvidenceFrames_ = 0;
        if (latchedState_ == LaneState::DepartingLeft ||
            latchedState_ == LaneState::DepartingRight) {
            ++recoveryEvidenceFrames_;
            if (recoveryEvidenceFrames_ < config_.departureClearFrames) {
                result.state = latchedState_;
            } else {
                latchedState_ = result.state;
                recoveryEvidenceFrames_ = 0;
            }
        } else {
            latchedState_ = result.state;
        }
    }
    result.message = stateText(result.state);

    const bool warning = result.state == LaneState::DepartingLeft ||
                         result.state == LaneState::DepartingRight;
    const cv::Scalar textColor = warning ? cv::Scalar(0, 0, 255)
                                         : cv::Scalar(0, 255, 0);

    cv::rectangle(result.annotatedFrame, cv::Point(18, 18),
                  cv::Point(std::min(w - 18, 720), 118),
                  cv::Scalar(20, 20, 20), cv::FILLED);
    cv::putText(result.annotatedFrame, result.message, cv::Point(35, 58),
                cv::FONT_HERSHEY_SIMPLEX, 0.85, textColor, 2, cv::LINE_AA);

    std::ostringstream info;
    info << std::fixed << std::setprecision(2)
         << "offset=" << result.normalizedOffset
         << "  confidence=" << result.confidence;
    cv::putText(result.annotatedFrame, info.str(), cv::Point(35, 94),
                cv::FONT_HERSHEY_SIMPLEX, 0.62, cv::Scalar(230, 230, 230),
                1, cv::LINE_AA);

    // Visual vehicle/camera center marker.
    const int vehicleCenterX = static_cast<int>(
        w * (0.5 + config_.cameraCenterOffsetRatio));
    cv::line(result.annotatedFrame,
             cv::Point(vehicleCenterX, static_cast<int>(h * 0.84)),
             cv::Point(vehicleCenterX, h - 1),
             cv::Scalar(255, 120, 0), 2, cv::LINE_AA);

    return result;
}
