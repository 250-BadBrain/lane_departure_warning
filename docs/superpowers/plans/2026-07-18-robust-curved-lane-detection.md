# Robust Curved Lane Detection Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Detect and track curved lane boundaries more reliably under overexposure and textured gravel-road conditions while preventing low-confidence departure alerts.

**Architecture:** Replace the per-side linear `x=a*y+b` model with a normalized quadratic `x=a*y^2+b*y+c` fitted from edge pixels using iterative residual rejection. Build complementary features from CLAHE-normalized luminance, adaptive local thresholding, gradient edges, and color cues, then apply morphology to suppress gravel texture. Temporal tracking smooths model coefficients and geometric sanity checks gate the departure state.

**Tech Stack:** C++17, OpenCV core/imgproc/highgui/videoio, CMake.

## Global Constraints

- Preserve the public `LaneDetector::process(const cv::Mat&)` entry point.
- Use only the existing OpenCV modules listed in `CMakeLists.txt`.
- Keep normalized ROI configuration compatible with arbitrary video resolutions.
- Never emit a departure warning from stale or low-confidence lane observations.

---

### Task 1: Robust lane feature extraction

**Files:**
- Modify: `LaneDetector.h`
- Modify: `LaneDetector.cpp`

**Interfaces:**
- Consumes: BGR frame passed to `LaneDetector::process`.
- Produces: `buildLaneFeatures(const cv::Mat&) -> cv::Mat`, a binary lane-feature image.

- [ ] **Step 1: Add configurable contrast and texture-suppression controls**

```cpp
int claheClipLimit = 3;
int adaptiveBlockSize = 31;
int adaptiveThresholdBias = -6;
int textureOpenKernel = 3;
```

- [ ] **Step 2: Build features from CLAHE luminance, adaptive bright-marking mask, Sobel magnitude, and HLS white/yellow masks**

```cpp
cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(config_.claheClipLimit, cv::Size(8, 8));
clahe->apply(labChannels[0], normalizedL);
cv::adaptiveThreshold(normalizedL, brightMask, 255,
                      cv::ADAPTIVE_THRESH_GAUSSIAN_C, cv::THRESH_BINARY,
                      blockSize, config_.adaptiveThresholdBias);
cv::Sobel(normalizedL, gradX, CV_16S, 1, 0, 3);
cv::convertScaleAbs(gradX, absGradX);
cv::threshold(absGradX, gradientMask, 45, 255, cv::THRESH_BINARY);
```

- [ ] **Step 3: Remove isolated gravel texture and retain elongated marking evidence**

```cpp
cv::morphologyEx(features, features, cv::MORPH_OPEN,
                 cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3)));
cv::morphologyEx(features, features, cv::MORPH_CLOSE,
                 cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 9)));
```

- [ ] **Step 4: Build the project**

Run: `cmake --build build --config Release`

Expected: `lane_warning` compiles without errors.

### Task 2: Curved boundary fitting and temporal tracking

**Files:**
- Modify: `LaneDetector.h`
- Modify: `LaneDetector.cpp`

**Interfaces:**
- Consumes: ROI binary features.
- Produces: `CurveModel`, `fitCurveModel(const std::vector<cv::Point>&, const cv::Size&)`, and curve polyline rendering.

- [ ] **Step 1: Replace line coefficients with a quadratic curve model**

```cpp
struct CurveModel {
    double a = 0.0;
    double b = 0.0;
    double c = 0.0;
    int missedFrames = 0;
};
```

- [ ] **Step 2: Convert Hough line segments to endpoint samples and reject samples by side and local slope**

```cpp
const double slope = (x2 - x1) / std::max(1.0, std::abs(y2 - y1));
if (midpointX < centerX && x2 < centerX + width * 0.05) leftPoints.push_back(...);
if (midpointX > centerX && x2 > centerX - width * 0.05) rightPoints.push_back(...);
```

- [ ] **Step 3: Fit `x=a*y^2+b*y+c` using `cv::solve(..., DECOMP_SVD)` and two residual-rejection passes**

```cpp
cv::Mat design(pointCount, 3, CV_64F);
cv::Mat values(pointCount, 1, CV_64F);
design.at<double>(i, 0) = normalizedY * normalizedY;
design.at<double>(i, 1) = normalizedY;
design.at<double>(i, 2) = 1.0;
cv::solve(design, values, coefficients, cv::DECOMP_SVD);
```

- [ ] **Step 4: Smooth three coefficients, reject curves with invalid width/crossing boundaries, and draw 24-point polylines**

```cpp
for (int step = 0; step <= 24; ++step) {
    const double y = topY + (bottomY - topY) * step / 24.0;
    polyline.push_back(clippedPoint(xAtY(curve, y, frame.size()), y, frame.size()));
}
cv::polylines(result.annotatedFrame, polyline, false, cv::Scalar(0, 255, 255), 6, cv::LINE_AA);
```

- [ ] **Step 5: Build and batch-process the supplied hard video**

Run: `.\build\Release\lane_warning.exe video_harder_challenge.mp4 robust_output.mp4 --no-display`

Expected: process exits with `Processed <N> frames` and writes `robust_output.mp4`.

### Task 3: Confidence-aware warning state and documentation

**Files:**
- Modify: `LaneDetector.h`
- Modify: `LaneDetector.cpp`
- Modify: `README.md`

**Interfaces:**
- Consumes: observed curve sample counts, residual fit quality, track freshness, and lane geometry.
- Produces: `LaneDetectionResult::confidence` and an alert state gated by `minimumWarningConfidence`.

- [ ] **Step 1: Add `minimumWarningConfidence = 0.62` to the detector configuration**

```cpp
double minimumWarningConfidence = 0.62;
```

- [ ] **Step 2: Derive confidence from observation density, inlier ratio, residual quality, and track freshness**

```cpp
result.confidence = std::clamp(0.30 * densityScore + 0.30 * inlierScore +
                               0.25 * residualScore + 0.15 * freshnessScore,
                               0.0, 1.0);
```

- [ ] **Step 3: Require valid two-sided geometry and confidence before setting `DepartingLeft` or `DepartingRight`**

```cpp
if (result.confidence < config_.minimumWarningConfidence) {
    result.state = LaneState::PartialLane;
} else if (result.normalizedOffset < -config_.departureThreshold) {
    result.state = LaneState::DepartingLeft;
} else if (result.normalizedOffset > config_.departureThreshold) {
    result.state = LaneState::DepartingRight;
}
```

- [ ] **Step 4: Document the CLAHE/adaptive-threshold/curve model and the caveat that camera calibration is still needed for metre-scale offset**

```markdown
- CLAHE-normalized luminance plus adaptive thresholding improves robustness to exposure changes.
- Each boundary is represented as a quadratic curve, not a straight line.
- Departure alerts require confidence above `minimumWarningConfidence`.
```

- [ ] **Step 5: Rebuild and run all three provided videos without UI**

Run: `cmake --build build --config Release; .\build\Release\lane_warning.exe video_project.mp4 check_project.mp4 --no-display; .\build\Release\lane_warning.exe video_challenge.mp4 check_challenge.mp4 --no-display; .\build\Release\lane_warning.exe video_harder_challenge.mp4 check_harder.mp4 --no-display`

Expected: build succeeds; each invocation reports a positive processed-frame count and produces its requested output file.

## Self-Review

- Curved markings are addressed by Task 2's quadratic model, fitting, tracking, and polyline visualization.
- Overexposure is addressed by Task 1's LAB CLAHE and local adaptive thresholding.
- Gravel texture is addressed by Task 1's color/gradient fusion and morphology, plus Task 3's confidence gating.
- All public callers retain `LaneDetector::process`; OpenCV dependencies remain within the existing CMake component set.
