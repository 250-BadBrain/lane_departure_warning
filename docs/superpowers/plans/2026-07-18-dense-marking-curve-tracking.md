# Dense Marking Curve Tracking Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Draw lane boundaries along observed yellow/white marking pixels rather than approximating them from sparse Hough line endpoints.

**Architecture:** Keep the existing exposure-robust feature mask, but replace Hough-first detection with histogram-seeded, bottom-up sliding windows. Each window gathers all non-zero marking pixels around the preceding centre; robust quadratic regression fits those dense samples. Hough remains unnecessary because its endpoints bias curves toward straight segments.

**Tech Stack:** C++17, OpenCV core/imgproc/highgui/videoio, CMake.

## Global Constraints

- Preserve `LaneDetector::process(const cv::Mat&)` and all CLI commands.
- Use only currently linked OpenCV modules.
- Fit in normalized image coordinates so one configuration works across resolutions.
- Prefer no rendered boundary over a curve unsupported by observed marking pixels.

---

### Task 1: Dense per-side marking samples

**Files:**
- Modify: `E:\Desktop\lane_departure_warning\LaneDetector.h`
- Modify: `E:\Desktop\lane_departure_warning\LaneDetector.cpp`

**Interfaces:**
- Consumes: `roiEdges`, a binary feature image.
- Produces: `collectLanePixels(const cv::Mat&, bool) -> std::vector<cv::Point>` with one sample set per lane side.

- [ ] **Step 1: Add tracking-window configuration**

```cpp
int slidingWindowCount = 12;
int slidingWindowHalfWidth = 55;
int minimumPixelsPerWindow = 18;
```

- [ ] **Step 2: Seed each side from the lower-half column histogram**

```cpp
cv::reduce(roiEdges.rowRange(roiEdges.rows / 2, roiEdges.rows), histogram,
           0, cv::REDUCE_SUM, CV_32S);
const cv::Range side = leftSide ? cv::Range(0, roiEdges.cols / 2)
                                : cv::Range(roiEdges.cols / 2, roiEdges.cols);
cv::minMaxLoc(histogram.colRange(side), nullptr, nullptr, nullptr, &peak);
int centerX = side.start + peak.x;
```

- [ ] **Step 3: Walk upward through windows and recenter on the median observed x-coordinate**

```cpp
for (int level = 0; level < windowCount; ++level) {
    const cv::Rect window(centerX - halfWidth, yLow, 2 * halfWidth + 1, windowHeight);
    cv::findNonZero(roiEdges(clampedWindow), points);
    if (points.size() >= minimumPixels) centerX = medianX(points) + clampedWindow.x;
}
```

- [ ] **Step 4: Compile**

Run: `cmake --build build --config Release`

Expected: `build\\Release\\lane_warning.exe` is generated without compiler errors.

### Task 2: Curve fitting, rendering, and verification

**Files:**
- Modify: `E:\Desktop\lane_departure_warning\LaneDetector.cpp`
- Modify: `E:\Desktop\lane_departure_warning\README.md`

**Interfaces:**
- Consumes: dense samples from `collectLanePixels`.
- Produces: `fitCurveModel` observations, 49-point rendered polylines, and documented tuning parameters.

- [ ] **Step 1: Remove Hough segment extraction from `detectLineObservations` and pass dense samples directly to `fitCurveModel`**

```cpp
const std::vector<cv::Point> leftPoints = collectLanePixels(roiEdges, true);
const std::vector<cv::Point> rightPoints = collectLanePixels(roiEdges, false);
observation.left = fitCurveModel(leftPoints, roiEdges.size());
observation.right = fitCurveModel(rightPoints, roiEdges.size());
```

- [ ] **Step 2: Reject points beyond 4% of image width from the fitted curve, then refit once**

```cpp
const double threshold = 0.04;
if (std::abs(point.x / width - estimate) <= threshold) filtered.push_back(point);
```

- [ ] **Step 3: Render 49 points from ROI top to bottom**

```cpp
constexpr int kCurveSteps = 48;
for (int step = 0; step <= kCurveSteps; ++step) {
    const double y = topY + (bottomY - topY) * step / kCurveSteps;
    polyline.push_back(clippedPoint(xAtY(curve, y, frame.size()), y, frame.size()));
}
```

- [ ] **Step 4: Build and run the challenge video without a display**

Run: `cmake --build build --config Release` then `.\\build\\Release\\lane_warning.exe video_harder_challenge.mp4 dense_curve_output.mp4 --no-display`

Expected: the build exits successfully and the program reports `Processed 1199 frames`.

- [ ] **Step 5: Update README tuning guidance**

```markdown
- `slidingWindowHalfWidth` controls how far a boundary may move between vertical windows.
- `minimumPixelsPerWindow` prevents road texture from recentering a lane track.
```

## Self-Review

- Dense pixel tracking resolves the sparse-Hough source of the straight-line regression.
- Histogram seeding and sequential windows keep each curve tied to its own visible marking.
- The public API, CMake dependencies, and resolution-independent coordinates remain unchanged.
