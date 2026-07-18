# Robust Linear Lane Detection Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Improve the existing two-line lane detector under exposure changes and textured roads without replacing its stable straight-boundary model.

**Architecture:** Use CLAHE-normalized ROI luminance to derive frame-adaptive Canny thresholds. Score Hough segments by length, side, and agreement with the temporal prediction; fit only scored inliers using deterministic RANSAC. A constant-velocity alpha-beta tracker rejects implausible coefficient jumps and lowers confidence instead of emitting false departure alerts.

**Tech Stack:** C++17, OpenCV core/imgproc/highgui/videoio, CMake.

## Global Constraints

- Preserve `LaneDetector::process(const cv::Mat&)` and the CLI.
- Keep the output boundary model linear: `x=a*y+b`.
- Retain the Hough baseline whenever RANSAC lacks enough inliers.
- On low confidence, show partial/no lane and suppress departure warnings.

---

### Task 1: Adaptive exposure features

**Files:**
- Modify: `LaneDetector.h`
- Modify: `LaneDetector.cpp`

**Interfaces:** `buildLaneFeatures(const cv::Mat&) -> cv::Mat` returns ROI-ready binary features.

- [ ] **Step 1: Add `adaptiveCanny=true`, `cannyMedianScale=0.66`, and `cannyHighScale=1.33` config fields.**
- [ ] **Step 2: Compute the non-zero median of CLAHE-normalized luminance, use scaled lower/upper thresholds, and clamp to `[20, 240]`.**

```cpp
const int low = std::clamp(static_cast<int>(median * 0.66), 20, 180);
cv::Canny(blurred, edges, low, std::max(low + 20, static_cast<int>(median * 1.33)));
```

- [ ] **Step 3: Build with `cmake --build build --config Release`.**

### Task 2: Scored RANSAC line observations

**Files:**
- Modify: `LaneDetector.h`
- Modify: `LaneDetector.cpp`

**Interfaces:** `fitRansacLine(const std::vector<cv::Vec4i>&, const cv::Size&) -> std::optional<LineModel>`.

- [ ] **Step 1: Score Hough candidates by length and distance from the prior `x=a*y+b` prediction; reject candidates beyond 8% of image width.**
- [ ] **Step 2: Build deterministic two-point RANSAC hypotheses, select the model with the greatest length-weighted inlier count, then fit all inlier endpoints with `cv::fitLine`.**

```cpp
if (std::abs(xAtY(hypothesis, y) - x) <= width * 0.035) inliers.push_back(point);
```

- [ ] **Step 3: Fall back to the old robust fit when fewer than three segments remain.**

### Task 3: Temporal gating, confidence, and validation

**Files:**
- Modify: `LaneDetector.h`
- Modify: `LaneDetector.cpp`
- Modify: `README.md`

**Interfaces:** `updateTrack(track, observation)` applies coefficient smoothing only after jump validation.

- [ ] **Step 1: Reject an observation that moves either boundary more than 12% of image width at the reference y.**
- [ ] **Step 2: Compute confidence from segment count, RANSAC inlier ratio, residual, and freshness; require `minimumWarningConfidence` before departure state.**
- [ ] **Step 3: Document the adaptive Canny and RANSAC parameters.**
- [ ] **Step 4: Build and run `video_project.mp4`, `video_challenge.mp4`, and `video_harder_challenge.mp4` with `--no-display`; commit the working branch.**

## Self-Review

- The plan retains direct straight-line output, targets exposure and texture at feature/candidate stages, and makes low-confidence failure safe.
