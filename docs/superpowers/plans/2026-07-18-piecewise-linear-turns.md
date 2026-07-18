# Piecewise Linear Turn Tracking Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Track turns with two straight segments per boundary while preserving robust fallback behavior.

**Architecture:** Partition the ROI at a normalized horizon row. Fit a near and far Hough/RANSAC line on each side, require their shared endpoint to be close, then render a connected polyline. Use prior boundary positions to shift the next ROI and loosen jump gating only after consistent same-direction movement.

**Tech Stack:** C++17 and OpenCV.

## Global Constraints

- Keep `x=a*y+b` as the only boundary primitive.
- Reject invalid segments and retain the existing single-line fallback.

### Task 1: Segment observations

**Files:** Modify `LaneDetector.h`, `LaneDetector.cpp`.

- [ ] Add `nearFarSplitRatio=0.76` and split Hough segments by midpoint y.
- [ ] Fit near/far RANSAC lines on both sides and require their positions at the split row to differ by less than 8% image width.
- [ ] Draw each accepted side as a connected three-point polyline.

### Task 2: Dynamic turn gating

**Files:** Modify `LaneDetector.h`, `LaneDetector.cpp`.

- [ ] Track signed boundary movement at `y=0.9`; if two consecutive observations move in the same direction, expand `maxTrackJumpRatio` from `0.12` to `0.20`.
- [ ] Keep `0.12` for isolated jumps and retain the previous track on rejected observations.

### Task 3: Validation

**Files:** Modify `README.md`.

- [ ] Build Release and process `video_challenge.mp4` and `video_harder_challenge.mp4` with `--no-display`.
- [ ] Commit the implementation only after both commands report processed frames.
