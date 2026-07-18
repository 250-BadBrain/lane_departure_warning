# 基础车道偏离预警系统（C++ / OpenCV）

这是一个传统计算机视觉版本的可扩展底座：逐帧读取视频或摄像头，检测左右车道线，绘制车道区域，并根据相机中心与车道中心的相对位置给出偏离预警。

## 当前功能

- 输入本地视频或摄像头编号
- 白色/黄色车道颜色筛选、CLAHE 局部对比度增强、自适应阈值和梯度边缘融合；可显著减轻局部过曝影响
- 按分辨率动态生成 ROI，不再绑定 1280×720
- Hough 线段检测、左右边界稳健直线拟合与短时跟踪；在未标定相机上优先保证边界归属稳定
- 形态学纹理抑制与线段离群点过滤，降低砂石路面纹理引发的误检
- 跨帧指数平滑和短时丢线保持
- 车道区域、左右边界和车辆中心线叠加
- `LANE CENTERED`、`DEPARTING LEFT/RIGHT` 等状态；置信度低于 `minimumWarningConfidence` 时不触发偏离预警
- 可选保存处理后的视频
- 可选显示边缘图和 ROI 调试窗口

## 编译

### Ubuntu / Debian

```bash
sudo apt update
sudo apt install -y build-essential cmake libopencv-dev

cmake -S . -B build
cmake --build build -j
```

也可以直接使用：

```bash
make
```

### Windows

建议使用 vcpkg 安装 OpenCV，然后让 CMake 使用 vcpkg toolchain：

```powershell
vcpkg install opencv4:x64-windows
cmake -S . -B build -DCMAKE_TOOLCHAIN_FILE=C:/path/to/vcpkg/scripts/buildsystems/vcpkg.cmake
cmake --build build --config Release
```

## 运行

```bash
# 只显示实时检测结果
./build/lane_warning road.mp4

# 显示并保存结果
./build/lane_warning road.mp4 result.mp4

# 打开边缘图和 ROI 调试窗口
./build/lane_warning road.mp4 result.mp4 --debug

# 摄像头输入
./build/lane_warning 0 --debug

# 无窗口批处理，只保存视频
./build/lane_warning road.mp4 result.mp4 --no-display
```

Windows Release 版本通常位于：

```powershell
.\build\Release\lane_warning.exe road.mp4 result.mp4 --debug
```

按 `Q` 或 `Esc` 退出。

## 需要针对视频调节的参数

参数集中在 `LaneDetectorConfig`：

- `roiTopY`：ROI 顶边高度，摄像头俯仰变化时最常调
- `roiTopLeftX` / `roiTopRightX`：远端车道区域宽度
- `cannyLow` / `cannyHigh`：边缘灵敏度
- `adaptiveCanny`：启用后按当前帧 CLAHE 亮度中位数动态设置 Canny 阈值，适合连续帧曝光变化较大的视频
- `cannyMedianScale` / `cannyHighScale`：自适应 Canny 的低、高阈值比例；砂石纹理误检多时可适当提高比例
- `minAbsSlope`：过滤近似水平的非车道线段
- Hough 候选线段会先进行 RANSAC 内点筛选，再做直线拟合；短线、护栏和局部纹理不会轻易拉偏车道边界
- `maxTrackJumpRatio`：新线在参考位置相对上一帧允许的最大归一化跳动；超过该值会拒绝该帧观测并降低置信度
- `smoothingAlpha`：车道线跟随速度与稳定性的权衡
- `departureThreshold`：偏离报警阈值
- `cameraCenterOffsetRatio`：摄像头未安装在车体中心时用于校正

## 偏离量的含义

当前版本没有相机标定，所以 `offset` 是归一化图像偏移，不是米：

- `0`：相机中心与检测出的车道中心一致
- 正数：车辆/相机更靠车道右侧
- 负数：车辆/相机更靠车道左侧
- 绝对值超过 `departureThreshold` 时报警

要得到“偏离多少米”和更可靠的 TTC（越线时间），下一阶段需要加入相机标定、透视变换、真实车道宽度和车辆速度。

## 后续扩展建议

保持 `LaneDetector::process()` 作为车道模块接口，新增独立的 `VehicleDetector` 模块（例如 ONNX Runtime/OpenCV DNN + YOLO），最后在上层融合两个模块的结果。不要把车辆检测直接塞进车道线类中。
