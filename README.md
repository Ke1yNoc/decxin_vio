# Nori/DECXIN 双目相机 → ORB_SLAM3 VIO 流水线

这是一套工具，把 Nori/DECXIN 双目 USB3 相机（IMU 数据直接编码在图像像素里的
UVC 相机，没有独立的 IMU 接口）转换成同步的双目图像 + IMU 数据，用于视觉惯性
里程计（VIO），并支持在 Ubuntu 上离线和在线两种方式跑 ORB_SLAM3 双目惯性
（Stereo-Inertial）跟踪。

`python_capture/` 目录下的内容是自包含的；`DECXIN-3261V1&DECXIN-3362V1
USB摄像模组规格书.pdf` 是厂商规格书（模组尺寸/FOV 等信息——FOV 数值不要太
相信，见下面"已知限制"）。

## 硬件背景

- 单个 UVC 设备，每一帧是一整张宽图，包含左右两眼加一条编码带：
  - 列 `[0:160)` — 编码带（IMU + 时间戳数据，用 8x8 像素块画成的"条形码"，
    不是图像内容）
  - 列 `[160:2080)` — **右眼** → ORB_SLAM3 的 `cam2` / `imRight`
  - 列 `[2080:4000)` — **左眼** → ORB_SLAM3 的 `cam1` / `imLeft`
  - （这是实测确认的——分别遮住每个镜头测出来的，不要相信"左右"这种命名）
- 编码带里每一帧都带一份 ICM42688 IMU 采样（加速度计+陀螺仪）和曝光起止
  时间戳，采样率固定是视频帧率的 10 倍（实测得出，不是查规格书——比如
  60fps 视频对应 600Hz IMU）。
- 镜头是鱼眼/广角——普通针孔模型在边缘处误差很大；这里全程用 OpenCV 的
  fisheye/等距模型（ORB_SLAM3 里叫 `KannalaBrandt8`）。
- 厂商确认这个型号**出厂不带 IMU 标定**——陀螺仪零偏和加速度计量程都需要
  逐台自己测（`nori_calibrate.py`），也没有做过 Allan 方差噪声特性分析
  （`Nori.yaml` 里的噪声/随机游走参数是同类消费级 MEMS IMU 的经验数量级估
  计值，不是实测值）。

## 目录结构

```
python_capture/
  nori_decode.py               核心模块：像素 -> (图像帧, IMU采样) 解码器，其他脚本都依赖它
  nori_calibrate.py            静止状态下的 IMU 零偏/量程标定 -> imu_calib.json
  nori_stereo_calibrate.py     交互式 ChArUco 双目标定 -> stereo_calib_fisheye.json
  nori_solve_t_bc1.py          一次性：实测求解 IMU->cam1 的旋转外参
  nori_make_orbslam3_config.py 用上面几个标定 JSON 拼出 Nori.yaml
  nori_live_view.py            实时预览：视频画面 + IMU 滚动曲线图（用于人工检查相机/IMU是否正常）
  nori_capture.py              尽可能快地把原始帧录到磁盘（不做任何解码）
  nori_make_euroc_dataset.py   原始录制 -> EuRoC 格式数据集（供 ORB_SLAM3 离线示例程序使用）
  nori_live_vio.py             在线/实时双目惯性 VIO，通过 pybind11 直接喂给 ORB_SLAM3
  run_live_vio.sh              nori_live_vio.py 的启动包装脚本（负责设好 LD_LIBRARY_PATH）
  Nori.yaml                    生成好的 ORB_SLAM3 配置文件（当前设备可直接用）
  imu_calib.json               当前设备的 IMU 标定结果
  stereo_calib_fisheye.json    当前设备的双目标定结果
```

配套的 ORB_SLAM3 代码在 `~/ORB_SLAM3`（不在本仓库里）——具体改了什么见下面
"ORB_SLAM3 改动"一节。

## 依赖

- Ubuntu、Python 3.10+、`opencv-python` >= 4.7（需要 `cv2.aruco.CharucoDetector`
  和 `cv2.fisheye.*`）、`numpy`
- 相机能在 v4l2 下看到，一般是 `/dev/video0`
- 只有跑在线 VIO 才需要：编译好带 `orbslam3_python` pybind11 模块的
  `~/ORB_SLAM3`，以及能用的 conda `libssl`/`libcrypto`（见下面
  LD_LIBRARY_PATH 那条说明）

## 怎么用

以下 1-3 步是"每台设备标定一次"的步骤（只在换镜头、重新装 IMU、或怀疑
标定漂移了的时候才需要重做）：

**第 1 步：标定 IMU 零偏**（相机保持静止；开机后先放一会儿再标定——刚上电
的头几十秒到几分钟零偏本身还在因为芯片自热而漂移）：

```bash
cd python_capture
python3 nori_calibrate.py --seconds 8 --out imu_calib.json
```

**第 2 步：双目标定**（用 ChArUco 标定板，8x5 格/20mm，DICT_5X5_50 字典——
把板子在画面里移动，覆盖到四角和边缘，不要只在中间晃）：

```bash
python3 nori_stereo_calibrate.py --out stereo_calib_fisheye.json
```

预览窗口里按 `c` 采集一个样本（左右眼都要看到足够多的板子才会生效），
`u` 撤销上一个样本，`q`/`Esc` 结束采集并计算标定。

**第 3 步：求解 IMU→cam1 的旋转外参**（一次性；对着 ChArUco 板录 15-20
秒各方向乱转的手持视频，然后拟合）：

```bash
python3 nori_capture.py --out t_bc1_raw --seconds 20
python3 nori_make_euroc_dataset.py --raw-dir t_bc1_raw --out t_bc1_euroc
python3 nori_solve_t_bc1.py --dataset t_bc1_euroc --calib stereo_calib_fisheye.json
```

这一步是拿真实运动数据拟合出 `R_b_c1`（ChArUco 位姿差分 vs. 陀螺仪读数，
Wahba/SVD 求解），而不是靠"转一下、看符号猜"这种手工方式——当前这台设备
拟合出来的结果是单位矩阵（±1°以内，也就是 IMU 和 cam1 的坐标轴定义本来
就是对齐的）。如果换了另一台设备重新搭这套流程，这一步要重做，然后把新
结果贴到 `nori_make_orbslam3_config.py` 里的 `R_BC1`。

**第 4 步：生成 ORB_SLAM3 配置文件：**

```bash
python3 nori_make_orbslam3_config.py --calib stereo_calib_fisheye.json --out Nori.yaml --video-fps 60
```

`--video-fps` 必须和实际录制时用的 `--fps` 一致——`IMU.Frequency` 是按这个
换算出来的（实测：IMU 采样率永远是视频帧率的 10 倍）。

标定做完之后，有两种方式实际跑 VIO：

### 方式一：离线——先录制，转换，再跑 ORB_SLAM3 的示例程序

```bash
python3 nori_capture.py --out ./session --seconds 30
python3 nori_make_euroc_dataset.py --raw-dir ./session --out ./session_euroc

~/ORB_SLAM3/Examples/Stereo-Inertial/stereo_inertial_euroc \
    ~/ORB_SLAM3/Vocabulary/ORBvoc.txt \
    Nori.yaml \
    ./session_euroc ./session_euroc/times.txt
```

`nori_capture.py` 录制时故意不做任何解码（`--fourcc MJPG` 下 `cap.read()`
拿到的直接是相机吐出来的 JPEG 压缩字节，原样写盘），这样在高负载下不会丢帧
也不会丢 IMU 数据；所有解码工作都延后到 `nori_make_euroc_dataset.py` 里做，
而且是多线程并行处理的。

如果只是想先看看画面/IMU 曲线正不正常，不想真的录制，用
`nori_live_view.py` 就够了。

### 方式二：在线——带可视化的实时 VIO

```bash
cd python_capture
./run_live_vio.sh --settings Nori.yaml
./run_live_vio.sh --settings Nori.yaml --no-imu   # 纯视觉 Stereo 模式（不用IMU）
```

这个脚本把实时采集的画面和解码出来的 IMU 数据直接喂给 ORB_SLAM3，通过一个
很薄的 pybind11 绑定层（`~/ORB_SLAM3/python_bindings/orbslam3_python.cpp`）。
ORB_SLAM3 自带的 Pangolin 可视化窗口会自动弹出来（一个 3D 地图/轨迹窗口，
一个带跟踪特征点的 2D "当前帧"窗口）——这就是可视化，不需要额外搭建。加
`--no-viewer` 可以跑无界面模式。Ctrl+C 停止运行，退出前会保存
`<out-prefix>_CameraTrajectory.txt` / `<out-prefix>_KeyFrameTrajectory.txt`。

采集和 IMU 解码在后台线程跑，通过一个**阻塞式**（不是丢帧式）队列和主线程
的 `TrackStereo` 调用做流水线——不能丢帧的原因是每个队列项的 IMU 数据是
"上一项之后的所有 IMU 采样"，丢一帧画面就会连带丢掉它那段 IMU 数据，破坏
预积分需要的连续 IMU 流。

`run_live_vio.sh` 存在的原因：导入 `orbslam3_python` 需要 conda 的
`libssl`/`libcrypto` 排在系统库前面（机器上有两份不同的 `libcrypto.so.3`，
选错了会报 `OPENSSL_3.3.0` 符号版本找不到的错误），而且这个必须在 Python
进程启动**之前**设置好——进程起来以后再用 `os.environ` 设置是不生效的。

## ORB_SLAM3 改动

这套流程依赖的 `~/ORB_SLAM3` 在官方代码基础上做了下面几处改动：

- **`src/Frame.cc` —— 修复了一个 bug**：所有带 `IMU::Calib` 参数的
  `Frame` 构造函数，原本 `mpMutexImu` 是在"没提取到关键点就提前 return"
  之后才分配的，导致零特征点的帧上这个指针是未初始化的野指针。而
  `Tracking::PreintegrateIMU()` 在 IMU 模式下每一帧都会无条件锁
  `*mpMutexImu`，所以只要出现一帧真的没有特征点（比如对着一面白墙），
  就可能崩溃/未定义行为。修复方式是把这行分配挪到每个构造函数体的第一
  条语句。
- **`python_bindings/orbslam3_python.cpp` —— 新增**：给 `ORB_SLAM3::System`
  写的一个很薄的 pybind11 绑定（`track_stereo`、`get_tracking_state`、
  `save_trajectory`、`save_kf_trajectory`、`shutdown`），给
  `nori_live_vio.py` 用。已经接进主 `CMakeLists.txt`
  （`pybind11_add_module`，用 `find_package(pybind11 QUIET)` 兜底），编译：
  `cmake -DPYTHON_EXECUTABLE=$(which python3) .. && make orbslam3_python`。

### 已知但没修的上游问题

`Tracking` 和 `LocalMapping` 之间在处理"重置当前地图"这件事上存在一个真实
存在的（但比较窄）竞态条件：`LocalMapping` 的"运动不足"重置触发没有冷却
时间，`Tracking` 消费重置标志会晚一帧（导致一个多余的关键帧被插入到即将
被丢弃的地图里），而且 `LocalMapping::InitializeIMU` 只检查了
`mbResetRequested`，没检查 `mbResetRequestedActiveMap`——三者叠加在一起，
偶尔会出现密集的连续重置，以及 `g2o::SparseOptimizer::optimize: 0
vertices` 这样的警告。帧率越高越容易触发（这套流程用生产者/消费者流水线
优化后大概能跑 32-36fps，串行时只有约 22fps），但这本身是 ORB_SLAM3 上游
的设计缺口，不是 Python 绑定引入的问题。目前没有修——没有真正挡住实际使用，
而且要根治得动 Tracking/LocalMapping 之间的同步逻辑，不是改一行能解决的。

## 已知限制

- 没做过 Allan 方差 IMU 噪声特性分析——`Nori.yaml` 里的 `IMU.Noise*` /
  `IMU.*Walk` 都是经验数量级估计值，不是这台设备的实测值。如果轨迹漂移
  超出能接受的范围，应该重新做这项标定。
- IMU 的尺度/重力初始化需要真实的线加速度变化才能被观测到——平移运动太少
  的录制（比如相机几乎不动，或者转得快但几乎不平移）会初始化失败或反复
  重置。这是估计器本身的物理/数学约束，不是配置问题。
- 长时间对着无纹理表面（比如一面白墙）会跟丢；IMU 会靠纯惯性外推撑几秒
  （状态显示 `RECENTLY_LOST`）再放弃，撑多久受限于这颗未标定 IMU 本身的
  漂移特性。
- 镜头 FOV：唯一找到的这个模组系列规格书写的是 132° 对角 FOV，但型号字段
  是空的；实际这台设备用起来更像 ~100°。两个数字都没法百分百确认，不过
  不影响标定本身（鱼眼/`KannalaBrandt8` 模型会去拟合实际的畸变，跟这个
  数字无关），只是在估计视野覆盖范围时要留意别直接信规格书。
