# Lenovo-loc 实车部署与交接手册

适用于第一次接手的小车操作员。按顺序完成机载环境盘点、离线文件转运、当轮 S1 准备和实车验收。算法基线是 Release `v2026.11.26`，对应提交 `15f41b1`。[固定版本与下载附件](https://github.com/fluncyyyyyy/Lenovo-loc/releases/tag/v2026.11.26)

## 1. 上车前确认

请从现场负责人取得机载机地址和授权登录方式、统一控制台地址、现有 ROS 启动方式、ROS 域、相机标定文件，以及 S1 会话目录的实际位置。把这些现场值单独记录在交接表里。本文命令中的地址、绝对路径和光学坐标系示例都要替换为现场值。

统一控制台继续负责现有探索、采集和保存流程。新版重定位在机载机上作为独立 ROS 2 节点试跑，现有手柄和运动授权流程负责转车。通过 ROS 2 服务启动和停止，通过话题验收重定位结果。接入控制台按钮或由导航消费位姿需要各自的集成与验收。

在已有授权的机载终端或 SSH 会话中先盘点环境：

```bash
uname -m
cat /etc/os-release
python3 --version
ls /opt/ros 2>/dev/null || true
cat /etc/nv_tegra_release 2>/dev/null || true
dpkg-query -W nvidia-l4t-core nvidia-jetpack ros-humble-ros-base \
  ros-humble-rtabmap libopencv-dev 2>/dev/null || true
printf 'ROS_DOMAIN_ID=%s\n' "${ROS_DOMAIN_ID:-未在此终端设置}"
```

实验室构建验证使用 Ubuntu 22.04、ROS 2 Humble 和 RTAB-Map core 0.23.14。机载环境以实测为准。使用 Jetson 时，先确认板卡型号和 L4T/JetPack 版本，再选择与其匹配的 CUDA、PyTorch、torchvision、Python ABI 和架构。SDK Manager 支持在联网主机预下载组件。应保留现有车载工作区与配置，按已安装版本补齐所需依赖。[ROS 2 Humble 安装](https://github.com/ros2/ros2_documentation/blob/humble/source/Installation/Ubuntu-Install-Debs.rst) · [NVIDIA 离线安装](https://docs.nvidia.com/sdk-manager/offline-install/index.html) · [Jetson PyTorch 兼容表](https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform-release-notes/pytorch-jetson-rel.html#compatibility)

## 2. 准备离线部署文件

### 算法与权重

若负责人已交付 `Lenovo-loc-offline-20261126.tar` 和同名 `.sha256`，直接转运这两个文件。该包包含部署源码、SAM 3.1、EigenPlaces、权重和所需的 4 个 SemRayLoc 模块。只拿到 GitHub 链接时，在联网 Linux 或 WSL 终端执行以下命令。需要 Git、GitHub CLI、Python 3 和 `sha256sum`，GitHub CLI 的登录在联网电脑完成。选一个新的暂存目录执行：

```bash
set -e
set -o pipefail
REPO=fluncyyyyyy/Lenovo-loc
TAG=v2026.11.26
STAGE="$PWD/lenovo-staging-$TAG"
ASSETS="$STAGE/release-assets"
BUNDLE_NAME="Lenovo-loc-$TAG-offline.tar"
mkdir -p "$ASSETS"
git clone --depth 1 --branch "$TAG" "https://github.com/$REPO.git" "$STAGE/Lenovo-loc"
gh release download "$TAG" --repo "$REPO" --dir "$ASSETS"
(cd "$ASSETS" && sha256sum -c SHA256SUMS)

cd "$STAGE/Lenovo-loc"
mkdir -p third_party/sam3 weights
tar -xzf "$ASSETS/sam3-source-f1647e8.tar.gz" --strip-components=1 -C third_party/sam3
cat "$ASSETS"/sam3-1-multiplex-weights.tar.part0[0-6] | tar -xf - -C weights
tar -xf "$ASSETS/eigenplaces-weights.tar" -C weights
python3 fetch_semrayloc.py

test -s weights/eigenplaces.pth
test -s weights/sam3.1_multiplex.safetensors
tar --exclude=.git -cf "$STAGE/$BUNDLE_NAME" -C "$STAGE" Lenovo-loc
(cd "$STAGE" && sha256sum "$BUNDLE_NAME" > "$BUNDLE_NAME.sha256")
```

SemRayLoc 获取脚本固定上游提交并逐文件验哈希，转运时保留 `third_party/semrayloc/`。完整解包后车上用本地文件运行。Release 还提供 EigenPlaces 和 RTAB-Map 的上游源码。使用已安装的兼容 RTAB-Map core 时，直接编译本项目的 `native/` 适配器即可。

### 缺少机载运行环境时

源码和权重包需要机载系统安装运行依赖。先在联网电脑按目标机的 Ubuntu 版本、CPU 架构、Python 和已安装包状态备齐以下安装文件，再一起转运。已能通过第 3 节预检的机载环境可以直接沿用。

| 依赖 | 准备方式 |
|---|---|
| ROS 2 与 C++ 构建环境 | 对 Ubuntu 22.04 / Humble，备齐下面命令中的开发库、ROS 消息与 TF 支持及其传递依赖。ROS 底盘、相机和其他现有工作区按现场启动流程使用。 |
| Jetson CUDA 和 PyTorch | 按 L4T/JetPack 选 NVIDIA 的安装组件与 Python wheel，准备配套的 `torchvision` 及其系统依赖。 |
| 额外 Python 库 | 在匹配的设备环境验证 `requirements-extra.txt` 对应的依赖闭包，准备本地 wheel 目录和锁定清单。把 SAM 3.1 推理实际需要的依赖（含该环境对应的 Triton）一并准备并验证。锁定清单里的 Torch 包使用适配目标 GPU 的版本。 |

系统包可在匹配目标机架构、Ubuntu 版本和已安装包状态的联网环境中准备。完成 ROS 软件源配置后，以 Humble 为例，可在该联网环境用以下命令下载所需包。若某个依赖已装在联网环境、车上缺失，也要把它对应的 `.deb` 收进目录。

```bash
DEB_DIR="$PWD/lenovo-offline-debs"
mkdir -p "$DEB_DIR/partial"
sudo apt-get update
sudo apt-get -o "Dir::Cache::archives=$DEB_DIR" --download-only install \
  ros-humble-ros-base ros-humble-rtabmap ros-humble-message-filters \
  ros-humble-tf2-ros ros-humble-tf2-ros-py cmake build-essential \
  libopencv-dev python3-opencv python3-venv
```

如需新建隔离环境，使用与 ROS 2 绑定相同版本的 Python 创建 `--system-site-packages` 虚拟环境，并把 `ACTIVE_RELOC_PYTHON` 指向其中的解释器。联网端准备的 wheel 目录应包含锁定清单和完整依赖。以下在车上执行，路径替换为实际转运目录和解释器：

```bash
DEB_DIR=/absolute/path/to/lenovo-offline-debs
WHEELHOUSE=/absolute/path/to/python-wheelhouse
export ACTIVE_RELOC_PYTHON=/absolute/path/to/robot-venv/bin/python
sudo apt-get --no-download install "$DEB_DIR"/*.deb
"$ACTIVE_RELOC_PYTHON" -m pip install --no-index --find-links "$WHEELHOUSE" \
  -r "$WHEELHOUSE/requirements.lock"
```

若系统或 Python 安装报告缺包，记录完整包名和版本，回联网电脑补齐。实车部署使用与硬件匹配且经过预检的 CUDA 环境。

## 3. 转运、解包和预检

联网端和机载机能在局域网互访时，可通过已有授权 SSH 传送部署包与校验文件，例如：

```bash
CAR_LOGIN='operator@car-host' # 用现场 SSH 登录目标替换
ssh "$CAR_LOGIN" 'mkdir -p "$HOME/lenovo-deploy"'
scp "$STAGE/$BUNDLE_NAME" "$STAGE/$BUNDLE_NAME.sha256" "$CAR_LOGIN:~/lenovo-deploy/"
```

也可用 U 盘传送同样两个文件，以及第 2 节准备的系统和 Python 安装文件。在机载机上，进入存放压缩包和校验文件的目录。将 `BUNDLE_NAME` 改为实际文件名：

```bash
BUNDLE_NAME=Lenovo-loc-v2026.11.26-offline.tar
sha256sum -c "$BUNDLE_NAME.sha256" || exit 1
INSTALL_DIR="$HOME/lenovo-deploy/v2026.11.26"
mkdir -p "$INSTALL_DIR"
tar -xf "$BUNDLE_NAME" -C "$INSTALL_DIR"
cd "$INSTALL_DIR/Lenovo-loc"

source /opt/ros/humble/setup.bash
# 若使用现有 ROS overlay，设置为它的实际 setup.bash 路径。
# export ACTIVE_RELOC_ROS_OVERLAY=/path/to/robot_ws/install/setup.bash
if [ -n "${ACTIVE_RELOC_ROS_OVERLAY:-}" ]; then
  source "$ACTIVE_RELOC_ROS_OVERLAY"
fi
export ACTIVE_RELOC_PYTHON=/path/to/verified/python3
export PYTHONPATH="$PWD/third_party/sam3${PYTHONPATH:+:$PYTHONPATH}"
bash build-native.sh || exit 1
ldd build/active_reloc_geometry | grep 'not found' || true
"$ACTIVE_RELOC_PYTHON" - <<'PY'
import cv2, rclpy, message_filters, tf2_ros
import torch
import sam_runtime
print("OpenCV", cv2.__version__)
print("PyTorch", torch.__version__, "CUDA", torch.version.cuda)
if not torch.cuda.is_available():
    raise SystemExit("CUDA unavailable")
print(torch.cuda.get_device_name(0), torch.empty(1, device="cuda"))
PY
```

`ACTIVE_RELOC_PYTHON` 示例路径需替换。如果车上 ROS 2 和 GPU 包都在系统 Python，设为 `/usr/bin/python3`。运行脚本会自动加载默认 Humble 环境和已指定的 overlay。确认 `ldd` 未报缺失库，Python 预检能打印 GPU 名称。后续每个新终端加载相同的 ROS、overlay 和解释器设置。

## 4. 每轮 S1 都单独准备

先按统一控制台现有方式采完本轮 S1，正常结束并保存建图会话。取本轮 RTAB-Map SQLite 数据库，通常在该会话的 `mapping/session.db`，并确认它保有优化位姿、同步的 RGB-D 关键帧和相机内参。使用这台车本轮的标定文件，支持现有 `T_imu_base` OpenCV YAML 或 `forward_x`、`left_y`、`z` 和 `yaw_deg` 字段的平面外参文件。前三个字段单位为米，角度为度。

```bash
S1_DB=/absolute/path/to/current/s1/mapping/session.db
S1_MAP=/absolute/path/to/current/s1/lenovo-reference
EXTRINSIC=/absolute/path/to/current/camera-extrinsic.yaml
test -s "$S1_DB" && test -s "$EXTRINSIC" || exit 1
bash run.sh export-s1 "$S1_DB" "$S1_MAP" --extrinsic "$EXTRINSIC"
bash run.sh prepare-s1 --reference-map "$S1_MAP"
bash run.sh check --reference-map "$S1_MAP"
```

`export-s1` 需要尚未存在的新输出目录。已从现有流程得到本轮 schema-v2 地图，而且有 RGB-D、标定与 EigenPlaces 2048 特征时，从 `prepare-s1` 开始。它生成 `semantic_rays.npz`，记录地图各候选位置朝各方向预期看到墙、门、窗的位置和距离，用于自旋粗定位。地图位姿或元数据修改后，需重新生成模板并重启节点。自检中应看到 `Native RGB-D self-match OK`、`EigenPlaces OK` 和 `SAM 3.1 and S1 rays OK`。这三项是预检，实车三帧锁定在第 6 节验收。

## 5. 核对传感器，启动节点

用现有流程启动传感器和里程计。机载节点和监控终端使用与现有相机、里程计相同的 `ROS_DOMAIN_ID` 及发现配置。下表列出默认值，现场话题名不同则通过参数覆盖。

| 输入 | 默认话题 | 参数 |
|---|---|---|
| RGB | `/camera/color/image_raw` | `rgb_topic` |
| 对齐到彩色的深度 | `/camera/depth/image_raw` | `depth_topic` |
| 彩色标定 | `/camera/color/camera_info` | `camera_info_topic` |
| 里程计 | `/odom` | `odom_topic` |

先用 `ros2 topic list -t` 核对话题。以下以默认话题和示例坐标系为例，应用现场值：

```bash
ros2 topic list -t
ros2 topic echo /camera/color/image_raw --once --field header --qos-profile sensor_data
ros2 topic echo /camera/depth/image_raw --once --field header --qos-profile sensor_data
ros2 topic echo /camera/color/camera_info --once --qos-profile sensor_data
ros2 topic echo /odom --once --qos-profile sensor_data
# 将示例光学 frame 换成上面读到的实际 frame_id。
ros2 run tf2_ros tf2_echo base_link camera_color_optical_frame
```

RGB、对齐深度和 CameraInfo 需为同一彩色光学坐标系、同一分辨率，且图像时间戳和里程计使用同一时钟。深度支持毫米 `16UC1` 或米 `32FC1`。里程计消息的 `header.frame_id` 和 `child_frame_id` 默认分别是 `odom`、`base_link`，实际值不同时通过 `odom_frame`、`base_frame` 设置。

```bash
bash run.sh --ros-args -p "reference_map:=$S1_MAP"
```

如需改话题，在同一命令的 `--ros-args` 后继续加参数，例如 `-p depth_topic:=/camera/aligned_depth_to_color/image_raw`。等待终端输出 `Ready. Call /active_reloc/start`，然后进入实车试验。节点预热发生在 Ready 前。

## 6. 新位置实操和验收

1. 在授权的试验区域把车放到 S1 覆盖内的新起点。先开两个监控终端，分别订阅状态和位姿。位姿是锁定时单次发布的结果，所以先订阅再开始。
2. 从第三个终端调用 `start`。看到 `success: true` 后，通过现有手柄或控制台的运动授权原地旋转取景。已经锁定可结束旋转。转完还未锁定，可在同一会话内从不同朝向继续取景，在可通行范围内按现场方式短距离换视角。这样已积累的粗候选和通过配准的帧继续参与确认。
3. 状态出现 `stage=locked`、`agreement >= 3`，且 `support_stamps` 有至少三个不同时间戳，同时收到了 `/active_reloc/pose`，才记为本轮三帧一致锁定。结合现场已知起点和朝向核对位姿，记录是否正确。位置输出默认参考系为 `ref_map`。`/active_reloc/next_view` 是 `odom` 坐标系中的建议取景位姿，由现场人员决定是否执行。

```bash
# 监控终端 1
ros2 topic echo /active_reloc/status

# 监控终端 2
ros2 topic echo /active_reloc/pose

# 操作终端
ros2 service call /active_reloc/start std_srvs/srv/Trigger '{}'

# 在现场结束取景后，停止尚在运行的重定位会话
ros2 service call /active_reloc/stop std_srvs/srv/Trigger '{}'
```

计时用锁定事件中的 `elapsed_s`，从服务接受 `start` 开始，含新位置实际取景与匹配时间。记录 `session`、`elapsed_s`、`within_budget`、`coarse`、`search` 和 `support_stamps`。节点默认以 30 秒作为报告门槛，超过后仍可在原会话继续等新的观测。机载性能目标为 15–20 秒，需在探索并行的工况下测量。部署完成的验收至少应有一次真实取景的正确锁定，性能验收再在多个不同起点重复，保留超时和失败轮次。Jetson 上可用 `tegrastats --interval 1000` 同时记录 CPU、GPU 和内存负载。

默认日志在 `~/.ros/active_reloc.jsonl`。可用 `-p status_log:=/绝对路径/本轮日志.jsonl` 写入单独文件。结束后在前台节点终端按 Ctrl+C。下一轮 S1 按第 4 节生成新目录，再用新的 `reference_map` 启动。

## 7. 现场排查与交接记录

| 现象 | 排查 |
|---|---|
| CMake 找不到 RTAB-Map 或 `ldd` 有缺库 | 加载车载 ROS 环境及 overlay，确认已安装包含 `RTABMapConfig.cmake` 的 core 开发包。非默认安装可传 `bash build-native.sh -DRTABMap_DIR=/实际配置目录`。 |
| 无 CUDA、SAM 加载失败或显存不足 | 用第 3 节同一个解释器验证 Torch 和 GPU，核对 JetPack、CUDA、Torch、torchvision、Triton 与 SHA-256，记录报错和机载负载。 |
| `Missing` 或 `Semantic rays do not match this S1` | 确认 `reference_map` 指向当前轮次，运行 `prepare-s1` 重建并重启。 |
| `S1 has no optimized poses` | 回到本轮建图流程，正常结束并确认保存了优化位姿和 RGB-D 的数据库，再导出。 |
| `Awaiting camera info and odometry topics` | 先检查 ROS 域、话题发现、CameraInfo 和里程计的父子坐标系。收到数据后再调用 `start`。 |
| `waiting_fresh_frame` 或 TF / 分辨率异常 | 检查时间同步、RGB/深度对齐、CameraInfo 和拍摄时刻的 TF。 |
| `coarse` 一直为空 | 原地旋转并核对里程计漂移。当前节点在起转点附近累积语义观测，墙、门、窗被遮挡或出现明显平移时，候选可能不更新。视觉仍可继续匹配。 |
| `coarse` 有候选但迟迟未 `locked` | 查看 `pairs` 中的几何通过情况和 `agreement`，继续取独立视角，并核对地图覆盖、尺度和相机外参。实车验收以三帧锁定为准。 |

交接时保存机载系统与软件版本、部署提交和 Release、当前 S1 会话及参考目录、实际 ROS 域及四个话题、标定文件路径、预检输出，以及每轮实车的锁定结果和耗时。账号与访问凭证通过现有授权渠道交接。
