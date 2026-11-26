# Lenovo-loc

首次接手部署请看[实车部署与交接手册](docs/DEPLOYMENT.md)，包含联网下载、机载离线安装、每轮 S1 准备和实车验收。

面向 ROS 2 小车的 RGB-D 重定位。小车在新起点转动时，把不同朝向的实时图像和深度按里程计方向积累为语义射线。SAM 3.1 提取墙、门、窗，SemRayLoc 计算候选位置和朝向。EigenPlaces 优先检索候选附近的 S1 关键帧，RTAB-Map 做几何验证。旋转中可以提前确认，转完可继续匹配。只有三张不同的实时图像通过一致性验证后，节点才发布位姿。

## 安装

在车载机配置 ROS 2、OpenCV 开发库、RTAB-Map core 和车载 CUDA/PyTorch。几何后端在 Ubuntu 22.04、ROS 2 Humble、RTAB-Map core 0.23.13 上验证。若现有 ROS 工作区提供依赖，可将其 `setup.bash` 路径设为 `ACTIVE_RELOC_ROS_OVERLAY`。

```bash
git clone https://github.com/fluncyyyyyy/Lenovo-loc.git
cd Lenovo-loc
python3 fetch_semrayloc.py
git clone https://github.com/facebookresearch/sam3.git third_party/sam3
git -C third_party/sam3 checkout f1647e8d0c1d280991f4d1b7d974c2704537fe66
bash build-native.sh
```

`ACTIVE_RELOC_PYTHON` 默认使用 `python3`，可设为能同时导入 ROS 2 Python、PyTorch 和 OpenCV 的解释器。额外 Python 依赖见 `requirements-extra.txt`。将已有 EigenPlaces ResNet-50 2048 和 SAM 3.1 multiplex safetensors 分别放入本地 `weights/eigenplaces.pth`、`weights/sam3.1_multiplex.safetensors`，或通过命令行参数指定。

## 每次采完 S1 后准备当轮参考地图

按现有流程实时采集本轮 S1。正常结束并保存 RTAB-Map 会话后，从本轮数据库导出 RGB-D 关键帧、优化位姿和 EigenPlaces 特征。对同一批关键帧运行 SAM 3.1，生成该地图的结构射线模板。

```bash
S1_DB=/data/run-001/session.db
S1_MAP=/data/run-001/reference
EXTRINSIC=/data/calibration/camera-extrinsic.yaml
bash run.sh export-s1 "$S1_DB" "$S1_MAP" --extrinsic "$EXTRINSIC"
bash run.sh prepare-s1 --reference-map "$S1_MAP"
bash run.sh check --reference-map "$S1_MAP"
```

`export-s1` 读取带优化位姿和对齐 RGB-D 的 RTAB-Map SQLite 数据库。`--extrinsic` 接受现有 `T_imu_base` OpenCV YAML，或使用 `forward_x`、`left_y`、`z`（米）和 `yaw_deg`（度）描述相机在 `base_link` 中的平面外参。运行时实时 RGB-D 须提供相机标定和外参 TF。

若现有建图流程已导出 schema-v2 参考库，且带 EigenPlaces 特征、RGB-D 关键帧和标定，可从 `prepare-s1` 开始。它默认从当轮轨迹分散采样最多 26 个关键帧，可用 `--max-frames` 调整。射线在开始重定位前生成，实时重定位计时从调用 `start` 开始。每轮使用一个新目录。节点启动时校验射线模板与本轮地图元数据和位姿的指纹。

## 在新位置开始重定位

```bash
bash run.sh --ros-args -p reference_map:="$S1_MAP"
```

启用另一轮 S1 时，停止当前节点，换成这轮的 `S1_MAP` 并重新启动。启动后在另一个终端调用服务，根据当前试验流程执行原地旋转，查看输出。

```bash
ros2 service call /active_reloc/start std_srvs/srv/Trigger '{}'
ros2 topic echo /active_reloc/status
ros2 topic echo /active_reloc/next_view
ros2 topic echo /active_reloc/pose
ros2 service call /active_reloc/stop std_srvs/srv/Trigger '{}'
```

| 输入 | 默认话题 |
|---|---|
| RGB | `/camera/color/image_raw` |
| 对齐深度 | `/camera/depth/image_raw` |
| 彩色标定 | `/camera/color/camera_info` |
| 里程计 | `/odom` |

可通过 ROS 参数 `rgb_topic`、`depth_topic`、`camera_info_topic`、`odom_topic`、`base_frame`、`odom_frame` 调整接线。节点发布的取景建议位于 `odom` 坐标系，底盘由现有控制流程操作。确认位姿默认发布在 `ref_map` 中，可用 `reference_frame` 指定。状态和 `~/.ros/active_reloc.jsonl` 记录候选与确认耗时。

## 上游实现

语义及深度似然、位置候选提取使用 [SemRayLoc](https://github.com/TAU-VAILab/SemRayLoc/tree/072b7a3d6056c44ad95d08b269bdd296fc3eadab)。分割使用 [SAM 3.1](https://github.com/facebookresearch/sam3/tree/f1647e8d0c1d280991f4d1b7d974c2704537fe66)。视觉检索使用 [EigenPlaces](https://github.com/gmberton/EigenPlaces)。`native/geometry.cpp` 使用 [RTAB-Map](https://github.com/introlab/rtabmap) 的原版视觉配准，保留所用 RTAB-Map 代码的版权声明。仓库包含源码和构建配置。采集数据、生成的参考图库、上游依赖和权重在部署端单独准备。
