"""Humble adapter for live aligned RGB-D, odometry, and advisory view selection."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import tempfile
from threading import Condition, Thread
from time import monotonic

import cv2
import message_filters
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener
import torch

from core import FrameConsensus, ReferenceSearch, compose, independent_view, inverse, wrap
from eigenplaces_model import EigenPlaces, describe_rgb
from map_folder import MapFolder, map_digest
from native_bridge import NativeGeometry
from planner import ViewPlanner, action_time, near_confirmations, scan_step

ROOT = Path(__file__).resolve().parent


def stamp_ns(stamp):
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def yaw_of(q):
    return math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))


def optical_matrix(transform):
    q = transform.rotation
    values = np.array([q.x, q.y, q.z, q.w])
    norm = np.linalg.norm(values)
    if not np.isfinite(norm) or norm < 1e-8:
        raise ValueError("invalid camera quaternion")
    x, y, z, w = values/norm
    out = np.eye(4)
    out[:3, :3] = [
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ]
    out[:3, 3] = [transform.translation.x, transform.translation.y, transform.translation.z]
    if not np.isfinite(out).all():
        raise ValueError("invalid camera extrinsic")
    return out


def odom_at(samples, stamp):
    left = None
    for right in samples:
        if right[0] >= stamp:
            if left is None:
                return right[1] if right[0]-stamp <= 80_000_000 else None
            if right[0]-left[0] > 200_000_000:
                nearest = min((left,right), key=lambda entry: abs(entry[0]-stamp))
                return nearest[1] if abs(nearest[0]-stamp) <= 80_000_000 else None
            a, b = left[1], right[1]
            t = (stamp-left[0])/(right[0]-left[0])
            return (a[0]+t*(b[0]-a[0]), a[1]+t*(b[1]-a[1]), wrap(a[2]+t*wrap(b[2]-a[2])))
        left = right
    return left[1] if left is not None and stamp-left[0] <= 80_000_000 else None


@dataclass
class Calibration:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    T_base_camera: np.ndarray

    @property
    def k(self):
        return self.fx, self.fy, self.cx, self.cy


@dataclass
class Run:
    generation: int
    started: float
    origin: tuple
    consensus: FrameConsensus = field(default_factory=FrameConsensus)
    regions: list = field(default_factory=list)
    views: list = field(default_factory=list)
    accepted_view: object = None
    failures: int = 0
    last_semantic_at: float = 0.


def decode_color(msg):
    encodings = {"rgb8": (3, cv2.COLOR_RGB2BGR), "bgr8": (3, None),
                 "rgba8": (4, cv2.COLOR_RGBA2BGR), "bgra8": (4, cv2.COLOR_BGRA2BGR)}
    if msg.encoding not in encodings:
        raise ValueError(f"unsupported color encoding {msg.encoding}")
    channels, conversion = encodings[msg.encoding]
    raw = np.ndarray((msg.height, msg.width, channels), dtype=np.uint8, buffer=bytes(msg.data),
                     strides=(msg.step, channels, 1))
    return cv2.cvtColor(raw, conversion) if conversion is not None else np.ascontiguousarray(raw)


def decode_depth(msg):
    if msg.encoding not in ("16UC1", "32FC1", "mono16"):
        raise ValueError(f"unsupported depth encoding {msg.encoding}")
    is_meters = msg.encoding == "32FC1"
    dtype = np.dtype((">" if msg.is_bigendian else "<") + ("f4" if is_meters else "u2"))
    arr = np.ndarray((msg.height, msg.width), dtype=dtype, buffer=bytes(msg.data),
                     strides=(msg.step, dtype.itemsize))
    if is_meters:
        valid = np.isfinite(arr) & (arr > 0.) & (arr <= 65.535)
        return np.rint(np.where(valid, arr, 0.)*1000.).astype(np.uint16)
    return np.ascontiguousarray(arr, dtype=np.uint16)


class ActiveReloc(Node):
    def __init__(self):
        super().__init__("active_reloc")
        p = self.declare_parameter
        reference_map = p("reference_map", "").value
        if not reference_map:
            raise ValueError("Set -p reference_map:=/path/to/the/current_s1")
        reference_dir = Path(reference_map).expanduser().resolve(strict=True)
        reference = MapFolder(str(reference_dir))
        self.search = ReferenceSearch(reference)
        self.planner = ViewPlanner(reference)
        self.geometry = NativeGeometry(p("native_binary", str(ROOT/"build/active_reloc_geometry")).value,
            reference, p("geometry_parameters", str(ROOT/"geometry.json")).value,
            float(p("registration_timeout_s", 2.5).value))
        self.frame_age = float(p("max_capture_age_s", .9).value)
        self.semantic_interval = float(p("semantic_interval_s", 1.2).value)
        self.budget_s = float(p("report_budget_s", 30.).value)
        self.base_frame = p("base_frame", "base_link").value
        self.odom_frame = p("odom_frame", "odom").value
        self.ref_frame = p("reference_frame", "ref_map").value
        log_path = Path(p("status_log", str(Path.home()/".ros/active_reloc.jsonl")).value).expanduser()
        self.log = None
        if str(log_path) != ".":
            log_path.parent.mkdir(parents=True, exist_ok=True)
            self.log = log_path.open("a", encoding="utf-8", buffering=1)
        device = p("device", "cuda").value
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but the current Python has no usable CUDA runtime")
        self.device = device
        torch.set_num_threads(int(p("torch_cpu_threads", 2).value))
        cv2.setNumThreads(1)
        self.model = EigenPlaces().eval().to(device)
        weights = p("eigen_weights", str(ROOT/"weights/eigenplaces.pth")).value
        self.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
        warm = reference.image(reference.ids[0])
        if warm is None:
            raise ValueError("S1 reference color frame not readable")
        describe_rgb(self.model, cv2.cvtColor(warm, cv2.COLOR_BGR2RGB), self.device)
        self.predictor = self.semantic = self.semantic_worker = self.semantic_directory = None
        if bool(p("semantic_enabled", True).value):
            if not device.startswith("cuda"):
                raise RuntimeError("SAM 3.1 requires the CUDA deployment; set semantic_enabled:=false for visual-only tests")
            from sam_runtime import load_predictor, segment_image
            from semantic import SemanticSpin
            template = p("semantic_template", str(reference_dir/"semantic_rays.npz")).value
            self.semantic = SemanticSpin(reference, template, map_digest(reference_dir))
            checkpoint = p("sam_checkpoint", str(ROOT/"weights/sam3.1_multiplex.safetensors")).value
            with torch.inference_mode():
                self.predictor, _ = load_predictor(Path(checkpoint).resolve(strict=True))
            self.segment_image = segment_image
            self.semantic_directory = tempfile.TemporaryDirectory(dir="/dev/shm" if Path("/dev/shm").is_dir() else None)
            self.semantic_worker = ThreadPoolExecutor(max_workers=1)
            self.semantic_worker.submit(self.segment, warm).result()
        self.condition = Condition()
        self.shutdown = False
        self.generation = 0
        self.started = None
        self.started_stamp = None
        self.latest = None
        self.last_stamp = None
        self.camera_info = None
        self.odom = deque(maxlen=400)
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.create_subscription(CameraInfo,p("camera_info_topic","/camera/color/camera_info").value,
                                 self.on_camera_info,qos_profile_sensor_data)
        self.create_subscription(Odometry,p("odom_topic","/odom").value,self.on_odom,qos_profile_sensor_data)
        self.rgb = message_filters.Subscriber(self, Image, p("rgb_topic","/camera/color/image_raw").value,
                                              qos_profile=qos_profile_sensor_data)
        self.depth = message_filters.Subscriber(self, Image, p("depth_topic","/camera/depth/image_raw").value,
                                                qos_profile=qos_profile_sensor_data)
        self.sync = message_filters.ApproximateTimeSynchronizer([self.rgb,self.depth], queue_size=5,
                    slop=float(p("rgb_depth_slop_s", .035).value))
        self.sync.registerCallback(self.on_rgbd)
        self.status = self.create_publisher(String,"~/status",10)
        self.pose = self.create_publisher(PoseStamped,"~/pose",10)
        self.hint = self.create_publisher(PoseStamped,"~/next_view",10)
        self.create_service(Trigger,"~/start",self.start)
        self.create_service(Trigger,"~/stop",self.stop)
        self.thread = Thread(target=self.work, name="active-reloc-worker")
        self.thread.start()
        self.get_logger().info(f"Ready. Call /{self.get_name()}/start at the test start. View goals are advisory.")

    def on_camera_info(self, msg):
        self.camera_info = msg

    def on_odom(self, msg):
        if msg.header.frame_id != self.odom_frame or msg.child_frame_id != self.base_frame:
            return
        stamp = stamp_ns(msg.header.stamp)
        p = msg.pose.pose
        pose = (p.position.x,p.position.y,yaw_of(p.orientation))
        if not all(np.isfinite(pose)):
            return
        with self.condition:
            if not self.odom or stamp > self.odom[-1][0]:
                self.odom.append((stamp,pose))

    def on_rgbd(self, color, depth):
        stamp = stamp_ns(color.header.stamp)
        with self.condition:
            if self.started is None or self.camera_info is None or stamp < self.started_stamp:
                return
            if self.last_stamp is not None and stamp <= self.last_stamp:
                return
            self.last_stamp = stamp
            self.latest = (self.generation,color,depth,self.camera_info)
            self.condition.notify()

    def start(self, request, response):
        with self.condition:
            if self.camera_info is None or not self.odom:
                response.message = "Awaiting camera info and odometry topics"
                return response
            self.generation += 1
            self.started = monotonic()
            self.started_stamp = self.get_clock().now().nanoseconds
            self.latest = self.last_stamp = None
        response.success = True
        response.message = f"Relocalization session {self.generation} started"
        return response

    def stop(self, request, response):
        with self.condition:
            self.generation += 1
            self.started = self.latest = None
        response.success = True
        response.message = "Relocalization stopped"
        return response

    def segment(self, color):
        with torch.inference_mode():
            resized = cv2.resize(color,(640,360),interpolation=cv2.INTER_AREA)
            masks, _ = self.segment_image(self.predictor,resized,self.semantic_directory.name)
        return masks

    def camera(self, info, color, depth):
        frame = color.header.frame_id
        if not frame or frame != depth.header.frame_id or frame != info.header.frame_id:
            raise ValueError("RGB, aligned depth and camera info must share the color optical frame")
        size = (color.width,color.height)
        if size != (depth.width,depth.height) or size != (info.width,info.height):
            raise ValueError("RGB, depth and camera info sizes disagree")
        k = (info.k[0],info.k[4],info.k[2],info.k[5])
        if not all(np.isfinite(k)) or not all(v>0 for v in k[:2]):
            raise ValueError("camera intrinsics unavailable")
        tf = self.tf.lookup_transform(self.base_frame,frame,Time.from_msg(color.header.stamp))
        return Calibration(*size,*k,optical_matrix(tf.transform))

    def publish_pose(self, publisher, frame, pose, stamp):
        msg = PoseStamped()
        msg.header.frame_id = frame
        msg.header.stamp = stamp
        msg.pose.position.x, msg.pose.position.y = map(float, pose[:2])
        msg.pose.orientation.z = math.sin(pose[2]/2.)
        msg.pose.orientation.w = math.cos(pose[2]/2.)
        publisher.publish(msg)

    def emit(self, row):
        status = String(data=json.dumps(row, ensure_ascii=False, allow_nan=False))
        self.status.publish(status)
        if self.log is not None:
            self.log.write(status.data+"\n")

    def next_view(self, run, offset):
        position = np.array(offset)
        evidence = list(run.consensus.evidence.values())
        if run.accepted_view is not None:
            near = next((pose for pose in near_confirmations(run.accepted_view,position,run.views)
                         if action_time(position,pose)<2.9),None)
            if near is not None:
                return near
        if run.regions or evidence:
            target = next((pose for pose in self.planner.proposals(position,run.views,run.regions,evidence)
                           if action_time(position,pose)<2.9),None)
            if target is not None:
                return target
        return scan_step(position,run.views)

    def work(self):
        run, pending = None, None
        query_id = 0
        while True:
            with self.condition:
                self.condition.wait_for(lambda:self.shutdown or self.latest is not None)
                if self.shutdown:
                    return
                generation,color,depth,info = self.latest
                self.latest = None
                started = self.started
                odometry = tuple(self.odom)
            if started is None:
                continue
            stamp = stamp_ns(color.header.stamp)
            age = (self.get_clock().now().nanoseconds-stamp)/1e9
            odom = odom_at(odometry,stamp)
            if age<-.10 or age>self.frame_age or odom is None:
                self.emit(dict(stage="waiting_fresh_frame",camera_age_s=age,odom_available=odom is not None))
                continue
            if run is None or run.generation != generation:
                run = Run(generation,started,odom)
                if self.semantic is not None:
                    self.semantic.reset()
            offset = compose(inverse(run.origin),odom)
            if not independent_view(offset,run.views):
                continue
            try:
                cal = self.camera(info,color,depth)
                bgr, millimetres = decode_color(color),decode_depth(depth)
                if pending is not None and pending[0].done():
                    future, epoch, old_camera, old_depth, old_yaw = pending
                    pending = None
                    if epoch == generation:
                        self.semantic.m = old_camera
                        self.semantic.project(old_depth,future.result(),old_yaw)
                        run.regions, _, _ = self.semantic.estimate()
                if (self.semantic_worker is not None and pending is None and not run.consensus.evidence and
                    np.hypot(*offset[:2])<.03 and monotonic()-run.last_semantic_at>=self.semantic_interval):
                    pending = (self.semantic_worker.submit(self.segment,bgr),generation,cal,millimetres,offset[2])
                    run.last_semantic_at = monotonic()
                query_id += 1
                description = describe_rgb(self.model,cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),self.device)
                priors = run.regions
                if run.consensus.evidence:
                    x,y,yaw = next(reversed(run.consensus.evidence.values()))
                    priors = [dict(x=x,y=y,yaw=yaw),*priors]
                shortlist,local,scored = self.search.rank(description, offset, priors,
                    bool(run.consensus.evidence or run.failures%4!=3))
                run.views.append(offset)
                checks = []
                if shortlist:
                    self.geometry.write_query(bgr,millimetres)
                for ref_id,score in shortlist:
                    with self.condition:
                        if self.generation != generation or self.shutdown:
                            break
                    pair = self.geometry.match(query_id,ref_id,stamp/1e9,cal.k,cal.T_base_camera)
                    checks.append(dict(ref_id=ref_id,similarity=score,inliers=pair["inliers"],
                                       passed=bool(pair["success"]),message=pair["message"]))
                    if not pair["success"]:
                        continue
                    world_frame = compose(self.geometry.reference.poses[ref_id],pair["transform"])
                    run.consensus.add(stamp,compose(world_frame,inverse(offset)))
                    run.accepted_view = np.array(offset)
                    break
                run.failures = 0 if any(check["passed"] for check in checks) else run.failures+1
                elapsed = monotonic()-started
                with self.condition:
                    if self.generation != generation or self.shutdown:
                        continue
                    locked = run.consensus.locked
                    if locked is not None:
                        world = compose(locked,offset)
                        self.publish_pose(self.pose,self.ref_frame,world,color.header.stamp)
                        self.started = self.latest = None
                    else:
                        world = None
                        target = self.next_view(run,offset)
                        self.publish_pose(self.hint,self.odom_frame,compose(run.origin,target),
                                          self.get_clock().now().to_msg())
                self.emit(dict(stage="locked" if locked is not None else "observing",session=generation,
                               elapsed_s=elapsed,camera_age_s=age,within_budget=elapsed<self.budget_s,
                               new_frame=query_id,frame_stamp_ns=stamp,pose=world,coarse=run.regions,
                               search="local" if local else "global",scored=scored,pairs=checks,
                               agreement=len(run.consensus.support),support_stamps=run.consensus.support))
            except (OSError, RuntimeError, ValueError, TransformException) as exc:
                self.get_logger().warning(str(exc), throttle_duration_sec=2.0)
                self.emit(dict(stage="waiting",reason=str(exc),session=generation))

    def close(self):
        with self.condition:
            self.shutdown = True
            self.condition.notify()
        self.thread.join()
        if self.semantic_worker is not None:
            self.semantic_worker.shutdown(wait=True,cancel_futures=True)
            self.semantic_directory.cleanup()
        self.geometry.close()
        if self.log is not None:
            self.log.close()


def main():
    rclpy.init()
    node = None
    try:
        node = ActiveReloc()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.close()
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

