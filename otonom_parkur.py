"""Gazebo Harmonic'teki Waffle ile parkur görevlerini yürütür."""

import argparse
import math
from pathlib import Path
import struct
import time
import xml.etree.ElementTree as ET
import zlib

from gorev_senaryosu import (
    BUS_STOPS, LIGHT_X, LIGHT_Y, LIGHT_Z, SIGN_GATES, START_PROFILES,
)
from trafik_levhalari import (
    SIGNS, camera_road_signs, load_road_sign_model, load_stop_model, stop_sign_bounds,
)

GOAL_RADIUS = 0.085
STOP_DISTANCE = 0.38  # LiDAR'in on yonunde, metre
DATA_TIMEOUT = 3.0
OBSTACLE_STATUS = "LiDAR: ön tarafta engel algılandı. Bekleniyor."
MERGE_TASK = "sag_seride_gecis"
MARKER_COLORS = {"isik": "red"}
MARKER_NAMES = {
    "gecit": "Yaya geçidi",
    "isik": "Kırmızı ışık",
}
DIRECTION_RULES = {
    "tt-26a": {"ileri", "sol"}, "tt-26b": {"ileri", "sag"},
    "tt-4": {"sag", "sol"}, "tt-36a": {"sag", "ileri"}, "tt-36b": {"sol"},
    "tt-35a": {"sag"}, "tt-35b": {"sol"}, "tt-35c": {"ileri"},
    "tt-35d": {"ileri", "sag"}, "tt-35e": {"ileri", "sol"},
    "tt-35g": {"sag"}, "tt-35h": {"sol"},
    "b-52a": {"ileri"},
}
SLOW_SIGNS = {"tt-37", "t-16", "tt-36a", "tt-36b", "b-50h", "b-50i", "b-49a", "p-3a"}
CAMERA_SLOW_SIGNS = SLOW_SIGNS | {"b-14a", "b-52a"}
ROAD_SIGN_ACTION_SIZE = 0.18


def scene_start(path):
    world = ET.parse(path).getroot().find("world")
    pose = world.findtext("model[@name='turtlebot3_waffle']/pose")
    if pose is None:
        pose = world.findtext("include/pose")
    if pose is not None:
        x, y, _, _, _, yaw = map(float, pose.split())
        for name, profile in START_PROFILES.items():
            start_x, start_y, start_yaw = profile.pose
            if math.hypot(x - start_x, y - start_y) < 0.01 and abs(
                math.remainder(yaw - start_yaw, math.tau)
            ) < 0.01:
                return name, profile
    raise ValueError("Sahnede tanımlı bir başlangıç bulunamadı. gorev_senaryosu.py ile yeniden oluştur.")


def odometry_to_world(x, y, yaw, spawn):
    start_x, start_y, start_yaw = spawn
    c, s = math.cos(start_yaw), math.sin(start_yaw)
    return start_x + c * x - s * y, start_y + s * x + c * y, math.remainder(yaw + start_yaw, math.tau)


def steering(x, y, yaw, goal_x, goal_y, goal_radius=GOAL_RADIUS, start=None):
    dx, dy = goal_x - x, goal_y - y
    distance = math.hypot(dx, dy)
    if distance <= goal_radius:
        return None
    aim_x, aim_y = goal_x, goal_y
    cross_track = 0.0
    if start is not None:
        start_x, start_y = start
        leg_x, leg_y = goal_x - start_x, goal_y - start_y
        leg_length = math.hypot(leg_x, leg_y)
        if leg_length > 0:
            along = ((x - start_x) * leg_x + (y - start_y) * leg_y) / leg_length
            cross_track = abs((x - start_x) * leg_y - (y - start_y) * leg_x) / leg_length
            lookahead = min(1.0, (max(0.0, along) + 0.30) / leg_length)
            aim_x, aim_y = start_x + lookahead * leg_x, start_y + lookahead * leg_y
    error = math.remainder(math.atan2(aim_y - y, aim_x - x) - yaw, math.tau)
    angular = max(-0.85, min(0.85, 1.7 * error))
    speed_limit = 0.10 if cross_track > 0.045 else 0.18
    linear = min(speed_limit, 0.75 * distance) * max(0, 1 - abs(error) / 0.20)
    return linear, angular


def forward_distance(scan):
    front = []
    for index, distance in enumerate(scan.ranges[:scan.count]):
        angle = math.remainder(scan.angle_min + index * scan.angle_step, math.tau)
        if abs(angle) <= 0.35:
            front.append((angle, distance))
    if not any(not math.isnan(distance) for _, distance in front):
        return None
    # Siralama, taramanin 0° / 360° birleşimindeki isabetleri yan yana getirir.
    ranges = [
        math.inf if math.isnan(distance) else max(0.0, distance)
        for _, distance in sorted(front)
    ]
    return min((max(a, b, c) for a, b, c in zip(ranges, ranges[1:], ranges[2:])),
               default=min(ranges))


def merge_lane_blocked(scan, position, profile):
    x, y, yaw = position
    heading = profile.pose[2]
    c, s = math.cos(heading), math.sin(heading)
    lane_x, lane_y = profile.merge_end
    sensor_x, sensor_y = x - 0.064 * math.cos(yaw), y - 0.064 * math.sin(yaw)
    hits = 0
    for index, distance in enumerate(scan.ranges[:scan.count]):
        if not math.isfinite(distance) or not 0 < distance <= 1.1:
            continue
        angle = yaw + scan.angle_min + index * scan.angle_step
        hit_x = sensor_x + distance * math.cos(angle)
        hit_y = sensor_y + distance * math.sin(angle)
        ahead = (hit_x - x) * c + (hit_y - y) * s
        lateral = -(hit_x - lane_x) * s + (hit_y - lane_y) * c
        if 0.02 < ahead < 0.75 and abs(lateral) < 0.15:
            hits += 1
    return hits >= 3


def sign_region(image, position, board):
    x, y, yaw = position
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = board[0] - x, board[1] - y
    forward = dx * c + dy * s - 0.069
    lateral = -dx * s + dy * c + 0.047
    if forward <= 0.10:
        return None
    focal = image.width / (2 * math.tan(1.02974 / 2))
    center = image.width / 2 - focal * lateral / forward
    width = focal * 0.20 / forward
    x0, x1 = max(0, int(center - width)), min(image.width, int(center + width))
    if x1 <= x0:
        return None
    return x0, 0, x1, image.height * 4 // 5


def frame_colors(image, region=None):
    stride = image.step or image.width * 3
    if stride < image.width * 3 or image.height * stride > len(image.data):
        return None
    rgb = image.data
    hits = dict.fromkeys(("red", "green", "blue"), 0)
    left, top, right, bottom = region or (0, image.height // 8, image.width, image.height * 7 // 8)
    rows = range(top, bottom, max(1, image.height // 120))
    columns = range(left * 3, right * 3, 3 * max(1, image.width // 200))
    for row in rows:
        start = stride * row
        for column in columns:
            offset = start + column
            r, g, b = rgb[offset:offset + 3]
            if r > 105 and r > 1.55 * max(g, b):
                hits["red"] += 1
            elif g > 105 and g > 1.55 * max(r, b):
                hits["green"] += 1
            elif b > 105 and b > 1.6 * max(r, g):
                hits["blue"] += 1
    minimum = max(6, len(rows) * len(columns) // 1100)
    return {color for color, count in hits.items() if count >= minimum}


def save_camera_frame(image, path):
    def chunk(kind, data):
        payload = kind + data
        return struct.pack(">I", len(data)) + payload + struct.pack(">I", zlib.crc32(payload))

    width, height = image.width, image.height
    stride = image.step or width * 3
    pixels = image.data
    rows = b"".join(b"\0" + pixels[row * stride:row * stride + width * 3] for row in range(height))
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
                     + chunk(b"IDAT", zlib.compress(rows, 3)) + chunk(b"IEND", b""))


# The apparent panel height is measured as a fraction of the image width.
# This keeps the stopping threshold consistent if camera resolution changes.
DUR_STOP_HEIGHT_FRACTION = 0.30


class StopSignTracker:
    def __init__(self, predicts_stop):
        self.predicts_stop = predicts_stop
        self.last_frame = -math.inf
        self.last_detection = -math.inf
        self.bounds = None
        self.previous_detected = False
        self.confirmed = False
        self.handled = False

    def update(self, stamp, image):
        if stamp - self.last_frame < 0.30:
            return False
        consecutive = stamp - self.last_frame <= 1.0 and self.previous_detected
        self.last_frame = stamp
        stride = image.step or image.width * 3
        bounds = stop_sign_bounds(image.data, image.width, image.height, stride, self.predicts_stop)
        self.previous_detected = bounds is not None
        if bounds is None:
            return False

        same_sign = False
        if self.bounds is not None and stamp - self.last_detection < 1.2:
            left, top, right, bottom = self.bounds
            x0, y0, x1, y1 = bounds
            same_sign = min(right, x1) > max(left, x0) and min(bottom, y1) > max(top, y0)
        self.bounds = bounds
        self.last_detection = stamp
        if not same_sign:
            self.confirmed = False
            self.handled = False
        elif consecutive:
            self.confirmed = True
        if self.handled or not self.confirmed:
            return False
        if bounds[3] - bounds[1] < image.width * DUR_STOP_HEIGHT_FRACTION:
            return False
        self.handled = True
        return True


class RoadSignTracker:
    def __init__(self):
        self.previous = set()
        self.last_frame = -math.inf
        self.last_seen = {}
        self.confirmed = set()
        self.applied = set()

    def update(self, stamp, labels):
        self.last_seen = {code: seen for code, seen in self.last_seen.items() if stamp - seen < 1.2}
        self.confirmed.intersection_update(self.last_seen)
        self.applied.intersection_update(self.last_seen)
        visible = set(labels)
        stable = visible & self.previous if stamp - self.last_frame <= 1.0 else set()
        newly_confirmed = stable - self.confirmed
        self.confirmed.update(stable)
        ready = tuple(code for code in sorted((visible & self.confirmed) - self.applied, key=labels.get)
                      if labels[code] >= ROAD_SIGN_ACTION_SIZE)
        self.applied.update(ready)
        self.previous = visible
        self.last_frame = stamp
        self.last_seen.update(dict.fromkeys(visible, stamp))
        return newly_confirmed, ready


def next_route_turn(route, index, position):
    """First turn close enough for a visible sign to govern it."""
    distance = math.dist(position[:2], route[index][:2])
    for corner in range(max(1, index), len(route) - 1):
        if corner > index:
            distance += math.dist(route[corner - 1][:2], route[corner][:2])
        if distance > 2.4:
            break
        ax, ay, _ = route[corner - 1]
        bx, by, _ = route[corner]
        cx, cy, _ = route[corner + 1]
        angle = math.remainder(math.atan2(cy - by, cx - bx) - math.atan2(by - ay, bx - ax), math.tau)
        if abs(angle) >= 0.48:
            return corner, "sol" if angle > 0 else "sag"
    return None, "ileri"


class Mission:
    def __init__(self, change_light, board_passenger, profile=START_PROFILES["sag"], *, stop_only=False):
        self.index = 0
        self.profile = profile
        self.route = tuple(
            (x, y, None if task == "dur" or (stop_only and task != MERGE_TASK) else task)
            for x, y, task in profile.route(with_signs=not stop_only)
        )
        # The first right-lane waypoint is only 13 cm from spawn. A small
        # settling drift makes the robot turn toward it instead of looking down the straight.
        if stop_only and profile == START_PROFILES["sag"]:
            self.route = self.route[1:]
        self.stop_until = 0.0
        self.camera_stop_reason = ""
        self.camera_slow_from = None
        self.camera_turn_holds = {}
        self.deadline = None
        self.light_changed = False
        self.crossing_exit = None
        self.slow_through = -1
        self.parking_allowed = False
        self.change_light = change_light
        self.board_passenger = board_passenger

    def observe_stop_sign(self, now, duration=3.0, reason="DUR"):
        if now + duration > self.stop_until:
            self.stop_until = now + duration
            self.camera_stop_reason = reason

    def apply_camera_sign(self, code, now, position):
        if code in CAMERA_SLOW_SIGNS:
            self.camera_slow_from = position[:2]
        if code in {"b-50h", "b-50i"}:
            return "Şerit katılımı. Hızı azalt, mevcut parkur çizgisini izle."
        if code == "b-14a":
            self.observe_stop_sign(now, 2.0, "Yaya geçidi")
            return "2 saniye dur, ardından yavaş geç."
        if code == "p-1":
            self.parking_allowed = False
            self.route = self.route[:-1] + ((*self.route[-1][:2], None),)
            return "Park izni kapatıldı."
        if code == "p-3a":
            self.parking_allowed = True
            self.route = self.route[:-1] + ((*self.route[-1][:2], "park"),)
            return "Park izni açıldı. Parkur sonundaki park noktasına yaklaş."
        if code in DIRECTION_RULES:
            corner, direction = next_route_turn(self.route, self.index, position)
            if code in {"tt-26a", "tt-26b"} and corner is None:
                return "Rota düz ilerliyor. Yasak dönüş uygulanmıyor."
            if direction not in DIRECTION_RULES[code]:
                self.camera_turn_holds[self.index if corner is None else corner] = code
                return "Rota bu levhayla uyuşmuyor. Manevradan önce dur."
            if code in CAMERA_SLOW_SIGNS:
                return "İzinli yönde hız azalt."
            return "Rota izinli yönde. Devam et."
        if code in CAMERA_SLOW_SIGNS:
            return "Hızı azalt, mevcut parkur çizgisini izle."
        raise ValueError(f"Kamera levha kuralı eksik: {code}")

    def step(self, now, position, distance, seen, right_lane_blocked=False, sign=None):
        if now < self.stop_until:
            return f"{self.camera_stop_reason}: Bekleniyor.", 0.0, 0.0

        x, y, yaw = position
        goal_x, goal_y, task = self.route[self.index]
        bus_stop = task in BUS_STOPS
        merging = task == MERGE_TASK
        if task == "park" and not self.parking_allowed:
            return "Park yeri levhası doğrulanmadı. Park girişi bekliyor.", 0.0, 0.0
        arrival_radius = 0.055 if bus_stop or merging or task in SIGN_GATES or task == "park" else GOAL_RADIUS
        start = self.route[self.index - 1][:2] if self.index else self.profile.pose[:2]
        move = steering(x, y, yaw, goal_x, goal_y, arrival_radius, start)
        if move is not None and self.deadline is None and not self.light_changed:
            linear, angular = move
            if merging and right_lane_blocked:
                return "Sağ şeritte engel var. Şerit değişimi bekliyor.", 0.0, 0.0
            # Ön tarama ileri hareketi durdurur. Hedefe hizalanmak için
            # yerinde dönüş gerektiğinde ileri hız zaten sıfırdır.
            if linear > 0.0 and distance < STOP_DISTANCE:
                return OBSTACLE_STATUS, 0.0, 0.0
            if self.crossing_exit is not None:
                if x <= self.crossing_exit:
                    self.crossing_exit = None
                else:
                    linear = min(linear, 0.10)
            if merging:
                return "Sağ şeride geçiliyor.", min(linear, 0.12), angular
            if self.index <= self.slow_through or task == "park":
                linear = min(linear, 0.10)
            if self.camera_slow_from is not None:
                if math.dist(position[:2], self.camera_slow_from) < 0.9:
                    linear = min(linear, 0.10)
                else:
                    self.camera_slow_from = None
            return f"Hedef {self.index + 1}/{len(self.route)}", linear, angular

        if self.index in self.camera_turn_holds:
            code = self.camera_turn_holds[self.index]
            return f"{code.upper()}: izinli rota bulunana kadar bekleniyor.", 0.0, 0.0

        if task in SIGN_GATES and self.deadline is None:
            if sign != task:
                detail = f" (kamera: {sign.upper()})" if sign else ""
                return f"Levha doğrulanıyor: {task.upper()}{detail}.", 0.0, 0.0
            direction = SIGN_GATES[sign].planned_direction()
            if sign in DIRECTION_RULES and direction not in DIRECTION_RULES[sign]:
                return f"{sign.upper()}: planlanan manevraya izin yok.", 0.0, 0.0
            if sign in SLOW_SIGNS:
                self.slow_through = min(self.index + 2, len(self.route) - 1)
            if sign in ("p-1", "p-3a"):
                self.parking_allowed = sign == "p-3a"
            if sign == "b-14a":
                self.deadline = now + 2.0
                self.crossing_exit = goal_x - 0.9

        marker = MARKER_COLORS.get(task)
        if marker and self.deadline is None and not self.light_changed:
            if marker not in seen:
                return f"Kamerada {MARKER_NAMES[task]} aranıyor.", 0.0, 0.0
            duration = {"gecit": 2, "isik": 7}.get(task, 0)
            self.deadline = now + duration
            if task == "gecit":
                self.crossing_exit = goal_x - 0.9
        if bus_stop and self.deadline is None:
            self.deadline = now + 45
        if self.deadline is not None and now < self.deadline:
            label = f"{task}: D cebinde yolcu alınıyor" if bus_stop else SIGNS.get(task, MARKER_NAMES.get(task))
            return f"{label}: robot bekliyor.", 0.0, 0.0

        if task == "isik" and not self.light_changed:
            if not self.change_light():
                raise RuntimeError("Simülasyonda yeşil ışık etkinleştirilemedi.")
            self.light_changed = True
            return "Kamera yeşil ışığı doğrulamayı bekliyor.", 0.0, 0.0
        if self.light_changed and "green" not in seen:
            return "Kamera yeşil ışığı doğrulamayı bekliyor.", 0.0, 0.0
        if bus_stop and not self.board_passenger(task):
            raise RuntimeError("Simülasyonda yolcu alma işlemi tamamlanamadı.")

        label = {
            "gecit": "Yaya geçidinden yavaş geçiliyor",
            "isik": "Yeşil ışık görüldü",
            "park": "Park tamamlandı.",
        }.get(task, "Yolcu alındı. Ana rotaya dönülüyor." if bus_stop else "Hedef tamamlandı")
        if task in SIGN_GATES:
            label = f"Kamera: {task.upper()} - {SIGNS[task]}. Kural uygulandı."
        if merging:
            next_task = self.route[self.index + 1][2]
            label = "Sağ şeride geçiliyor." if next_task == MERGE_TASK else "Sağ şeride geçildi."
        self.deadline = None
        self.light_changed = False
        self.index += 1
        return label, 0.0, 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--sadece-dur", action="store_true", help="Tek DUR levhalı deneme pistini kullan.")
    modes.add_argument("--levha-testi", action="store_true",
                       help="Tam pistte kameranın tanıdığı levhaları bildir ve yaklaşınca uygula.")
    parser.add_argument("--sahne", type=Path, help="Gazebo'da açılan alternatif test pistinin SDF dosyası.")
    parser.add_argument("--kamera-kayit", type=Path, metavar="KLASOR",
                        help="İlk 18 kamera karesini en fazla saniyede bir PNG olarak kaydet.")
    args = parser.parse_args()
    capture_folder = args.kamera_kayit
    if capture_folder is not None:
        try:
            capture_folder.mkdir(parents=True, exist_ok=False)
        except OSError as error:
            parser.error(f"Kamera kayıt klasörü oluşturulamadı: {error}")
    default_scene = "pist-sadece-dur.sdf" if args.sadece_dur else "pist-gorevler.sdf"
    scene = args.sahne or Path(__file__).resolve().with_name(default_scene)
    try:
        start_name, profile = scene_start(scene)
    except (OSError, ET.ParseError, ValueError) as error:
        raise SystemExit(str(error)) from None
    try:
        from gz.msgs10.boolean_pb2 import Boolean
        from gz.msgs10.image_pb2 import Image, RGB_INT8
        from gz.msgs10.laserscan_pb2 import LaserScan
        from gz.msgs10.odometry_pb2 import Odometry
        from gz.msgs10.pose_pb2 import Pose
        from gz.msgs10.pose_v_pb2 import Pose_V
        from gz.msgs10.twist_pb2 import Twist
        from gz.transport13 import Node, SubscribeOptions
    except ImportError:
        raise SystemExit("Gerekli paket: sudo apt install python3-gz-transport13") from None

    odometry = None
    world_pose = None
    laser = None
    camera = None
    try:
        stop_tracker = StopSignTracker(load_stop_model())
        road_model = None if args.sadece_dur else load_road_sign_model()
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(f"Levha modeli yuklenemedi: {error}") from None

    def pose_sample(pose):
        q = pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y**2 + q.z**2))
        return (time.monotonic(), pose.position.x, pose.position.y, yaw)

    def update_odometry(message):
        nonlocal odometry
        stamp, x, y, yaw = pose_sample(message.pose)
        odometry = (stamp, *odometry_to_world(x, y, yaw, profile.pose))

    def update_world_pose(message):
        nonlocal world_pose
        for pose in message.pose:
            if pose.name in ("turtlebot3_waffle", "default::turtlebot3_waffle"):
                world_pose = pose_sample(pose)
                break

    def update_laser(message):
        nonlocal laser
        laser = (time.monotonic(), forward_distance(message), message)

    def update_camera(message):
        nonlocal camera
        if message.pixel_format_type != RGB_INT8:
            return
        stride = message.step or message.width * 3
        if stride >= message.width * 3 and len(message.data) >= stride * message.height:
            camera = (time.monotonic(), message)

    node = Node()
    if not node.subscribe(Odometry, "/odom", update_odometry):
        raise SystemExit("/odom kanalina abone olunamadi.")
    pose_options = SubscribeOptions()
    pose_options.msgs_per_sec = 20
    if not node.subscribe(Pose_V, "/world/default/dynamic_pose/info", update_world_pose, pose_options):
        print("Gazebo dünya konumu açılamadı, odometri kullanılacak.", flush=True)
    if not node.subscribe(LaserScan, "/scan", update_laser):
        raise SystemExit("/scan kanalina abone olunamadi.")
    camera_options = SubscribeOptions()
    camera_options.msgs_per_sec = 5
    if not node.subscribe(Image, "/camera/image_raw", update_camera, camera_options):
        raise SystemExit("/camera/image_raw kanalina abone olunamadi.")
    publisher = node.advertise("/cmd_vel", Twist)
    if not publisher:
        raise SystemExit("/cmd_vel kanali acilamadi.")

    def send(linear=0.0, angular=0.0):
        command = Twist()
        command.linear.x = linear
        command.angular.z = angular
        publisher.publish(command)

    def move_object(name, x, y, z):
        request = Pose()
        request.name = name
        request.position.x, request.position.y, request.position.z = x, y, z
        request.orientation.w = 1.0
        ok, response = node.request("/world/default/set_pose", request, Pose, Boolean, 1500)
        return ok and response.data

    def change_light():
        return (move_object("isik_yesil", LIGHT_X, LIGHT_Y, LIGHT_Z)
                and move_object("isik_kirmizi", LIGHT_X, LIGHT_Y, -2.0))

    def board_passenger(stop_name):
        _, (x, y) = BUS_STOPS[stop_name]
        return move_object(f"yolcu_{stop_name}", x, y, -2.0)

    mission = Mission(change_light, board_passenger, profile, stop_only=args.sadece_dur or args.levha_testi)
    print(f"Başlangıç: {start_name}", flush=True)
    print("Gazebo'da Play dugmesine bas. Durdurmak icin Ctrl+C.", flush=True)
    last_status = ""
    last_source = ""
    camera_key = None
    last_frame_stamp = None
    capture_stamp = -math.inf
    capture_count = 0
    road_tracker = RoadSignTracker()
    reported_labels = set()
    last_road_scan = -math.inf
    recognized = None
    previous_colors = set()
    colors = set()
    sign_wait = None
    saved_frame = False
    try:
        while mission.index < len(mission.route):
            now = time.monotonic()
            measured_pose, scan_sample, camera_sample = world_pose, laser, camera
            position = measured_pose if measured_pose is not None else odometry
            source = "Gazebo dünya konumu" if measured_pose is not None else "Odometri"
            if position is not None and source != last_source:
                print(f"Konum kaynağı: {source}", flush=True)
                last_source = source
            velocity = (0.0, 0.0)

            if position is None or now - position[0] > DATA_TIMEOUT:
                status = "Konum bekleniyor. Gazebo'da Play açık mı?"
            elif scan_sample is None or scan_sample[1] is None or now - scan_sample[0] > DATA_TIMEOUT:
                status = "LiDAR verisi bekleniyor (/scan)."
            elif camera_sample is None or now - camera_sample[0] > DATA_TIMEOUT:
                status = "Kamera verisi bekleniyor (/camera/image_raw)."
            else:
                goal_x, goal_y, task = mission.route[mission.index]
                merging = task == MERGE_TASK
                blocked = merging and merge_lane_blocked(scan_sample[2], position[1:], profile)
                key = (mission.index, mission.light_changed)
                if key != camera_key:
                    camera_key = key
                    last_frame_stamp = recognized = None
                    colors = previous_colors = set()
                    sign_wait = None
                    saved_frame = False
                frame_stamp, image = camera_sample
                if road_model is not None and frame_stamp - last_road_scan >= 0.32:
                    labels = camera_road_signs(
                        image.data, image.width, image.height, image.step or image.width * 3, road_model,
                    )
                    confirmed, ready = road_tracker.update(frame_stamp, labels)
                    for code in sorted(confirmed):
                        print(f"Kamera: {code.upper()} - {SIGNS[code]} algılandı.", flush=True)
                    reported_labels.update(confirmed)
                    if task in labels and task in road_tracker.confirmed:
                        recognized = task
                    if args.levha_testi:
                        for code in ready:
                            action = mission.apply_camera_sign(code, now, position[1:])
                            print(f"Uygulama: {code.upper()} - {action}", flush=True)
                    last_road_scan = frame_stamp
                if task in MARKER_COLORS and math.hypot(goal_x - position[1], goal_y - position[2]) < 0.34:
                    if frame_stamp != last_frame_stamp:
                        last_frame_stamp = frame_stamp
                        region = sign_region(image, position[1:], (LIGHT_X, LIGHT_Y, LIGHT_Z))
                        detected = frame_colors(image, region) if region else set()
                        colors = detected & previous_colors
                        previous_colors = detected
                stop_stamp, stop_image = camera_sample
                if capture_folder is not None and capture_count < 18 and stop_stamp - capture_stamp >= 1.0:
                    capture_path = capture_folder / f"dur-{capture_count + 1:02d}.png"
                    try:
                        save_camera_frame(stop_image, capture_path)
                    except OSError as error:
                        print(f"Kamera kaydı durdu: {error}", flush=True)
                        capture_folder = None
                    else:
                        capture_stamp = stop_stamp
                        capture_count += 1
                        print(f"Kamera karesi: {capture_path}", flush=True)
                if stop_tracker.update(stop_stamp, stop_image):
                    print("Kamera: DUR algılandı. Uygulama: 3 saniye dur.", flush=True)
                    mission.observe_stop_sign(now)
                status, *velocity = mission.step(
                    now, position[1:], scan_sample[1], colors, blocked, recognized,
                )
                if status.startswith("Levha doğrulanıyor:"):
                    if sign_wait is None:
                        sign_wait = now
                    if not saved_frame and now - sign_wait >= 5:
                        path = Path(__file__).resolve().with_name(f"levha-kamera-{task}.png")
                        try:
                            save_camera_frame(camera_sample[1], path)
                            print(f"Kamera görüntüsü kaydedildi: {path.name}", flush=True)
                        except OSError as error:
                            print(f"Kamera görüntüsü kaydedilemedi: {error}", flush=True)
                        saved_frame = True
                else:
                    sign_wait = None

            if status != last_status:
                print(status, flush=True)
                if status == OBSTACLE_STATUS:
                    _, x, y, yaw = position
                    print(f"Mesafe: {scan_sample[1]:.2f} m | "
                          f"Konum: ({x:.2f}, {y:.2f}) | "
                          f"Yön: {math.degrees(yaw):.0f}°", flush=True)
                last_status = status
            send(*velocity)
            time.sleep(0.1)
        if road_model is not None:
            print(f"Levha modeli: 21 siniftan {len(reported_labels)} tanesi goruldu.", flush=True)
        print("Rota tamamlandi.", flush=True)
    except KeyboardInterrupt:
        print("\nOtonom surus durduruldu.", flush=True)
    finally:
        send()
        time.sleep(0.15)


if __name__ == "__main__":
    main()
