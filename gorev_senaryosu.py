"""BÖRÜ parkuruna Gazebo görev nesnelerini ekler."""

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

from trafik_levhalari import ASSETS, SIGNS, face_dimensions, face_mesh

# Üç mavi D cebi pist.png dokusu ve orijinal doluluk haritasından eşlendi.
# Anahtar: (cebin merkez noktası, bekleyen yolcunun konumu).
BUS_STOPS = {
    "durak_sol": ((-10.18, -4.86), (-10.47, -4.86)),
    "durak_alt": ((-7.88, -7.86), (-7.88, -8.17)),
    "durak_ic": ((-5.08, -3.24), (-4.77, -3.24)),
}

# Üst düzlüğün kesik çizgisi yaklaşık y=0.03. Duvar bazı kesimlerde
# y=0.35'e yaklaştığından Waffle için çizginin sağında pay bırak.
TOP_LANE_Y = 0.17
START_X, START_Y, START_YAW = 0.032, TOP_LANE_Y, math.pi
LOWER_LANE_Y = -7.52
LEFT_LANE_Y = -0.15
# Sağa göre yerel şerit merkezleri, pist dokusundaki ayırıcı çizgilerden ölçüldü.
SOUTH_LANE_X = -8.10
WEST_LANE_Y = -5.12
NORTH_LANE_X = -5.42
STOP_BOARD = (-2.45, 0.45, 0.74)
EAST_LANE_Y = -2.23


@dataclass(frozen=True)
class StartProfile:
    pose: tuple[float, float, float]
    route_index: int = 0
    merge_end: tuple[float, float] | None = None

    def route(self, with_signs=True):
        route = signed_route(self.route_index, self.merge_end or self.pose[:2]) if with_signs else ROUTE[self.route_index:]
        if self.merge_end is None:
            return route
        x, y, yaw = self.pose
        dx, dy = self.merge_end[0] - x, self.merge_end[1] - y
        forward_x, forward_y = math.cos(yaw), math.sin(yaw)
        forward = dx * forward_x + dy * forward_y
        lateral_x, lateral_y = dx - forward * forward_x, dy - forward * forward_y
        merge = []
        for progress in (0.25, 0.5, 0.75, 1.0):
            blend = progress**2 * (3 - 2 * progress)
            merge.append((
                x + forward * forward_x * progress + lateral_x * blend,
                y + forward * forward_y * progress + lateral_y * blend,
                "sag_seride_gecis",
            ))
        return tuple(merge) + route


START_PROFILES = {
    "sag": StartProfile((START_X, START_Y, START_YAW)),
    "sol": StartProfile((START_X, LEFT_LANE_Y, START_YAW), 1, (-1.15, TOP_LANE_Y)),
    "isik-oncesi-sag": StartProfile((-3.52, TOP_LANE_Y, START_YAW), 3),
    "isik-oncesi-sol": StartProfile((-3.52, LEFT_LANE_Y, START_YAW), 3, (-4.58, TOP_LANE_Y)),
    "kavsak-sag": StartProfile((SOUTH_LANE_X, -0.54, -math.pi / 2), 5),
    "kavsak-sol": StartProfile((-7.81, -0.54, -math.pi / 2), 5, (SOUTH_LANE_X, -1.66)),
}


def stop_waypoint(name):
    x, y = BUS_STOPS[name][0]
    return x, y, name


# (x, y, görev). Her D cebi için giriş, bekleme ve çıkış noktaları vardır.
ROUTE = (
    (-0.10, TOP_LANE_Y, None),
    (-1.88, TOP_LANE_Y, "dur"), (-3.22, TOP_LANE_Y, "gecit"),
    (-5.25, TOP_LANE_Y, "isik"), (SOUTH_LANE_X, TOP_LANE_Y, None),
    (SOUTH_LANE_X, WEST_LANE_Y, None), (-9.55, WEST_LANE_Y, None), (-9.55, -4.15, None),
    (-10.14, -4.49, None), stop_waypoint("durak_sol"),
    (-10.17, -5.07, None), (-9.80, -5.62, None),
    (-9.80, -7.30, None), (-9.47, LOWER_LANE_Y, None), (-8.52, LOWER_LANE_Y, None),
    (-8.21, -7.86, None), stop_waypoint("durak_alt"),
    (-7.61, -7.86, None), (-7.16, LOWER_LANE_Y, None), (NORTH_LANE_X, LOWER_LANE_Y, None),
    (NORTH_LANE_X, -6.46, None), (NORTH_LANE_X, -6.22, None), (-5.00, -5.90, None),
    (-4.72, -5.49, None), (-4.76, -4.99, None), (-5.08, -4.60, None),
    (NORTH_LANE_X, -4.36, None), (NORTH_LANE_X, -3.89, None), (-5.10, -3.46, None),
    stop_waypoint("durak_ic"), (-5.10, -3.05, None), (NORTH_LANE_X, -2.69, None),
    (NORTH_LANE_X, EAST_LANE_Y, None), (-3.32, EAST_LANE_Y, None), (-3.14, -2.44, None),
    (-3.14, -2.98, None), (-0.05, -2.98, None),
)


@dataclass(frozen=True)
class SignGate:
    leg: int
    progress: float
    decision: int | None = None
    side: float = 0.0
    height: float | None = None

    @property
    def position(self):
        a, b = ROUTE[self.leg - 1], ROUTE[self.leg]
        return tuple(a[i] + (b[i] - a[i]) * self.progress for i in range(2))

    @property
    def heading(self):
        a, b = ROUTE[self.leg - 1], ROUTE[self.leg]
        return math.atan2(b[1] - a[1], b[0] - a[0])

    @property
    def board(self):
        x, y = self.position
        c, s = math.cos(self.heading), math.sin(self.heading)
        board_x = x + 0.62 * c - self.side * s
        board_y = y + 0.62 * s + self.side * c
        # The imported track slopes down toward the lower straight. Keep the
        # sign near the camera's height there, including the full top edge.
        height = 0.73 + 0.0208 * min(0.0, board_y + 1.8) if self.height is None else self.height
        return board_x, board_y, height

    def planned_direction(self):
        if self.decision is None:
            return "ileri"
        entry, center, exit_point = ROUTE[self.decision - 1:self.decision + 2]
        incoming = math.atan2(center[1] - entry[1], center[0] - entry[0])
        outgoing = math.atan2(exit_point[1] - center[1], exit_point[0] - center[0])
        angle = math.remainder(outgoing - incoming, math.tau)
        return "sol" if angle > 0.40 else "sag" if angle < -0.40 else "ileri"


# B-14a uses the existing pedestrian-crossing checkpoint.
SIGN_GATES = {
    "tt-35c": SignGate(1, 0.45, side=-0.04),
    "b-14a": SignGate(2, 1.00, side=0.02),
    "t-16": SignGate(3, 0.55, side=-0.01),
    "tt-4": SignGate(4, 0.39, 4, -0.02),
    "tt-35e": SignGate(4, 0.65, 4),
    "tt-35b": SignGate(4, 0.86, 4, -0.04),
    "b-52a": SignGate(5, 0.16, side=0.03),
    "tt-26a": SignGate(5, 0.31, side=0.11),
    "tt-36a": SignGate(5, 0.48, side=-0.06),
    "b-49a": SignGate(5, 0.63, side=0.11),
    "tt-35g": SignGate(5, 0.78, 5, -0.05),
    "tt-35a": SignGate(5, 0.92, 5, 0.10, height=0.65),
    "tt-36b": SignGate(7, 0.41, 7, -0.10),
    "b-50h": SignGate(14, 0.51, 14, 0.09),
    "b-50i": SignGate(17, 0.41, 17, 0.13),
    "tt-35h": SignGate(19, 0.39, 19, -0.11),
    "tt-37": SignGate(20, 0.61, side=0.10),
    "tt-26b": SignGate(33, 0.43, side=-0.04),
    "tt-35d": SignGate(33, 0.80, 33, 0.11),
    "p-1": SignGate(36, 0.25, side=0.11),
    "p-3a": SignGate(36, 0.61, side=-0.11),
}


def signed_route(first_index, start):
    points = []
    for index, point in enumerate(ROUTE[first_index:], first_index):
        gates = sorted(((code, gate) for code, gate in SIGN_GATES.items() if gate.leg == index),
                       key=lambda item: item[1].progress)
        for code, gate in gates:
            if index == first_index:
                gx, gy = gate.position
                relative = (gx - start[0]) * math.cos(gate.heading) + (gy - start[1]) * math.sin(gate.heading)
                if relative < -0.05:
                    continue
            points.append((*gate.position, code))
        if point[2] != "gecit":
            points.append((*point[:2], "park") if index == len(ROUTE) - 1 else point)
    return tuple(points)


ROADSIDE_Y = 0.49
# Başlık yolun üstündedir. Direk yol dışında, başlık yatay LiDAR düzleminin üstünde kalır.
LIGHT_X, LIGHT_Y, LIGHT_Z = -6.00, TOP_LANE_Y, 0.755

RED = "0.95 0.015 0.012 1"
GREEN = "0.015 0.93 0.03 1"
BLUE = "0.025 0.10 0.92 1"
WHITE = "0.88 0.88 0.88 1"
BLACK = "0.035 0.035 0.04 1"
ORANGE = "0.95 0.19 0.012 1"
OBSTACLE_LAYER = 1
SIGN_LAYER = 2


def tag(parent, name, value):
    element = ET.SubElement(parent, name)
    element.text = str(value)
    return element


def model(world, name, x, y, z):
    obj = ET.SubElement(world, "model", name=name)
    tag(obj, "pose", f"{x} {y} {z} 0 0 0")
    tag(obj, "static", "true")
    return ET.SubElement(obj, "link", name="link")


def shape(link, name, geometry, dimensions, color, pose, collision):
    visual = ET.SubElement(link, "visual", name=name)
    tag(visual, "pose", pose)
    visual_geometry = ET.SubElement(ET.SubElement(visual, "geometry"), geometry)
    for key, value in dimensions.items():
        tag(visual_geometry, key, value)
    material = ET.SubElement(visual, "material")
    tag(material, "ambient", color)
    tag(material, "diffuse", color)
    tag(material, "emissive", " ".join(f"{float(c) * 0.45:.3f}" for c in color.split()[:3]) + " 1")
    if collision:
        solid = ET.SubElement(link, "collision", name=name)
        tag(solid, "pose", pose)
        collision_geometry = ET.SubElement(ET.SubElement(solid, "geometry"), geometry)
        for key, value in dimensions.items():
            tag(collision_geometry, key, value)


def box(link, name, size, color, pose="0 0 0 0 0 0", collision=False):
    shape(link, name, "box", {"size": size}, color, pose, collision)


def write_scene(waffle_model: Path, output: Path, profile: StartProfile = START_PROFILES["sag"],
                include_signs=True):
    directory = Path(__file__).resolve().parent
    tree = ET.parse(directory / "pist-waffle.sdf")
    tree.getroot().set("version", "1.11")  # Konik duba geometrisi.
    world = tree.find("world")
    waffle = ET.parse(waffle_model).getroot().find("model")
    if waffle is None:
        raise ValueError("Waffle dosyasında model bulunamadı.")
    lidar = waffle.find(".//sensor[@type='gpu_lidar']/lidar")
    camera = waffle.find(".//sensor[@type='camera']/camera")
    if lidar is None or camera is None:
        raise ValueError("Waffle dosyasında GPU LiDAR veya RGB kamera bulunamadı.")
    for sensor, mask in ((lidar, OBSTACLE_LAYER), (camera, OBSTACLE_LAYER | SIGN_LAYER)):
        old_mask = sensor.find("visibility_mask")
        if old_mask is not None:
            sensor.remove(old_mask)
        tag(sensor, "visibility_mask", mask)
    pose = waffle.find("pose")
    if pose is None:
        pose = ET.SubElement(waffle, "pose")
    x, y, yaw = profile.pose
    pose.text = f"{x} {y} 0.65 0 0 {yaw}"
    world.remove(world.find("include"))
    world.append(waffle)

    stop = model(world, "dur_tabelasi", *STOP_BOARD)
    box(stop, "pano", "0.03 0.20 0.28", RED)
    # The lettering faces the incoming robot, which approaches from +X.
    lettering = (
        ("D", 0.055, ("1110", "1001", "1001", "1001", "1110")),
        ("U", 0.000, ("1001", "1001", "1001", "1001", "0110")),
        ("R", -0.055, ("1110", "1001", "1110", "1010", "1001")),
    )
    for letter, center, rows in lettering:
        for row, pattern in enumerate(rows):
            for column, pixel in enumerate(pattern):
                if pixel == "1":
                    y = -center + (column - 1.5) * 0.009
                    z = (2 - row) * 0.009
                    box(stop, f"{letter}_{row}_{column}", "0.004 0.009 0.009",
                        WHITE, f"0.018 {y:.4f} {z:.4f} 0 0 0")
    box(stop, "direk", "0.022 0.024 0.45", BLACK, "0 0 -0.30 0 0 0")

    stripes = model(world, "yaya_gecidi_cizgileri", -3.67, 0.03, 0.510)
    for index, offset in enumerate((-0.30, -0.20, -0.10, 0, 0.10, 0.20, 0.30)):
        box(stripes, f"cizgi_{index}", "0.36 0.065 0.005", WHITE, f"0 {offset} 0 0 0 0")

    housing = model(world, "trafik_isigi", LIGHT_X - 0.023, LIGHT_Y, LIGHT_Z)
    box(housing, "kasa", "0.035 0.20 0.13", BLACK)
    pole_offset = ROADSIDE_Y - LIGHT_Y
    box(housing, "direk", "0.023 0.028 0.33", BLACK,
        f"0 {pole_offset} -0.11 0 0 0")
    box(housing, "ust_kol", f"0.022 {pole_offset:.3f} 0.025", BLACK,
        f"0 {pole_offset / 2} 0.055 0 0 0")
    red = model(world, "isik_kirmizi", LIGHT_X, LIGHT_Y, LIGHT_Z)
    box(red, "kirmizi_lamba", "0.016 0.16 0.10", RED)
    green = model(world, "isik_yesil", LIGHT_X, LIGHT_Y, -2.0)
    box(green, "yesil_lamba", "0.016 0.16 0.10", GREEN)

    for fixture in (stop, stripes, housing, red, green):
        for visual in fixture.findall("visual"):
            tag(visual, "visibility_flags", SIGN_LAYER)

    if include_signs:
        if set(SIGN_GATES) != set(SIGNS):
            raise ValueError("PDF levhaları ile sahnedeki levha listesi eşleşmiyor.")
        for code, gate in SIGN_GATES.items():
            texture = ASSETS / f"{code}.png"
            mesh = texture.with_suffix(".dae")
            if not mesh.exists():
                face_mesh(mesh, texture.name, *face_dimensions(texture, size=0.24))
            board = model(world, f"levha_{code.replace('-', '_')}", *gate.board)
            yaw = math.remainder(gate.heading + math.pi, math.tau)
            visual = ET.SubElement(board, "visual", name="tabela_yuzu")
            tag(visual, "pose", f"0 0 0 0 0 {yaw}")
            geometry = ET.SubElement(ET.SubElement(visual, "geometry"), "mesh")
            tag(geometry, "uri", f"model://levha_testi/levhalar/{mesh.name}")
            tag(visual, "visibility_flags", SIGN_LAYER)
    for name, (_, (x, y)) in BUS_STOPS.items():
        passenger = model(world, f"yolcu_{name}", x, y, 0.62)
        box(passenger, "govde", "0.13 0.13 0.22", "0.82 0.49 0.025 1")

    # Close the opposite lane on two straights. The existing route uses
    # the open lane; these obstacles participate in collision and LiDAR.
    closures = (
        tuple((x, LEFT_LANE_Y, 0.51) for x in (-2.7, -3.2, -3.7, -5.0, -5.5, -6.0)),
        tuple((-7.79, y, 0.51 + 0.0208 * min(0, y + 1.8))
              for y in (-1.8, -2.3, -2.8, -3.3, -3.8, -4.3)),
    )
    for section, cones in enumerate(closures, 1):
        for number, (x, y, z) in enumerate(cones, 1):
            cone = model(world, f"duba_{section}_{number}", x, y, z)
            box(cone, "taban", "0.13 0.13 0.025", ORANGE, "0 0 0.0125 0 0 0", collision=True)
            shape(cone, "govde", "cone", {"radius": 0.060, "length": 0.23}, ORANGE,
                  "0 0 0.14 0 0 0", collision=True)

    ET.indent(tree, space="  ")
    tree.write(output, encoding="utf-8", xml_declaration=True)
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--waffle-model", type=Path,
                        default=Path.home() / "turtlebot3_simulations/turtlebot3_gazebo/models/turtlebot3_waffle/model.sdf")
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().with_name("pist-gorevler.sdf"))
    parser.add_argument("--start", choices=START_PROFILES, default="sag",
                        help="Robotun Gazebo başlangıç konumu ve şeridi.")
    args = parser.parse_args()
    try:
        write_scene(args.waffle_model, args.output, START_PROFILES[args.start])
    except (OSError, ET.ParseError, ValueError) as error:
        parser.exit(1, f"Sahne oluşturulamadı: {error}\n")
