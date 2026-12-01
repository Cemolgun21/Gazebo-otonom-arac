"""Sabit başlangıçlı, tek levhalı Gazebo kamera testi."""

import argparse
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

from gorev_senaryosu import (
    BLACK, SIGN_LAYER, START_PROFILES, TOP_LANE_Y, box, model, tag, write_scene,
)


from trafik_levhalari import ASSETS, SIGNS, face_dimensions, face_mesh, load_templates, recognize, sign_signature


ROOT = Path(__file__).resolve().parent
WAFFLE_MODELS = Path.home() / "turtlebot3_simulations/turtlebot3_gazebo/models"
WRONG_SIGN = 2
NO_MATCH = 3
NO_CAMERA = 4
def build_scene(folder, code, waffle_model):
    scene = folder / "tabela-test.sdf"
    write_scene(waffle_model, scene, START_PROFILES["sag"], include_signs=False)
    tree = ET.parse(scene)
    world = tree.getroot().find("world")
    for item in world.findall("model"):
        if item.get("name") not in {"turtlebot3_waffle", "gercek_pist", "ground_plane"}:
            world.remove(item)
    texture = folder / "levha.png"
    shutil.copyfile(ASSETS / f"{code}.png", texture)
    mesh = folder / "levha.dae"
    face_mesh(mesh, texture.name, *face_dimensions(texture))

    board = model(world, code, -1.15, TOP_LANE_Y, 0.72)
    box(board, "direk", "0.02 0.02 0.23", BLACK, "0 0 -0.18 0 0 0")
    face = ET.SubElement(board, "visual", name="tabela_yuzu")
    tag(ET.SubElement(ET.SubElement(face, "geometry"), "mesh"), "uri", mesh.as_uri())
    for visual in board.findall("visual"):
        tag(visual, "visibility_flags", SIGN_LAYER)
    ET.indent(tree, space="  ")
    tree.write(scene, encoding="utf-8", xml_declaration=True)
    return scene


def run_test(code, automatic=False):
    # Gazebo ve Python aynı, bu teste özel mesaj alanını kullanır.
    os.environ["GZ_PARTITION"] = f"boru-tabela-{os.getpid()}"
    from gz.msgs10.image_pb2 import Image, RGB_INT8
    from gz.transport13 import Node, SubscribeOptions

    templates = load_templates()
    last = None
    repeats = 0
    first_frame = None
    verdict = None

    def on_image(image):
        nonlocal last, repeats, first_frame, verdict
        if image.pixel_format_type != RGB_INT8:
            return
        w, h, stride = image.width, image.height, image.step or image.width * 3
        if stride < w * 3 or len(image.data) < h * stride:
            return
        if first_frame is None:
            first_frame = time.monotonic()
            print("Kamera görüntüsü geliyor. Levha aranıyor.", flush=True)
            camera_ready = True
        region = (w // 6, h // 20, w * 5 // 6, h * 3 // 5)
        label = recognize(sign_signature(image.data, w, h, stride, region), templates)
        repeats = repeats + 1 if label == last else 1
        last = label
        if label is not None and repeats == 3:
            result = "DOĞRU" if code == label else "BEKLENENLE EŞLEŞMEDİ"
            print(f"{result} · Kamera: {label.upper()} — {SIGNS[label]}", flush=True)
            if verdict is None:
                verdict = (time.monotonic(), label)

    with tempfile.TemporaryDirectory(prefix="boru-tabela-") as directory:
        scene = build_scene(Path(directory), code, WAFFLE_MODELS / "turtlebot3_waffle/model.sdf")
        env = os.environ.copy()
        env.setdefault("MESA_D3D12_DEFAULT_ADAPTER_NAME", "NVIDIA")
        env["GZ_SIM_RESOURCE_PATH"] = os.pathsep.join((str(ROOT), str(WAFFLE_MODELS)))
        node = Node()
        opts = SubscribeOptions()
        opts.msgs_per_sec = 4
        if not node.subscribe(Image, "/camera/image_raw", on_image, opts):
            raise RuntimeError("Kamera kanalına abone olunamadı.")
        print(f"Beklenen: {code.upper()} — {SIGNS[code]}. Çıkmak için Ctrl+C.", flush=True)
        process = subprocess.Popen(["gz", "sim", "-r", str(scene)], env=env, start_new_session=True)
        started = time.monotonic()
        try:
            while process.poll() is None:
                if automatic:
                    now = time.monotonic()
                    result = verdict
                    frame_time = first_frame
                    if result is not None:
                        if now - result[0] >= 2.5:
                            return 0 if result[1] == code else WRONG_SIGN
                    elif frame_time is None and now - started >= 40:
                        print("Kameradan görüntü gelmedi.", flush=True)
                        return NO_CAMERA
                    elif frame_time is not None and now - frame_time >= 15:
                        print("Bu levha için güvenilir eşleşme bulunamadı.", flush=True)
                        return NO_MATCH
                time.sleep(0.25)
            if automatic:
                if verdict is not None:
                    return 0 if verdict[1] == code else WRONG_SIGN
                print("Gazebo levha sonucu alınmadan kapandı.", flush=True)
                return 1
            return process.returncode
        except KeyboardInterrupt:
            return 130 if automatic else 0
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGINT)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=5)


def run_all():
    results = []
    labels = {
        0: "Doğru", WRONG_SIGN: "Yanlış eşleşme", NO_MATCH: "Eşleşme yok",
        NO_CAMERA: "Kamera görüntüsü yok",
    }
    try:
        for index, (code, name) in enumerate(SIGNS.items(), 1):
            print(f"\n[{index}/{len(SIGNS)}] {code.upper()} - {name}", flush=True)
            result = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), code, "--otomatik"],
                check=False,
            ).returncode
            if result in (130, -signal.SIGINT):
                break
            results.append((code, result))
            if result not in (0, WRONG_SIGN, NO_MATCH):
                print("Sonraki testler başlatılmadı. Önce yukarıdaki hatayı kontrol et.", flush=True)
                break
    except KeyboardInterrupt:
        pass
    correct = sum(result == 0 for _, result in results)
    print(f"\nSonuç: {correct}/{len(SIGNS)} doğru. Tamamlanan test: {len(results)}/{len(SIGNS)}.")
    for code, result in results:
        if result:
            print(f"{code.upper()} - {SIGNS[code]}: {labels.get(result, 'Simülasyon hatası')}")
    return 0 if correct == len(SIGNS) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("levha", nargs="?", type=str.lower, choices=SIGNS)
    parser.add_argument("--hepsi", action="store_true", help="Tüm levhaları tek tek otomatik test et.")
    parser.add_argument("--otomatik", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.hepsi:
        if args.levha is not None:
            parser.error("--hepsi ile birlikte tek levha kodu verme.")
        return run_all()
    if args.levha is None:
        for code, name in SIGNS.items():
            print(f"{code:7} {name}")
        return 0
    try:
        return run_test(args.levha, args.otomatik)
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        parser.exit(1, f"Tabela testi başlatılamadı: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
