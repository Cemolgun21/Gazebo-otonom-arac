"""Gazebo levhasından ve negatif örneklerden hafif bir DUR modeli eğitir."""

import argparse
import json
import math
from pathlib import Path
import random
import struct
import xml.etree.ElementTree as ET
import zlib

from trafik_levhalari import load_templates, stop_features, stop_sign_candidates


ROOT = Path(__file__).resolve().parent


def sign_face(scene):
    """DUR modelinin haritadaki pozu yerine yazının levha üzerindeki geometrisini al."""
    sign = ET.parse(scene).find("./world/model[@name='dur_tabelasi']")
    _, width, height = map(float, sign.findtext("link/visual[@name='pano']/geometry/box/size").split())
    letters = []
    for visual in sign.findall("link/visual"):
        if visual.get("name") in ("pano", "direk"):
            continue
        _, x, y, *_ = map(float, visual.findtext("pose").split())
        _, w, h = map(float, visual.findtext("geometry/box/size").split())
        letters.append(((x - w / 2) / width, (y - h / 2) / height,
                        (x + w / 2) / width, (y + h / 2) / height))
    return width / height, letters


def random_mask(rng, source):
    dx, dy = (rng.uniform(-0.06, 0.06) for _ in range(2))
    sx, sy = (rng.uniform(0.76, 1.20) for _ in range(2))
    tilt = rng.uniform(-0.18, 0.18)
    dropout = rng.uniform(0, 0.30)
    mask = 0
    for row in range(40):
        y = 0.5 - (row + 0.5) / 40
        for col in range(40):
            x = (col + 0.5) / 40 - 0.5
            is_white = source((x - dx) / sx, (y - dy - tilt * x) / sy)
            if rng.random() < (1 - dropout if is_white else 0.003):
                mask |= 1 << (row * 40 + col)
    return mask


def examples(seed, count, face, templates, captured=()):
    rng = random.Random(seed)
    ratio, letters = face
    for index in range(count):
        label = index % 2
        aspect = ratio * rng.uniform(0.70, 1.27)
        if label and captured and index % 4 == 1:
            aspect, reference = rng.choice(captured)
            mask = random_mask(rng, lambda x, y: mask_pixel(reference, x, y))
        elif label:
            mask = random_mask(rng, lambda x, y: any(
                x0 <= x <= x1 and y0 <= y <= y1 for x0, y0, x1, y1 in letters
            ))
        elif index % 6 == 0:
            mask = random_mask(rng, lambda x, y: False)
        elif index % 6 == 2:
            aspect, reference = rng.choice(templates)
            aspect *= rng.uniform(0.80, 1.10)
            mask = random_mask(rng, lambda x, y: mask_pixel(reference, x, y))
        else:
            boxes = []
            for _ in range(rng.randrange(1, 8)):
                x, y = rng.uniform(-0.45, 0.35), rng.uniform(-0.35, 0.30)
                boxes.append((x, y, x + rng.uniform(0.02, 0.27), y + rng.uniform(0.025, 0.17)))
            mask = random_mask(rng, lambda x, y: any(
                x0 <= x <= x1 and y0 <= y <= y1 for x0, y0, x1, y1 in boxes
            ))
        yield stop_features(aspect, mask), label


def mask_pixel(mask, x, y):
    col, row = math.floor((x + 0.5) * 40), math.floor((0.5 - y) * 40)
    return 0 <= col < 40 and 0 <= row < 40 and (mask >> (row * 40 + col)) & 1


def camera_examples(paths):
    for path in paths:
        raw = path.read_bytes()
        width, height, depth, color = struct.unpack_from(">IIBB", raw, 16)
        if (depth, color) != (8, 2):
            raise ValueError(f"{path}: RGB kamera kaydı bekleniyor.")
        offset = 8
        compressed = bytearray()
        while offset < len(raw):
            size, kind = struct.unpack_from(">I4s", raw, offset)
            if kind == b"IDAT":
                compressed.extend(raw[offset + 8:offset + 8 + size])
            offset += size + 12
        stride = width * 3
        rows = zlib.decompress(compressed)
        if any(rows[::stride + 1]):
            raise ValueError(f"{path}: --kamera-kayit ile alınmış kare bekleniyor.")
        data = b"".join(rows[i + 1:i + stride + 1] for i in range(0, len(rows), stride + 1))
        candidates = stop_sign_candidates(data, width, height, stride)
        largest = max(candidates, key=lambda candidate: candidate[0][3] - candidate[0][1], default=None)
        if largest is None:
            raise ValueError(f"{path}: kırmızı levha adayı bulunamadı.")
        yield largest[1:]


def score(weights, bias, features):
    return bias + sum(weight * value for weight, value in zip(weights, features))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dur-kareleri", nargs="+", type=Path, default=[],
                        help="DUR levhası açıkça görünen, araç kamerasından kaydedilmiş PNG'ler.")
    captured = list(camera_examples(parser.parse_args().dur_kareleri))
    face = sign_face(ROOT / "pist-sadece-dur.sdf")
    templates = [(ratio, masks[3]) for color, ratio, masks in load_templates().values() if color == 0]
    training = list(examples(71, 1600, face, templates, captured))
    validation = list(examples(192, 2000, face, templates))
    weights = [0.0] * len(training[0][0])
    bias = 0.0
    rng = random.Random(32)
    for epoch in range(65):
        rng.shuffle(training)
        rate = 0.23 / (1 + epoch * 0.025)
        for features, label in training:
            logit = max(-30.0, min(30.0, score(weights, bias, features)))
            error = label - 1 / (1 + math.exp(-logit))
            bias += rate * error
            for index, value in enumerate(features):
                weights[index] += rate * (error * value - 0.00025 * weights[index])

    threshold = 0.0
    learned = {"version": 1, "weights": weights, "bias": bias, "threshold": threshold}
    (ROOT / "dur_model.json").write_text(json.dumps(learned, indent=2) + "\n", encoding="utf-8")
    correct = sum((score(weights, bias, features) >= threshold) == label for features, label in validation)
    print(f"Ayri sentetik dogrulama: {correct}/{len(validation)}")


if __name__ == "__main__":
    main()
