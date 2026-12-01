"""PDF levhalarının ortak kamera eşleştirme ve Gazebo yüz geometrisi."""

import json
import math
from pathlib import Path

ASSETS = Path(__file__).resolve().parent / "levha_testi" / "levhalar"
# Levhanın ortasındaki simgeyi, ortak daire/çerçeveden ayırır.
SYMBOL_AREA = sum(((1 << 28) - 1) << (40 * row + 6) for row in range(6, 34))
CELL_MASKS = tuple(
    sum(31 << (40 * row + x) for row in range(y, y + 5))
    for y in range(5, 35, 5) for x in range(0, 40, 5)
)
LEVHA_MODEL_SIZE = 20
LEVHA_SAMPLE_BITS = tuple(1 << (40 * y + x) for y in range(1, 40, 2) for x in range(1, 40, 2))
SIGNS = {
    "b-14a": "Yaya geçidi",
    "tt-37": "Ada etrafında dönünüz",
    "t-16": "Işıklı işaret cihazı uyarısı",
    "tt-26a": "Sağa dönülmez",
    "tt-26b": "Sola dönülmez",
    "tt-4": "Girişi olmayan yol",
    "tt-36a": "Sağdan gidiniz",
    "tt-36b": "Soldan gidiniz",
    "tt-35a": "Sağa mecburi yön",
    "tt-35b": "Sola mecburi yön",
    "tt-35c": "İleri mecburi yön",
    "tt-35d": "İleri ve sağa mecburi yön",
    "tt-35e": "İleri ve sola mecburi yön",
    "tt-35g": "İleriden sağa mecburi yön",
    "tt-35h": "İleriden sola mecburi yön",
    "b-50h": "Şerit düzenleme, soldaki şerit sağa katılır",
    "b-50i": "Şerit düzenleme, sağdaki şerit sola katılır",
    "b-52a": "İki yönlü yol",
    "p-1": "Park etmek yasaktır",
    "p-3a": "Park yeri",
    "b-49a": "Tünel",
}


def pixel_color(r, g, b):
    # Gölgede renk koyulaşsa da levha, gri zeminden kanal farkıyla ayrılır.
    if r >= 36 and r - max(g, b) >= 14 and r > 1.50 * max(g, b):
        return 0  # kırmızı
    if b >= 36 and b - max(r, g) >= 14 and b > 1.35 * max(r, g):
        return 1  # mavi
    if max(r, g, b) < 100:
        return 2  # koyu
    if min(r, g, b) > 128 and max(r, g, b) - min(r, g, b) < 72:
        return 3  # açık
    return 4


def colored_components(data, stride, region, step, red_only=False):
    x0, y0, x1, y1 = region
    colored = {}
    for y in range(y0, y1, step):
        for x in range(x0, x1, step):
            offset = y * stride + x * 3
            if red_only:
                r, g, b = data[offset:offset + 3]
                other = max(g, b)
                if r >= 36 and r - other >= 14 and r > 1.50 * other:
                    colored[x, y] = 0
            else:
                color = pixel_color(*data[offset:offset + 3])
                if color < 2:
                    colored[x, y] = color

    while colored:
        first, color = colored.popitem()
        component = [first]
        for x, y in component:
            for dx, dy in ((-step, 0), (step, 0), (0, -step), (0, step)):
                neighbor = (x + dx, y + dy)
                if colored.get(neighbor) == color:
                    colored.pop(neighbor)
                    component.append(neighbor)
        if len(component) >= 30:
            yield color, component


def component_bounds(component):
    xs, ys = zip(*component)
    return min(xs), min(ys), max(xs), max(ys)


def sign_signature(data, width, height, stride, region=None):
    step = max(1, width // 320)
    components = colored_components(data, stride, region or (0, 0, width, height), step)
    largest = max(components, key=lambda candidate: len(candidate[1]), default=None)
    if largest is None:
        return None
    primary, component = largest
    left, top, right, bottom = bounds = component_bounds(component)
    # Kadranın fiziksel kenarında kesilen bir yüz farklı bir ok gibi eşleşebilir.
    if region is not None and (left < step or top < step or right >= width - step or bottom >= height - step):
        return None
    return signature_from_bounds(data, stride, primary, bounds, step)


def signature_from_bounds(data, stride, primary, bounds, step):
    left, top, right, bottom = bounds
    if min(right - left, bottom - top) < 16:
        return None
    aspect = (right - left + step) / (bottom - top + step)
    samples = []
    for row in range(40):
        y = round(top + row * (bottom - top) / 39)
        for col in range(40):
            x = round(left + col * (right - left) / 39)
            offset = y * stride + x * 3
            samples.append(tuple(data[offset:offset + 3]))
    neutral = sorted(min(rgb) for rgb in samples if min(rgb) >= 45 and max(rgb) - min(rgb) < 22)
    # Beyaz ok ve beyaz zemin, gölgede birlikte griye döner. Eşiği
    # renkli levhanın kendi nötr piksellerinden çıkar; siyah simgeyi koru.
    white_floor = min(128, max(45, 0.77 * neutral[len(neutral) * 4 // 5])) if len(neutral) >= 32 else 128
    masks = [0] * 5
    for index, rgb in enumerate(samples):
        color = pixel_color(*rgb)
        if color >= 2 and min(rgb) >= white_floor and max(rgb) - min(rgb) < 22:
            color = 3
        masks[color] |= 1 << index
    return primary, aspect, masks


def stop_features(aspect, white_mask):
    return [min(aspect, 1.5)] + [(white_mask & cell).bit_count() / 25 for cell in CELL_MASKS]


def load_stop_model():
    path = Path(__file__).with_name("dur_model.json")
    model = json.loads(path.read_text(encoding="utf-8"))
    weights = model["weights"]
    if model["version"] != 1 or len(weights) != len(CELL_MASKS) + 1:
        raise ValueError("DUR modeli uyumsuz.")
    threshold = model["threshold"]

    def predicts_stop(aspect, white_mask):
        return model["bias"] + sum(
            w * x for w, x in zip(weights, stop_features(aspect, white_mask))
        ) >= threshold

    return predicts_stop


def stop_sign_candidates(data, width, height, stride):
    step = max(1, width // 160)
    region = (0, 0, width, height)
    for primary, component in colored_components(data, stride, region, step, red_only=True):
        left, top, right, bottom = bounds = component_bounds(component)
        if bottom - top < width * 0.065:
            continue
        ratio = (right - left + step) / (bottom - top + step)
        if not 0.38 <= ratio <= 1.20:
            continue
        # Find the sign cheaply across the whole frame, then resolve the edges
        # only around the candidate so a small DUR inscription stays aligned.
        detail_step = max(1, step // 3)
        detail_region = (max(0, left - step), max(0, top - step),
                         min(width, right + step + 1), min(height, bottom + step + 1))
        details = colored_components(data, stride, detail_region, detail_step, red_only=True)
        _, detailed = max(details, key=lambda candidate: len(candidate[1]), default=(primary, component))
        left, top, right, bottom = bounds = component_bounds(detailed)
        if left < detail_step or top < detail_step or right >= width - detail_step or bottom >= height - detail_step:
            continue
        signature = signature_from_bounds(data, stride, primary, bounds, detail_step)
        if signature is not None:
            _, aspect, masks = signature
            yield bounds, aspect, masks[3]


def stop_sign_bounds(data, width, height, stride, predicts_stop):
    matches = (bounds for bounds, aspect, white_mask in stop_sign_candidates(data, width, height, stride)
               if predicts_stop(aspect, white_mask))
    return max(matches, key=lambda bounds: bounds[3] - bounds[1], default=None)


def rank_road_signs(example, fitted):
    color, ratio, masks = example
    ranked = []
    for label, (primary, prototypes) in fitted.items():
        if primary != color:
            continue
        distance = min(
            (masks[primary] ^ ref[primary]).bit_count()
            + 1.4 * (masks[3] ^ ref[3]).bit_count()
            + 1.15 * (masks[2] ^ ref[2]).bit_count()
            + 35 * abs(ratio - ref_ratio)
            for ref_ratio, ref in prototypes
        )
        ranked.append((distance, label))
    return sorted(ranked)


def load_road_sign_model():
    path = Path(__file__).with_name("levha_model.json")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw["version"] != 1 or raw["size"] != LEVHA_MODEL_SIZE or set(raw["signs"]) != set(SIGNS):
        raise ValueError("Levha modeli uyumsuz.")
    return {
        code: (color, [(ratio, tuple(int(mask, 16) for mask in masks))
                       for ratio, masks in prototypes])
        for code, (color, prototypes) in raw["signs"].items()
    }


def camera_road_signs(data, width, height, stride, fitted):
    step = max(1, width // 240)
    labels = {}
    for color, component in colored_components(data, stride, (0, 0, width, height), step):
        left, top, right, bottom = bounds = component_bounds(component)
        if min(right - left, bottom - top) < max(16, width * 0.036):
            continue
        if left < step or top < step or right >= width - step or bottom >= height - step:
            continue
        ratio = (right - left + step) / (bottom - top + step)
        if not 0.48 <= ratio <= 1.60:
            continue
        _, aspect, masks = signature_from_bounds(data, stride, color, bounds, step)
        compact = tuple(sum(1 << i for i, bit in enumerate(LEVHA_SAMPLE_BITS) if mask & bit)
                        for mask in masks[:4])
        ranked = rank_road_signs((color, math.log(aspect), compact), fitted)
        if len(ranked) >= 2 and ranked[0][0] <= 200 and ranked[1][0] - ranked[0][0] >= 12:
            code = ranked[0][1]
            labels[code] = max(labels.get(code, 0.0), max(right - left, bottom - top) / width)
    return labels


def recognize(signature, templates):
    if signature is None:
        return None
    primary, aspect, masks = signature
    ranked = []
    for code, (kind, ratio, expected_masks) in templates.items():
        if kind != primary:
            continue
        mismatch = sum((a ^ b).bit_count() for a, b in zip(masks, expected_masks)) / 3200
        # Beyaz ok, Gazebo ışığında griye dönebilir. Renkli zeminle ok arasındaki
        # şekil sınırı, aydınlık piksel sınıfına göre daha kararlı bir ipucudur.
        symbol_error = ((masks[primary] ^ expected_masks[primary]) & SYMBOL_AREA).bit_count() / 784
        ranked.append((0.55 * mismatch + 0.45 * symbol_error + 0.13 * abs(math.log(aspect / ratio)), code))
    ranked.sort()
    if len(ranked) < 2 or ranked[0][0] > 0.25 or ranked[1][0] - ranked[0][0] < 0.015:
        return None
    return ranked[0][1]


def load_templates():
    raw = json.loads((ASSETS.parent / "templates.json").read_text(encoding="utf-8"))
    return {
        code: (color, ratio, [int(mask, 16) for mask in masks])
        for code, (color, ratio, masks) in raw.items()
    }


def face_dimensions(texture, size=0.28):
    with texture.open("rb") as stream:
        header = stream.read(24)
    width = int.from_bytes(header[16:20], "big")
    height = int.from_bytes(header[20:24], "big")
    scale = size / max(width, height)
    return width * scale, height * scale


def face_mesh(path, texture, width, height):
    w, h = width / 2, height / 2
    path.write_text(f"""<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
  <asset><unit name="meter" meter="1"/><up_axis>Z_UP</up_axis></asset>
  <library_images><image id="sign"><init_from>{texture}</init_from></image></library_images>
  <library_effects><effect id="effect"><profile_COMMON>
    <newparam sid="surface"><surface type="2D"><init_from>sign</init_from></surface></newparam>
    <newparam sid="sampler"><sampler2D><source>surface</source></sampler2D></newparam>
    <technique sid="common"><lambert>
      <emission><texture texture="sampler" texcoord="UVSET0"/></emission>
      <diffuse><texture texture="sampler" texcoord="UVSET0"/></diffuse>
    </lambert></technique>
  </profile_COMMON></effect></library_effects>
  <library_materials><material id="material"><instance_effect url="#effect"/></material></library_materials>
  <library_geometries><geometry id="quad"><mesh>
    <source id="pos"><float_array id="pos-array" count="12">0 {-w} {-h} 0 {w} {-h} 0 {w} {h} 0 {-w} {h}</float_array>
      <technique_common><accessor source="#pos-array" count="4" stride="3"><param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common>
    </source>
    <source id="normal"><float_array id="normal-array" count="3">1 0 0</float_array>
      <technique_common><accessor source="#normal-array" count="1" stride="3"><param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common>
    </source>
    <source id="uv"><float_array id="uv-array" count="8">0 0 1 0 1 1 0 1</float_array>
      <technique_common><accessor source="#uv-array" count="4" stride="2"><param name="S" type="float"/><param name="T" type="float"/></accessor></technique_common>
    </source>
    <vertices id="vertices"><input semantic="POSITION" source="#pos"/></vertices>
    <triangles count="2" material="surface"><input semantic="VERTEX" source="#vertices" offset="0"/>
      <input semantic="NORMAL" source="#normal" offset="1"/><input semantic="TEXCOORD" source="#uv" offset="2" set="0"/>
      <p>0 0 0 1 0 1 2 0 2 0 0 0 2 0 2 3 0 3</p></triangles>
  </mesh></geometry></library_geometries>
  <library_visual_scenes><visual_scene id="scene"><node id="board">
    <instance_geometry url="#quad"><bind_material><technique_common>
      <instance_material symbol="surface" target="#material"><bind_vertex_input semantic="UVSET0" input_semantic="TEXCOORD" input_set="0"/></instance_material>
    </technique_common></bind_material></instance_geometry>
  </node></visual_scene></library_visual_scenes>
  <scene><instance_visual_scene url="#scene"/></scene>
</COLLADA>
""", encoding="utf-8")
