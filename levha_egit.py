"""Diğer levhalar için çevrimdışı model eğitimi ve sentetik doğrulama."""

import json
import math
from pathlib import Path
import random

from trafik_levhalari import LEVHA_MODEL_SIZE, SIGNS, load_templates, rank_road_signs


ROOT = Path(__file__).resolve().parent
SIZE = LEVHA_MODEL_SIZE
PIXELS = SIZE * SIZE
CHANNELS = (0, 1, 2, 3)
TRAIN_PER_LEVHA = 144
TEST_POSITIVE = 1000
TEST_NEGATIVE = 1000


def template_pixels(masks):
    return [
        next(code for code, mask in enumerate(masks) if mask & (1 << (40 * y + x)))
        for y in range(40) for x in range(40)
    ]


def sample(template, rng):
    # Normalize size; vary the crop, apparent shape, tilt and pixel colors.
    primary, ratio, source = template
    dx, dy = rng.uniform(-2.2, 2.2), rng.uniform(-2.2, 2.2)
    sx, sy = rng.uniform(0.82, 1.22), rng.uniform(0.84, 1.16)
    shear = rng.uniform(-0.20, 0.20)
    angle = rng.uniform(-0.22, 0.22)
    c, s = math.cos(angle), math.sin(angle)
    black_loss, white_loss = rng.uniform(0.01, 0.13), rng.uniform(0.01, 0.19)
    planes = [0] * 5
    for row in range(SIZE):
        py = row + 0.5 - SIZE / 2 - dy
        for col in range(SIZE):
            px = col + 0.5 - SIZE / 2 - dx
            x = math.floor(20 + 2 * (c * px + (s - shear) * py) / sx)
            y = math.floor(20 + 2 * (-s * px + c * py) / sy)
            color = source[40 * y + x] if 0 <= x < 40 and 0 <= y < 40 else 4
            noise = rng.random()
            if noise < 0.012:
                color = rng.randrange(5)
            elif (color == 2 and noise < black_loss) or (color == 3 and noise < white_loss):
                color = 4
            planes[color] |= 1 << (SIZE * row + col)
    bucket = (round(dx / 1.6), round(dy / 1.6))
    return bucket, (primary, math.log(ratio * sx / sy), tuple(planes[c] for c in CHANNELS))


def fit(templates, seed):
    rng = random.Random(seed)
    fitted = {}
    for label, template in templates.items():
        groups = {}
        for _ in range(TRAIN_PER_LEVHA):
            bucket, example = sample(template, rng)
            groups.setdefault(bucket, []).append(example)
        prototypes = []
        for group in groups.values():
            vote_limit = (len(group) + 1) // 2
            masks = tuple(
                sum(1 << i for i in range(PIXELS)
                    if sum(bool(masks[channel] & (1 << i)) for _, _, masks in group) >= vote_limit)
                for channel in CHANNELS
            )
            ratio = sum(ratio for _, ratio, _ in group) / len(group)
            prototypes.append((ratio, masks))
        fitted[label] = (template[0], prototypes)
    return fitted


def main():
    templates = {label: (color, ratio, template_pixels(masks))
                 for label, (color, ratio, masks) in load_templates().items()}
    fitted = fit(templates, seed=3701)
    rng = random.Random(8229)
    predictions = {
        label: [rank_road_signs(sample(template, rng)[1], fitted)[0][1] for _ in range(TEST_POSITIVE)]
        for label, template in templates.items()
    }
    for label, results in predictions.items():
        sources = [other for other in predictions if other != label]
        negatives = [predictions[sources[i % len(sources)]][i // len(sources)]
                     for i in range(TEST_NEGATIVE)]
        positives_correct = results.count(label)
        negatives_correct = TEST_NEGATIVE - negatives.count(label)
        print(f"{label}\t{SIGNS[label]}\t{positives_correct}\t{negatives_correct}\t"
              f"{positives_correct + negatives_correct}/{TEST_POSITIVE + TEST_NEGATIVE}")
    model = {label: (color, [(ratio, [format(mask, 'x') for mask in masks])
                             for ratio, masks in prototypes])
             for label, (color, prototypes) in fitted.items()}
    (ROOT / "levha_model.json").write_text(
        json.dumps({"version": 1, "size": SIZE, "signs": model}, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
