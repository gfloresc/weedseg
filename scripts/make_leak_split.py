"""Split de control de fuga por sesión: mismo test, mismo val y mismo tamaño de train, con y sin fuga.

Parte del split `session`. Las imágenes de cada sesión de prueba se dividen al azar en dos mitades:
  - B (test fijo): la mitad que se evalúa en ambas condiciones (en sesiones de una imagen, esa imagen).
  - A (fuga): la otra mitad, que solo entra al entrenamiento de la condición con fuga.
Condiciones:
  - limpia  (`session_half`): train = train de `session` (sin imágenes de las sesiones de prueba).
  - con fuga (`session_leak`): train = train de `session` sin |A| imágenes al azar, más A (mismo tamaño).
Ambas usan el val de `session` y el test B, así que la única diferencia es si el entrenamiento vio otras imágenes
de las sesiones de prueba. La condición limpia no requiere entrenar: son las corridas `*_session_s?` evaluadas en B.

Uso: python scripts/make_leak_split.py [--seed 0]
"""
import argparse
import random
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "splits" / "cropandweed_maize"


def read(scheme, split):
    return (ROOT / scheme / f"{split}.txt").read_text().split()


def write(scheme, parts):
    out = ROOT / scheme
    out.mkdir(parents=True, exist_ok=True)
    for split, names in parts.items():
        (out / f"{split}.txt").write_text("".join(f"{n}\n" for n in sorted(names)))
    print(scheme, ", ".join(f"{k}={len(v)}" for k, v in parts.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    train, val, test = (read("session", s) for s in ("train", "val", "test"))

    by_session = defaultdict(list)
    for n in sorted(test):
        by_session[n[:8]].append(n)
    leak, fixed_test = [], []
    for s in sorted(by_session):
        names = by_session[s][:]
        rng.shuffle(names)
        k = len(names) // 2  # A recibe la mitad inferior; B conserva la imagen impar
        leak += names[:k]
        fixed_test += names[k:]

    kept = sorted(train)
    rng.shuffle(kept)
    leak_train = kept[len(leak):] + leak
    assert len(leak_train) == len(train) and not set(leak_train) & set(fixed_test)
    assert {n[:8] for n in fixed_test} <= {n[:8] for n in leak} | {s for s, v in by_session.items() if len(v) == 1}

    write("session_half", {"train": train, "val": val, "test": fixed_test})
    write("session_leak", {"train": leak_train, "val": val, "test": fixed_test})
    print(f"fuga: {len(leak)} imágenes de {len(by_session)} sesiones de prueba "
          f"({100 * len(leak) / len(leak_train):.1f}% del train)")


if __name__ == "__main__":
    main()
