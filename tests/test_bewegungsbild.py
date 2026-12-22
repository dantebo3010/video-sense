"""Prueft bewegungsbild.py an selbst erzeugten Rauschvideos mit bekannter versteckter Form.

Jedes Einzelbild ist reines Rauschen. Die Form steckt nur darin, dass sich die Punkte innen anders bewegen
als aussen. Gemessen wird, wie gut die aus der Bewegung gewonnene Flaeche die wahre Form trifft
(Ueberdeckung = Schnittmenge / Vereinigung, 1.0 = perfekt).

Aufruf: python tests/test_bewegungsbild.py     -> schreibt tests/aus_bb/uebersicht.png
"""
import os
import sys

import cv2
import numpy as np

HIER = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HIER))
from bewegungsbild import bewegungsbild  # noqa: E402

AUS = os.path.join(HIER, "aus_bb")
B, H, FPS, SEK, KORN = 480, 320, 30, 3, 3


def form(name):
    m = np.zeros((H, B), np.uint8)
    cx, cy = B // 2, H // 2
    if name == "kreis":
        cv2.circle(m, (cx, cy), 90, 255, -1)
    elif name == "ring":
        cv2.circle(m, (cx, cy), 100, 255, 28)
    elif name == "stern":
        p = []
        for i in range(10):
            r = 120 if i % 2 == 0 else 50
            w = np.pi * i / 5 - np.pi / 2
            p.append((cx + r * np.cos(w), cy + r * np.sin(w)))
        cv2.fillPoly(m, [np.array(p, np.int32)], 255)
    elif name == "pfeil":
        p = [(90, 130), (280, 130), (280, 80), (400, 160), (280, 240), (280, 190), (90, 190)]
        cv2.fillPoly(m, [np.array(p, np.int32)], 255)
    elif name == "katze":  # Kopf mit zwei Ohren, Koerper, Schwanz
        cv2.ellipse(m, (250, 210), (110, 70), 0, 0, 360, 255, -1)
        cv2.circle(m, (150, 130), 55, 255, -1)
        cv2.fillPoly(m, [np.array([(105, 105), (115, 40), (150, 85)], np.int32)], 255)
        cv2.fillPoly(m, [np.array([(150, 85), (185, 40), (195, 105)], np.int32)], 255)
        cv2.ellipse(m, (380, 170), (60, 16), -50, 0, 360, 255, -1)
    elif name == "linien":  # duenne Strichzeichnung: Haus
        for a, b in [((140, 260), (340, 260)), ((140, 260), (140, 150)), ((340, 260), (340, 150)),
                     ((140, 150), (240, 70)), ((240, 70), (340, 150)), ((140, 150), (340, 150))]:
            cv2.line(m, a, b, 255, 14)
    elif name == "nichts":
        pass
    return m > 0


def rauschen(rng):
    klein = rng.random((H // KORN + 2, B // KORN + 2)) > 0.5
    return np.kron(klein, np.ones((KORN, KORN), bool))[:H, :B].astype(np.uint8) * 255


def erzeuge(pfad, maske, muster, rng):
    """muster: (v_innen, v_aussen) in Pixel/s als (x, y); 'flimmern' = aussen jedes Bild neu; 'wandert'
    verschiebt die Form selbst; 'nur_innen' = aussen gleichmaessig grau; 'quer' = innen senkrecht, aussen
    waagerecht; 'gleiche_richtung' = beide waagerecht, innen schneller; 'langsam' = nur 20 px/s."""
    innen, aussen = rauschen(rng), rauschen(rng)
    bilder = []
    for i in range(FPS * SEK):
        t = i / FPS
        m = maske
        if muster == "wandert":
            m = np.roll(maske, int(12 * t), axis=1)
        bild = np.where(m, np.roll(innen, (int(-60 * t), int(90 * t)), (0, 1)),
                        np.roll(aussen, (int(45 * t), int(-75 * t)), (0, 1)))
        if muster == "flimmern":
            bild = np.where(m, np.roll(innen, (int(-60 * t), int(90 * t)), (0, 1)), rauschen(rng))
        if muster == "nur_innen":
            bild = np.where(m, np.roll(innen, (int(-60 * t), int(90 * t)), (0, 1)), 128)
        if muster == "quer":
            bild = np.where(m, np.roll(innen, (int(90 * t), 0), (0, 1)),
                            np.roll(aussen, (0, int(90 * t)), (0, 1)))
        if muster == "gleiche_richtung":
            bild = np.where(m, np.roll(innen, (0, int(150 * t)), (0, 1)),
                            np.roll(aussen, (0, int(60 * t)), (0, 1)))
        if muster == "langsam":
            bild = np.where(m, np.roll(innen, (0, int(20 * t)), (0, 1)),
                            np.roll(aussen, (0, int(-20 * t)), (0, 1)))
        bilder.append(bild.astype(np.uint8))
    schreiber = cv2.VideoWriter(pfad, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (B, H), False)
    for bild in bilder:
        schreiber.write(bild)
    schreiber.release()
    return np.roll(maske, int(12 * (SEK / 2)), axis=1) if muster == "wandert" else maske


faelle = [
    ("kreis", "kreis", "standard"),
    ("ring", "ring", "standard"),
    ("stern", "stern", "standard"),
    ("pfeil", "pfeil", "standard"),
    ("katze", "katze", "standard"),
    ("linien (duenn)", "linien", "standard"),
    ("nichts versteckt", "nichts", "standard"),
    ("katze, nur innen", "katze", "nur_innen"),
    ("katze quer", "katze", "quer"),
    ("katze gleiche Richtung", "katze", "gleiche_richtung"),
    ("katze, aussen flimmert", "katze", "flimmern"),
    ("katze langsam", "katze", "langsam"),
    ("katze wandert", "katze", "wandert"),
]

# Mindest-Ueberdeckung je Fall: 0.05 unter dem Wert aus dem CI-Lauf auf main
# (kreis 0.99, ring 0.88, stern 0.93, pfeil 0.96, katze 0.97, linien 0.67,
# nur innen/quer/gleiche Richtung/langsam 0.97, aussen flimmert 0.80,
# wandert 0.96). "nichts versteckt" hat keine wahre Form, also keine Schwelle.
MINDEST = {
    "kreis": 0.94,
    "ring": 0.83,
    "stern": 0.88,
    "pfeil": 0.91,
    "katze": 0.92,
    "linien (duenn)": 0.62,
    "nichts versteckt": None,
    "katze, nur innen": 0.92,
    "katze quer": 0.92,
    "katze gleiche Richtung": 0.92,
    "katze, aussen flimmert": 0.75,
    "katze langsam": 0.92,
    "katze wandert": 0.91,
}


def main():
    os.makedirs(AUS, exist_ok=True)
    rng = np.random.default_rng(7)
    felder = []
    for name, formname, muster in faelle:
        pfad = os.path.join(AUS, formname + "_" + muster + ".mp4")
        wahr = erzeuge(pfad, form(formname), muster, rng)
        gefunden = bewegungsbild(pfad)
        schnitt = (wahr & gefunden).sum()
        vereinigung = (wahr | gefunden).sum()
        wert = schnitt / vereinigung if vereinigung else 0.0
        print(f"{name:26s} Ueberdeckung {wert:.2f}")
        mindest = MINDEST[name]
        if mindest is not None:
            assert wert >= mindest, f"{name}: {wert:.2f} unter Mindestwert {mindest:.2f}"
        felder.append(np.hstack([wahr.astype(np.uint8) * 255, gefunden.astype(np.uint8) * 255]))
    cv2.imwrite(os.path.join(AUS, "uebersicht.png"), np.vstack(felder))
    print("Bild:", os.path.join(AUS, "uebersicht.png"))


if __name__ == "__main__":
    main()

