"""Ferramenta para desenhar as zonas das abordagens sobre o primeiro quadro do vídeo/imagem.

Uso:
  python calibrar.py --fonte video.mp4 --config config.json --abordagens norte sul leste oeste

Controles (janela do OpenCV):
  clique esquerdo = adiciona ponto | Enter = conclui a zona atual | r = refaz a zona | q = sai
As coordenadas são salvas normalizadas (0 a 1), independentes da resolução.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

CORES = [(0, 200, 255), (0, 255, 120), (255, 120, 0), (200, 0, 255)]


def primeiro_quadro(fonte):
    p = Path(fonte)
    if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        return cv2.imread(str(p))
    cap = cv2.VideoCapture(str(p))
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fonte", required=True)
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--abordagens", nargs="+", default=["norte", "sul", "leste", "oeste"])
    args = ap.parse_args()

    base = primeiro_quadro(args.fonte)
    if base is None:
        raise SystemExit("Não foi possível ler o quadro.")
    h, w = base.shape[:2]
    zonas, pontos = {}, []

    def clique(evento, x, y, *_):
        if evento == cv2.EVENT_LBUTTONDOWN:
            pontos.append((x, y))

    cv2.namedWindow("calibrar")
    cv2.setMouseCallback("calibrar", clique)
    i = 0
    while i < len(args.abordagens):
        nome = args.abordagens[i]
        img = base.copy()
        for k, (n, pts) in enumerate(zonas.items()):
            cv2.polylines(img, [np.array(pts, np.int32)], True, CORES[k % 4], 2)
        for p in pontos:
            cv2.circle(img, p, 4, (0, 0, 255), -1)
        if len(pontos) > 1:
            cv2.polylines(img, [np.array(pontos, np.int32)], False, (0, 0, 255), 2)
        cv2.putText(img, f"Desenhe a zona: {nome} (Enter conclui, r refaz)", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow("calibrar", img)
        tecla = cv2.waitKey(30) & 0xFF
        if tecla == ord("q"):
            break
        if tecla == ord("r"):
            pontos.clear()
        if tecla in (13, 10) and len(pontos) >= 3:
            zonas[nome] = list(pontos)
            pontos.clear()
            i += 1
    cv2.destroyAllWindows()

    if len(zonas) < len(args.abordagens):
        print("Calibração incompleta; nada foi salvo.")
        return
    caminho = Path(args.config)
    cfg = json.loads(caminho.read_text(encoding="utf-8")) if caminho.exists() else {}
    cfg["abordagens"] = {n: [[round(x / w, 4), round(y / h, 4)] for x, y in pts]
                         for n, pts in zonas.items()}
    caminho.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Zonas salvas em {caminho}")


if __name__ == "__main__":
    main()
