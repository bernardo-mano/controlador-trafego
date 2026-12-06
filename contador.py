"""Detecção, rastreamento e contagem de veículos por abordagem do cruzamento.

- Detecção/rastreamento: YOLO (Ultralytics) + ByteTrack.
- Volume: veículos distintos (IDs do rastreador) que entram na zona da abordagem.
- Fila: veículos presentes na zona (média ao longo da janela de análise).
- Os veículos são ponderados em PCE (unidade de carro de passeio).
"""
from __future__ import annotations

from collections import Counter

CLASSES_COCO = {2: "carro", 3: "moto", 5: "onibus", 7: "caminhao"}
PCE = {"carro": 1.0, "moto": 0.5, "onibus": 2.0, "caminhao": 2.0}

COR_ZONAS = [(0, 200, 255), (0, 255, 120), (255, 120, 0), (200, 0, 255)]


def ponto_em_poligono(ponto, poligono) -> bool:
    """Teste de ray casting. `poligono` é uma lista de (x, y)."""
    x, y = ponto
    dentro = False
    j = len(poligono) - 1
    for i in range(len(poligono)):
        xi, yi = poligono[i]
        xj, yj = poligono[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            dentro = not dentro
        j = i
    return dentro


class ContadorTrafego:
    def __init__(self, zonas: dict, modelo: str = "yolov8n.pt", confianca: float = 0.35,
                 tamanho_img: int = 960, dispositivo=None):
        """`zonas`: {abordagem: [(x, y), ...]} em pixels."""
        self.zonas = zonas
        self.modelo_path = modelo
        self.confianca = confianca
        self.tamanho_img = tamanho_img
        self.dispositivo = dispositivo
        self._modelo = None
        self._ja_contados = {a: set() for a in zonas}  # IDs contados desde o início
        self.reiniciar_janela()

    # ------------------------------------------------------------------ janela
    def reiniciar_janela(self):
        self.volume_janela = {a: Counter() for a in self.zonas}
        self._soma_fila = {a: 0.0 for a in self.zonas}
        self._soma_fila_n = {a: 0.0 for a in self.zonas}
        self.fila_atual = {a: [] for a in self.zonas}

    def atualizar(self, deteccoes):
        """`deteccoes`: lista de (id | None, classe, (cx, cy))."""
        self.fila_atual = {a: [] for a in self.zonas}
        for tid, classe, centro in deteccoes:
            for abordagem, poligono in self.zonas.items():
                if ponto_em_poligono(centro, poligono):
                    self.fila_atual[abordagem].append(classe)
                    if tid is not None and tid not in self._ja_contados[abordagem]:
                        self._ja_contados[abordagem].add(tid)
                        self.volume_janela[abordagem][classe] += 1
                    break
        for a in self.zonas:
            self._soma_fila[a] += sum(PCE[c] for c in self.fila_atual[a])
            self._soma_fila_n[a] += 1

    def metricas_janela(self, duracao_s: float) -> dict:
        saida = {}
        for a in self.zonas:
            vol = self.volume_janela[a]
            vol_pce = sum(PCE[c] * n for c, n in vol.items())
            n = max(self._soma_fila_n[a], 1)
            saida[a] = {
                "volume": int(sum(vol.values())),
                "volume_pce": vol_pce,
                "fluxo_pce_vph": vol_pce * 3600.0 / duracao_s,
                "fila_media_pce": self._soma_fila[a] / n,
                "por_classe": dict(vol),
            }
        return saida

    # --------------------------------------------------------------- detecção
    def _carregar_modelo(self):
        if self._modelo is None:
            from ultralytics import YOLO  # importado aqui para não exigir na simulação
            self._modelo = YOLO(self.modelo_path)
        return self._modelo

    def processar_frame(self, frame, rastrear: bool = True):
        """Roda a detecção (com ou sem rastreamento) e atualiza as contagens."""
        modelo = self._carregar_modelo()
        args = dict(classes=list(CLASSES_COCO), conf=self.confianca, imgsz=self.tamanho_img,
                    device=self.dispositivo, verbose=False)
        if rastrear:
            r = modelo.track(frame, persist=True, tracker="bytetrack.yaml", **args)[0]
        else:
            r = modelo.predict(frame, **args)[0]

        deteccoes = []
        if r.boxes is not None and len(r.boxes):
            caixas = r.boxes.xyxy.cpu().numpy()
            classes = r.boxes.cls.cpu().numpy().astype(int)
            ids = (r.boxes.id.cpu().numpy().astype(int) if r.boxes.id is not None
                   else [None] * len(classes))
            for (x1, y1, x2, y2), c, i in zip(caixas, classes, ids):
                ponto = ((x1 + x2) / 2.0, float(y2))  # base do veículo (contato com a via)
                deteccoes.append((None if i is None else int(i), CLASSES_COCO[int(c)], ponto))
        self.atualizar(deteccoes)
        return deteccoes

    def desenhar(self, frame, deteccoes):
        import cv2
        import numpy as np
        for k, (abordagem, poligono) in enumerate(self.zonas.items()):
            cor = COR_ZONAS[k % len(COR_ZONAS)]
            pts = np.array(poligono, dtype=np.int32)
            cv2.polylines(frame, [pts], True, cor, 2)
            fila = sum(PCE[c] for c in self.fila_atual[abordagem])
            cv2.putText(frame, f"{abordagem}: fila {fila:.1f} PCE", tuple(pts[0]),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, cor, 2)
        for _, classe, (cx, cy) in deteccoes:
            cv2.circle(frame, (int(cx), int(cy)), 4, (0, 0, 255), -1)
        return frame
