"""Semáforo inteligente: contagem de veículos por visão computacional + IA para tempos de verde.

Uso:
  python main.py treinar   --config config.json --saida agente_q.json
  python main.py comparar  --config config.json --agente agente_q.json
  python main.py analisar  --config config.json --agente agente_q.json --fonte video.mp4
  python main.py analisar  --config config.json --agente agente_q.json --fonte pasta_de_imagens/
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from contador import ContadorTrafego
from controlador import AgenteQ, ConfigSinal, comparar, plano_agente, treinar, webster

EXT_IMAGEM = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def carregar_config(caminho):
    dados = json.loads(Path(caminho).read_text(encoding="utf-8"))
    cfg = ConfigSinal.de_dict(dados.get("sinal", {}), dados["fases"], dados.get("faixas", {}))
    return cfg, dados["abordagens"]


def zonas_em_pixels(zonas_norm: dict, largura: int, altura: int) -> dict:
    return {a: [(x * largura, y * altura) for x, y in pts] for a, pts in zonas_norm.items()}


def linha_csv(rotulo, metricas, web, ag, cfg):
    linha = {"janela": rotulo}
    for a, m in metricas.items():
        linha[f"{a}_volume"] = m["volume"]
        linha[f"{a}_fluxo_pce_vph"] = round(m["fluxo_pce_vph"], 1)
        linha[f"{a}_fila_media_pce"] = round(m["fila_media_pce"], 2)
    for f in cfg.nomes_fases:
        linha[f"webster_verde_{f}"] = round(web["verdes"][f], 1)
    linha["webster_ciclo"] = round(web["ciclo"], 1)
    for f in cfg.nomes_fases:
        linha[f"agente_verde_{f}"] = round(ag["verdes"][f], 1)
    linha["agente_ciclo"] = round(ag["ciclo"], 1)
    return linha


def decidir(cfg, agente, metricas, fluxo_de_fila=None):
    filas = {a: m["fila_media_pce"] for a, m in metricas.items()}
    if fluxo_de_fila:   # imagens: sem vídeo não há fluxo; usa a fila como proxy
        fluxos = {a: q * 3600.0 / fluxo_de_fila for a, q in filas.items()}
    else:
        fluxos = {a: m["fluxo_pce_vph"] for a, m in metricas.items()}
    return webster(cfg, fluxos), plano_agente(cfg, agente, filas)


def salvar_csv(linhas, caminho):
    if not linhas:
        return
    with open(caminho, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)
    print(f"Resultados salvos em {caminho}")


def imprimir(rotulo, web, ag):
    print(f"[{rotulo}] Webster: {web['verdes']} (ciclo {web['ciclo']:.0f}s) | "
          f"Agente: {ag['verdes']} (ciclo {ag['ciclo']:.0f}s)")


# ------------------------------------------------------------------------------ comandos
def cmd_treinar(args):
    cfg, _ = carregar_config(args.config)
    print("Treinando agente Q-learning no simulador...")
    agente = treinar(cfg, episodios=args.episodios, semente=args.semente)
    agente.salvar(args.saida, len(cfg.fases))
    print(f"Agente salvo em {args.saida}")


def cmd_comparar(args):
    cfg, _ = carregar_config(args.config)
    agente = AgenteQ.carregar(args.agente)
    n = len(cfg.fases)
    cenarios = {"baixo (200 vph/fase)": [200] * n, "medio (450 vph/fase)": [450] * n,
                "alto (650 vph/fase)": [650] * n,
                "desbalanceado": [700] + [200] * (n - 1)}
    res = comparar(cfg, agente, cenarios, repeticoes=args.repeticoes)
    print(f"{'Cenário':<24}{'Fixo 30s':>10}{'Webster':>10}{'Agente Q':>10}   (atraso médio, s/veículo)")
    for nome, r in res.items():
        print(f"{nome:<24}{r['fixo_30s']:>10.1f}{r['webster']:>10.1f}{r['agente_q']:>10.1f}")


def cmd_analisar(args):
    import cv2
    cfg, zonas_norm = carregar_config(args.config)
    agente = AgenteQ.carregar(args.agente)
    fonte = Path(args.fonte)
    saida = Path(args.saida)
    saida.mkdir(parents=True, exist_ok=True)
    linhas = []

    if fonte.is_dir() or fonte.suffix.lower() in EXT_IMAGEM:
        arquivos = (sorted(p for p in fonte.iterdir() if p.suffix.lower() in EXT_IMAGEM)
                    if fonte.is_dir() else [fonte])
        contador = None
        for p in arquivos:
            frame = cv2.imread(str(p))
            if frame is None:
                print(f"Não foi possível ler {p}")
                continue
            if contador is None:
                h, w = frame.shape[:2]
                contador = ContadorTrafego(zonas_em_pixels(zonas_norm, w, h), args.modelo, args.confianca)
            contador.reiniciar_janela()
            dets = contador.processar_frame(frame, rastrear=False)
            metricas = contador.metricas_janela(duracao_s=args.ciclo_ref)
            web, ag = decidir(cfg, agente, metricas, fluxo_de_fila=args.ciclo_ref)
            imprimir(p.name, web, ag)
            linhas.append(linha_csv(p.name, metricas, web, ag, cfg))
            cv2.imwrite(str(saida / f"anotada_{p.name}"), contador.desenhar(frame, dets))
    else:
        cap = cv2.VideoCapture(str(fonte))
        if not cap.isOpened():
            raise SystemExit(f"Não foi possível abrir {fonte}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        contador = ContadorTrafego(zonas_em_pixels(zonas_norm, w, h), args.modelo, args.confianca)
        salto = max(1, round(fps / args.fps_analise))
        escritor = None
        if args.salvar_video:
            escritor = cv2.VideoWriter(str(saida / "anotado.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                       fps / salto, (w, h))
        idx, inicio_janela = 0, 0.0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % salto == 0:
                dets = contador.processar_frame(frame, rastrear=True)
                if escritor:
                    escritor.write(contador.desenhar(frame, dets))
                t = idx / fps
                if t - inicio_janela >= args.janela:
                    metricas = contador.metricas_janela(t - inicio_janela)
                    web, ag = decidir(cfg, agente, metricas)
                    rotulo = f"{inicio_janela:.0f}-{t:.0f}s"
                    imprimir(rotulo, web, ag)
                    linhas.append(linha_csv(rotulo, metricas, web, ag, cfg))
                    contador.reiniciar_janela()
                    inicio_janela = t
            idx += 1
        # janela final parcial (só se tiver pelo menos metade da janela)
        t = idx / fps
        if t - inicio_janela >= args.janela / 2:
            metricas = contador.metricas_janela(t - inicio_janela)
            web, ag = decidir(cfg, agente, metricas)
            rotulo = f"{inicio_janela:.0f}-{t:.0f}s"
            imprimir(rotulo, web, ag)
            linhas.append(linha_csv(rotulo, metricas, web, ag, cfg))
        cap.release()
        if escritor:
            escritor.release()

    salvar_csv(linhas, saida / "resultados.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("treinar")
    t.add_argument("--config", default="config.json")
    t.add_argument("--saida", default="agente_q.json")
    t.add_argument("--episodios", type=int, default=4000)
    t.add_argument("--semente", type=int, default=0)
    t.set_defaults(func=cmd_treinar)

    c = sub.add_parser("comparar")
    c.add_argument("--config", default="config.json")
    c.add_argument("--agente", default="agente_q.json")
    c.add_argument("--repeticoes", type=int, default=20)
    c.set_defaults(func=cmd_comparar)

    a = sub.add_parser("analisar")
    a.add_argument("--config", default="config.json")
    a.add_argument("--agente", default="agente_q.json")
    a.add_argument("--fonte", required=True, help="vídeo, imagem ou pasta de imagens")
    a.add_argument("--saida", default="saida")
    a.add_argument("--modelo", default="yolov8n.pt")
    a.add_argument("--confianca", type=float, default=0.35)
    a.add_argument("--janela", type=float, default=60.0, help="janela de análise em segundos de vídeo")
    a.add_argument("--fps-analise", type=float, default=10.0, help="quadros analisados por segundo")
    a.add_argument("--ciclo-ref", type=float, default=60.0,
                   help="imagens: ciclo de referência (s) usado para converter fila em fluxo")
    a.add_argument("--salvar-video", action="store_true")
    a.set_defaults(func=cmd_analisar)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
