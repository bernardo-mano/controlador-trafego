"""Validação no simulador SUMO (via TraCI): tempo fixo x Webster x agente Q-learning.

Pré-requisitos:  pip install eclipse-sumo traci sumolib

Uso:
  python sumo_experimento.py preparar                       # gera a rede do cruzamento
  python sumo_experimento.py comparar --repeticoes 5        # compara os 3 métodos nos 4 cenários
  python sumo_experimento.py comparar --cenarios alta desbalanceada --repeticoes 5
  python sumo_experimento.py visualizar --cenario media --metodo agente_q --atraso 50  # assistir no sumo-gui
  python sumo_experimento.py treinar --episodios 200 --saida agente_sumo.json

O cruzamento tem 4 abordagens (N, S, E, W) com o número de faixas definido em config.json.
Os três métodos usam o mesmo controle de fases (verde -> amarelo -> todo-vermelho) aplicado
via TraCI, de modo que a única diferença entre eles é a duração do verde.
Nomes das abordagens em config.json devem ser: norte, sul, leste, oeste.
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from controlador import ACOES_VERDE, AgenteQ, estado_de_filas, plano_agente, webster
from main import carregar_config

PASTA = Path("sumo")
REDE = PASTA / "cruzamento.net.xml"
LETRA = {"norte": "N", "sul": "S", "leste": "E", "oeste": "W"}
ABORDAGEM = {v: k for k, v in LETRA.items()}
RETA = {"N": "S", "S": "N", "E": "W", "W": "E"}
DIREITA = {"N": "W", "S": "E", "E": "N", "W": "S"}
ESQUERDA = {"N": "E", "S": "W", "E": "S", "W": "N"}
PROPORCAO = {"reta": 0.70, "direita": 0.15, "esquerda": 0.15}


# ------------------------------------------------------------------------------ preparação
def preparar_rede(cfg, comprimento: int = 300, velocidade: float = 13.89):
    """Gera nós/arestas e converte para rede SUMO com netconvert."""
    import sumolib
    PASTA.mkdir(exist_ok=True)
    nos = f"""<nodes>
  <node id="C" x="0" y="0" type="traffic_light"/>
  <node id="N" x="0" y="{comprimento}"/>
  <node id="S" x="0" y="-{comprimento}"/>
  <node id="E" x="{comprimento}" y="0"/>
  <node id="W" x="-{comprimento}" y="0"/>
</nodes>"""
    arestas = "<edges>\n"
    for nome, letra in LETRA.items():
        f = cfg.n_faixas(nome)
        arestas += f'  <edge id="{letra}_in" from="{letra}" to="C" numLanes="{f}" speed="{velocidade}"/>\n'
        arestas += f'  <edge id="{letra}_out" from="C" to="{letra}" numLanes="{f}" speed="{velocidade}"/>\n'
    arestas += "</edges>"
    (PASTA / "nos.nod.xml").write_text(nos)
    (PASTA / "arestas.edg.xml").write_text(arestas)
    subprocess.run([sumolib.checkBinary("netconvert"),
                    "--node-files", str(PASTA / "nos.nod.xml"),
                    "--edge-files", str(PASTA / "arestas.edg.xml"),
                    "-o", str(REDE), "--no-turnarounds", "true"], check=True)
    print(f"Rede gerada em {REDE}")


def escrever_rotas(caminho: Path, cfg, demandas_fase_vph, duracao: int = 3600):
    """Fluxos com chegadas exponenciais. Demanda dada por FAIXA e por fase (veíc./h)."""
    linhas = ['<routes>',
              '  <vType id="carro" accel="2.6" decel="4.5" length="5" minGap="2.5" '
              'maxSpeed="13.89" sigma="0.5"/>']
    for letra in "NSEW":
        linhas.append(f'  <route id="{letra}_reta" edges="{letra}_in {RETA[letra]}_out"/>')
        linhas.append(f'  <route id="{letra}_direita" edges="{letra}_in {DIREITA[letra]}_out"/>')
        linhas.append(f'  <route id="{letra}_esquerda" edges="{letra}_in {ESQUERDA[letra]}_out"/>')
    for fase, d_faixa in zip(cfg.nomes_fases, demandas_fase_vph):
        for abordagem in cfg.fases[fase]:
            letra = LETRA[abordagem]
            vph_abordagem = d_faixa * cfg.n_faixas(abordagem)
            for mov, prop in PROPORCAO.items():
                taxa = vph_abordagem * prop / 3600.0
                if taxa <= 0:
                    continue
                linhas.append(
                    f'  <flow id="f_{letra}_{mov}" type="carro" route="{letra}_{mov}" begin="0" '
                    f'end="{duracao}" period="exp({taxa:.6f})" departLane="best" departSpeed="max"/>')
    linhas.append('</routes>')
    caminho.write_text("\n".join(linhas))


# ------------------------------------------------------------------------------ controladores
class CtrlFixo:
    nome = "fixo_30s"

    def __init__(self, verde: float = 30.0):
        self.g = verde

    def verde(self, fase, filas, atraso):
        return self.g


class CtrlWebster:
    nome = "webster"

    def __init__(self, cfg, demandas_fase):
        fluxos = {ab: d * cfg.n_faixas(ab) for fase, d in zip(cfg.nomes_fases, demandas_fase)
                  for ab in cfg.fases[fase]}
        self.verdes = list(webster(cfg, fluxos)["verdes"].values())

    def verde(self, fase, filas, atraso):
        return self.verdes[fase]


class CtrlAgente:
    nome = "agente_q"

    def __init__(self, cfg, agente: AgenteQ, treino: bool = False, epsilon: float = 0.0):
        self.cfg, self.agente, self.treino, self.epsilon = cfg, agente, treino, epsilon
        self.ultimo = None

    def verde(self, fase, filas, atraso):
        if self.treino:
            s = estado_de_filas(self.cfg, filas, fase)
            if self.ultimo is not None:
                s0, a0 = self.ultimo
                self.agente.atualizar(s0, a0, -atraso / 1000.0, s, False)
            a = self.agente.escolher(s, self.epsilon)
            self.ultimo = (s, a)
            return float(ACOES_VERDE[a])
        plano = plano_agente(self.cfg, self.agente, filas)
        return plano["verdes"][self.cfg.nomes_fases[fase]]


# ------------------------------------------------------------------------------ execução
def _estrutura_semaforo(traci, cfg):
    """Descobre, via TraCI, a qual fase pertence cada sinal e quais faixas chegam em cada abordagem."""
    tls = traci.trafficlight.getIDList()[0]
    fase_da_abordagem = {ab: f for f, abs_ in cfg.fases.items() for ab in abs_}
    grupos, lanes = [], {ab: set() for ab in LETRA}
    for ligacoes in traci.trafficlight.getControlledLinks(tls):
        faixa_entrada = ligacoes[0][0]
        abordagem = ABORDAGEM[faixa_entrada[0]]
        grupos.append(fase_da_abordagem[abordagem])
        lanes[abordagem].add(faixa_entrada)
    return tls, grupos, {ab: sorted(v) for ab, v in lanes.items()}


def _filas(traci, lanes):
    return {ab: float(sum(traci.lane.getLastStepHaltingNumber(l) for l in ls))
            for ab, ls in lanes.items()}


def executar(cfg, demandas, ctrl, semente: int, escala: float = 1.0, gui: bool = False,
             duracao: int = 3600, limite: int = 5400, atraso_gui_ms: int = 0) -> dict:
    """Roda uma simulação e devolve métricas. `demandas`: veíc./h por faixa, por fase."""
    import sumolib
    import traci

    tmp = Path(tempfile.mkdtemp(prefix="sumo_"))
    rotas, trip = tmp / "rotas.rou.xml", tmp / "tripinfo.xml"
    escrever_rotas(rotas, cfg, [d * escala for d in demandas], duracao)
    cmd = [sumolib.checkBinary("sumo-gui" if gui else "sumo"),
           "-n", str(REDE), "-r", str(rotas), "--tripinfo-output", str(trip),
           "--seed", str(semente), "--no-warnings", "--no-step-log",
           "--time-to-teleport", "-1"]
    if gui:                                   # inicia sozinho e fecha ao terminar
        cmd += ["--start", "--quit-on-end", "--delay", str(atraso_gui_ms)]
    traci.start(cmd)
    try:
        tls, grupos, lanes = _estrutura_semaforo(traci, cfg)
        estados = {f: ("".join("G" if g == f else "r" for g in grupos),
                       "".join("y" if g == f else "r" for g in grupos)) for f in cfg.nomes_fases}
        todo_vermelho = "r" * len(grupos)
        t, fase, soma_fila, atraso_acum = 0, 0, 0.0, 0.0
        n = len(cfg.nomes_fases)
        while t < limite:
            filas = _filas(traci, lanes)
            g = ctrl.verde(fase, filas, atraso_acum)
            atraso_acum = 0.0
            verde, amarelo = estados[cfg.nomes_fases[fase]]
            for estado, dur in ((verde, g), (amarelo, cfg.amarelo), (todo_vermelho, cfg.todo_vermelho)):
                traci.trafficlight.setRedYellowGreenState(tls, estado)
                for _ in range(int(round(dur))):
                    traci.simulationStep()
                    t += 1
                    parados = sum(_filas(traci, lanes).values())
                    soma_fila += parados
                    atraso_acum += parados
            fase = (fase + 1) % n
            if t >= duracao and traci.simulation.getMinExpectedNumber() == 0:
                break
        pendentes = int(traci.simulation.getMinExpectedNumber())
    finally:
        traci.close()

    viagens = ET.parse(trip).getroot().findall("tripinfo")
    espera = [float(v.get("waitingTime")) for v in viagens]
    perda = [float(v.get("timeLoss")) for v in viagens]
    return {"concluidos": len(viagens), "pendentes": pendentes,
            "espera_media_s": float(np.mean(espera)) if espera else float("nan"),
            "perda_tempo_media_s": float(np.mean(perda)) if perda else float("nan"),
            "fila_media_veic": soma_fila / max(t, 1)}


# ------------------------------------------------------------------------------ comandos
def cenarios(n):
    return {"baixa": [200] * n, "media": [450] * n, "alta": [650] * n,
            "desbalanceada": [700] + [200] * (n - 1)}


def cmd_preparar(args):
    cfg, _ = carregar_config(args.config)
    preparar_rede(cfg)


def cmd_comparar(args):
    cfg, _ = carregar_config(args.config)
    agente = AgenteQ.carregar(args.agente)
    n = len(cfg.fases)
    linhas, resumo = [], {}
    todos = cenarios(n)
    selecionados = {k: todos[k] for k in (args.cenarios or todos)}
    for nome, dem in selecionados.items():
        for rep in range(args.repeticoes):
            metodos = [CtrlFixo(), CtrlWebster(cfg, [d * args.escala for d in dem]),
                       CtrlAgente(cfg, agente)]
            for ctrl in metodos:                       # mesma semente para os 3 (comparação pareada)
                m = executar(cfg, dem, ctrl, semente=1000 + rep, escala=args.escala, gui=args.gui)
                linhas.append({"cenario": nome, "metodo": ctrl.nome, "repeticao": rep, **m})
                resumo.setdefault((nome, ctrl.nome), []).append(m["espera_media_s"])
                print(f"{nome:14} {ctrl.nome:9} rep {rep}: espera {m['espera_media_s']:.1f}s "
                      f"fila {m['fila_media_veic']:.1f} concluídos {m['concluidos']} pendentes {m['pendentes']}")
    PASTA.mkdir(exist_ok=True)
    with open(PASTA / args.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)
    print(f"\n{'Cenário':<15}{'Fixo 30s':>10}{'Webster':>10}{'Agente Q':>10}   (espera média, s/veículo)")
    for nome in selecionados:
        v = [np.mean(resumo[(nome, m)]) for m in ("fixo_30s", "webster", "agente_q")]
        print(f"{nome:<15}{v[0]:>10.1f}{v[1]:>10.1f}{v[2]:>10.1f}")
    print(f"Detalhes em {PASTA / args.csv}")


def cmd_visualizar(args):
    """Roda UMA simulação no sumo-gui, com atraso por passo, para acompanhar/gravar."""
    cfg, _ = carregar_config(args.config)
    n = len(cfg.fases)
    dem = cenarios(n)[args.cenario]
    if args.metodo == "fixo_30s":
        ctrl = CtrlFixo()
    elif args.metodo == "webster":
        ctrl = CtrlWebster(cfg, [d * args.escala for d in dem])
    else:
        ctrl = CtrlAgente(cfg, AgenteQ.carregar(args.agente))
    m = executar(cfg, dem, ctrl, semente=1000, escala=args.escala, gui=True,
                 atraso_gui_ms=args.atraso)
    print(f"{args.cenario} / {ctrl.nome}: espera {m['espera_media_s']:.1f}s "
          f"fila {m['fila_media_veic']:.1f} concluídos {m['concluidos']} pendentes {m['pendentes']}")


def cmd_treinar(args):
    cfg, _ = carregar_config(args.config)
    rng = np.random.default_rng(args.semente)
    agente = AgenteQ.carregar(args.inicial) if args.inicial else AgenteQ(semente=args.semente)
    n = len(cfg.fases)
    for ep in range(args.episodios):
        eps = max(0.05, args.epsilon_inicial * (1 - ep / (0.7 * args.episodios)))
        dem = list(rng.uniform(100, 600, size=n))
        ctrl = CtrlAgente(cfg, agente, treino=True, epsilon=eps)
        m = executar(cfg, dem, ctrl, semente=int(rng.integers(1_000_000)), escala=args.escala,
                     duracao=1800, limite=2700)
        print(f"episódio {ep + 1}/{args.episodios} ε={eps:.2f} espera {m['espera_media_s']:.1f}s "
              f"estados={len(agente.q)}")
    agente.salvar(args.saida, n)
    print(f"Agente treinado no SUMO salvo em {args.saida}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("preparar"); p.add_argument("--config", default="config.json"); p.set_defaults(func=cmd_preparar)
    c = sub.add_parser("comparar")
    c.add_argument("--config", default="config.json"); c.add_argument("--agente", default="agente_q.json")
    c.add_argument("--repeticoes", type=int, default=5); c.add_argument("--gui", action="store_true", help=argparse.SUPPRESS)
    c.add_argument("--csv", default="resultados_sumo.csv",
                   help="nome do CSV de saída em sumo/ (use nomes diferentes para não sobrescrever)")
    c.add_argument("--cenarios", nargs="+", choices=["baixa", "media", "alta", "desbalanceada"],
                   help="roda só estes cenários (padrão: todos)")
    c.add_argument("--escala", type=float, default=1.0,
                   help="multiplica a demanda (ex.: 0.7 se a rede saturar com a demanda original)")
    c.set_defaults(func=cmd_comparar)
    v = sub.add_parser("visualizar", help="uma simulação no sumo-gui, em velocidade assistível")
    v.add_argument("--config", default="config.json"); v.add_argument("--agente", default="agente_q.json")
    v.add_argument("--cenario", choices=["baixa", "media", "alta", "desbalanceada"], default="media")
    v.add_argument("--metodo", choices=["fixo_30s", "webster", "agente_q"], default="agente_q")
    v.add_argument("--atraso", type=int, default=50, help="ms por passo de simulação (0 = o mais rápido)")
    v.add_argument("--escala", type=float, default=1.0)
    v.set_defaults(func=cmd_visualizar)
    t = sub.add_parser("treinar")
    t.add_argument("--config", default="config.json"); t.add_argument("--saida", default="agente_sumo.json")
    t.add_argument("--inicial", default=None, help="agente para continuar o treino (ex.: agente_q.json)")
    t.add_argument("--episodios", type=int, default=200); t.add_argument("--semente", type=int, default=0)
    t.add_argument("--escala", type=float, default=1.0)
    t.add_argument("--epsilon-inicial", type=float, default=1.0, dest="epsilon_inicial")
    t.set_defaults(func=cmd_treinar)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
