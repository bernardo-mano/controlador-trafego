"""Definição dos tempos de semáforo.

Dois métodos:
 1. Webster (método clássico, linha de base): calcula ciclo e verdes a partir dos fluxos.
 2. Agente Q-learning (IA): aprende, em um simulador de filas, qual duração de verde
    escolher em cada situação de fila. Em operação, recebe as filas medidas pela visão
    computacional e recomenda o verde da fase.

Modelo simplificado: cada fase é representada por sua abordagem crítica (a mais carregada),
com fluxo de saturação por faixa. Fases se alternam em ciclo fixo (ex.: NS -> LO -> NS ...).
"""
from __future__ import annotations

import json
from bisect import bisect_right
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ACOES_VERDE = (10, 20, 30, 40, 50)          # opções de verde (s) que o agente pode escolher
LIMITES_FILA = (2, 6, 12, 20, 30)           # discretização da fila (PCE por faixa)


@dataclass
class ConfigSinal:
    fases: dict                                  # {"NS": ["norte", "sul"], "LO": [...]}
    faixas: dict = field(default_factory=dict)   # {"norte": 2, ...} (padrão 1)
    amarelo: float = 3.0
    todo_vermelho: float = 2.0
    perdido_partida: float = 2.0                 # tempo perdido na partida (s)
    verde_min: float = 10.0
    verde_max: float = 60.0
    ciclo_min: float = 40.0
    ciclo_max: float = 120.0
    fluxo_saturacao_vph: float = 1800.0          # por faixa, em PCE/h

    @property
    def nomes_fases(self):
        return list(self.fases)

    def n_faixas(self, abordagem):
        return max(1, int(self.faixas.get(abordagem, 1)))

    @property
    def tempo_perdido_fase(self):
        return self.perdido_partida + self.todo_vermelho

    @classmethod
    def de_dict(cls, d: dict, fases: dict, faixas: dict):
        return cls(fases=fases, faixas=faixas, **d)


# ---------------------------------------------------------------------------- Webster
def _webster_y(cfg: ConfigSinal, y: list[float]) -> dict:
    """y[i] = razão de fluxo crítica da fase i (fluxo / saturação)."""
    n = len(y)
    perdido_total = n * cfg.tempo_perdido_fase
    Y = sum(y)
    if Y >= 0.95:                                    # saturado: usa o ciclo máximo
        ciclo = cfg.ciclo_max
    else:
        ciclo = (1.5 * perdido_total + 5.0) / (1.0 - Y)
        ciclo = min(max(ciclo, cfg.ciclo_min), cfg.ciclo_max)
    verde_efetivo_total = ciclo - perdido_total
    verdes = {}
    for nome, yi in zip(cfg.nomes_fases, y):
        parte = (yi / Y) if Y > 0 else 1.0 / n
        g_efetivo = verde_efetivo_total * parte
        # verde indicado = verde efetivo + tempo perdido - amarelo - todo vermelho
        g = g_efetivo + cfg.tempo_perdido_fase - cfg.amarelo - cfg.todo_vermelho
        verdes[nome] = float(min(max(g, cfg.verde_min), cfg.verde_max))
    ciclo_real = sum(verdes.values()) + n * (cfg.amarelo + cfg.todo_vermelho)
    return {"verdes": verdes, "ciclo": ciclo_real, "Y": Y}


def razao_critica(cfg: ConfigSinal, fluxos_abordagem: dict) -> list[float]:
    """Calcula y de cada fase a partir do fluxo (PCE/h) de cada abordagem."""
    ys = []
    for abordagens in cfg.fases.values():
        ys.append(max(fluxos_abordagem.get(a, 0.0) /
                      (cfg.fluxo_saturacao_vph * cfg.n_faixas(a)) for a in abordagens))
    return ys


def webster(cfg: ConfigSinal, fluxos_abordagem: dict) -> dict:
    return _webster_y(cfg, razao_critica(cfg, fluxos_abordagem))


# ---------------------------------------------------------------------------- simulador
def discretizar(valor: float) -> int:
    return bisect_right(LIMITES_FILA, valor)


class SimulacaoInterseccao:
    """Simulador de filas: chegadas de Poisson e descarga na saturação durante o verde."""

    def __init__(self, cfg: ConfigSinal, demandas_vph, semente: int = 0, duracao: float = 3600.0):
        self.cfg = cfg
        self.n = len(cfg.fases)
        self.lam = np.asarray(demandas_vph, dtype=float) / 3600.0
        self.s = cfg.fluxo_saturacao_vph / 3600.0
        self.rng = np.random.default_rng(semente)
        self.duracao = duracao
        self.reset()

    def reset(self):
        self.fila = np.zeros(self.n)
        self.t = 0.0
        self.fase = 0
        self.atraso_total = 0.0
        self.chegadas_total = 0
        return self.estado()

    def estado(self):
        return (self.fase, *[discretizar(q) for q in self.fila])

    def passo(self, verde: float):
        cfg = self.cfg
        dur = verde + cfg.amarelo + cfg.todo_vermelho
        q0 = self.fila.copy()
        chegadas = self.rng.poisson(self.lam * dur)
        q1 = q0 + chegadas
        verde_efetivo = max(0.0, verde + cfg.amarelo - cfg.perdido_partida)
        q1[self.fase] = max(0.0, q1[self.fase] - self.s * verde_efetivo)
        atraso = float(np.sum((q0 + q1) / 2.0) * dur)          # veículo·segundo
        self.fila = q1
        self.atraso_total += atraso
        self.chegadas_total += int(chegadas.sum())
        self.t += dur
        self.fase = (self.fase + 1) % self.n
        return self.estado(), -atraso / 1000.0, self.t >= self.duracao


# ---------------------------------------------------------------------------- agente Q
class AgenteQ:
    def __init__(self, alpha: float = 0.1, gamma: float = 0.95, semente: int = 0):
        self.alpha, self.gamma = alpha, gamma
        self.q: dict[tuple, np.ndarray] = {}
        self.rng = np.random.default_rng(semente)

    def valores(self, estado):
        return self.q.setdefault(estado, np.zeros(len(ACOES_VERDE)))

    def escolher(self, estado, epsilon: float = 0.0) -> int:
        if self.rng.random() < epsilon:
            return int(self.rng.integers(len(ACOES_VERDE)))
        v = self.valores(estado)
        return int(self.rng.choice(np.flatnonzero(v == v.max())))   # desempate aleatório

    def atualizar(self, s, a, r, s2, fim):
        alvo = r if fim else r + self.gamma * self.valores(s2).max()
        v = self.valores(s)
        v[a] += self.alpha * (alvo - v[a])

    def salvar(self, caminho, n_fases: int):
        dados = {"n_fases": n_fases, "acoes": list(ACOES_VERDE),
                 "q": {",".join(map(str, k)): v.tolist() for k, v in self.q.items()}}
        Path(caminho).write_text(json.dumps(dados))

    @classmethod
    def carregar(cls, caminho):
        dados = json.loads(Path(caminho).read_text())
        ag = cls()
        ag.q = {tuple(int(x) for x in k.split(",")): np.array(v) for k, v in dados["q"].items()}
        ag.n_fases = dados["n_fases"]
        return ag


def treinar(cfg: ConfigSinal, episodios: int = 4000, semente: int = 0, verbose: bool = True):
    rng = np.random.default_rng(semente)
    agente = AgenteQ(semente=semente)
    n = len(cfg.fases)
    for ep in range(episodios):
        epsilon = max(0.05, 1.0 - ep / (0.7 * episodios))
        demandas = rng.uniform(80, 800, size=n)                  # veículos/h por fase crítica
        sim = SimulacaoInterseccao(cfg, demandas, semente=int(rng.integers(1_000_000_000)))
        s, fim = sim.reset(), False
        while not fim:
            a = agente.escolher(s, epsilon)
            s2, r, fim = sim.passo(ACOES_VERDE[a])
            agente.atualizar(s, a, r, s2, fim)
            s = s2
        if verbose and (ep + 1) % max(1, episodios // 10) == 0:
            print(f"  episódio {ep + 1}/{episodios}  ε={epsilon:.2f}  estados={len(agente.q)}")
    return agente


# ---------------------------------------------------------------------------- uso real
def estado_de_filas(cfg: ConfigSinal, filas_pce: dict, fase: int):
    """Converte filas medidas (PCE por abordagem) no estado discreto do agente."""
    niveis = []
    for abordagens in cfg.fases.values():
        q = max(filas_pce.get(a, 0.0) / cfg.n_faixas(a) for a in abordagens)
        niveis.append(discretizar(q))
    return (fase, *niveis)


def plano_agente(cfg: ConfigSinal, agente: AgenteQ, filas_pce: dict) -> dict:
    """Verde recomendado para cada fase, dado o estado atual de filas."""
    verdes = {}
    for i, nome in enumerate(cfg.nomes_fases):
        estado = estado_de_filas(cfg, filas_pce, i)
        if estado in agente.q:
            g = ACOES_VERDE[int(np.argmax(agente.q[estado]))]
        else:                                                    # estado nunca visto: cai no Webster
            g = None
        verdes[nome] = g
    if any(g is None for g in verdes.values()):
        fluxos = {a: filas_pce.get(a, 0.0) * 60.0 for a in filas_pce}
        w = webster(cfg, fluxos)["verdes"]
        verdes = {k: (w[k] if g is None else g) for k, g in verdes.items()}
    verdes = {k: float(min(max(g, cfg.verde_min), cfg.verde_max)) for k, g in verdes.items()}
    ciclo = sum(verdes.values()) + len(verdes) * (cfg.amarelo + cfg.todo_vermelho)
    return {"verdes": verdes, "ciclo": ciclo}


# ---------------------------------------------------------------------------- comparação
def comparar(cfg: ConfigSinal, agente: AgenteQ, cenarios: dict, repeticoes: int = 20):
    """Atraso médio por veículo (s) de tempo fixo, Webster e agente Q em cada cenário."""
    n = len(cfg.fases)
    resultado = {}
    for nome, demandas in cenarios.items():
        y = [d / cfg.fluxo_saturacao_vph for d in demandas]
        verdes_web = list(_webster_y(cfg, y)["verdes"].values())
        verdes_fixo = [30.0] * n
        atrasos = {"fixo_30s": [], "webster": [], "agente_q": []}
        for rep in range(repeticoes):
            for metodo in atrasos:
                sim = SimulacaoInterseccao(cfg, demandas, semente=1000 + rep)
                s, fim = sim.reset(), False
                while not fim:
                    if metodo == "fixo_30s":
                        g = verdes_fixo[sim.fase]
                    elif metodo == "webster":
                        g = verdes_web[sim.fase]
                    else:
                        g = ACOES_VERDE[int(np.argmax(agente.valores(s)))]
                    s, _, fim = sim.passo(g)
                atrasos[metodo].append(sim.atraso_total / max(sim.chegadas_total, 1))
        resultado[nome] = {m: float(np.mean(v)) for m, v in atrasos.items()}
    return resultado
