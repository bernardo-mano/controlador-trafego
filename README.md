# Semáforo inteligente: visão computacional + IA

Lê vídeos ou imagens de um cruzamento, conta os veículos por abordagem e recomenda
o tempo de verde de cada fase.

## Como funciona

1. **Detecção e rastreamento:** YOLO (Ultralytics) + ByteTrack detectam carros, motos,
   ônibus e caminhões e dão um ID a cada veículo.
2. **Volume e fila por abordagem:** cada abordagem (norte, sul, leste, oeste) é uma
   zona (polígono) sobre a imagem.
   - *Volume* = veículos distintos que entraram na zona na janela de análise.
   - *Fila* = veículos presentes na zona (média na janela).
   - Veículos são ponderados em PCE (carro 1,0; moto 0,5; ônibus e caminhão 2,0).
3. **Definição dos tempos:** dois métodos, para comparação:
   - **Webster** (método clássico, linha de base): ciclo e verdes a partir dos fluxos.
   - **Agente Q-learning (IA):** treinado em um simulador de filas; escolhe o verde
     (10, 20, 30, 40 ou 50 s) conforme o nível de fila de cada fase.

## Instalação

```bash
pip install -r requirements.txt
```

## Passo a passo

```bash
# 1. Desenhar as zonas sobre o primeiro quadro do seu vídeo
python calibrar.py --fonte video.mp4 --config config.json --abordagens norte sul leste oeste

# 2. Ajustar em config.json: fases, número de faixas e tempos de amarelo/vermelho

# 3. Treinar o agente (já vem um agente_q.json treinado para o config.json de exemplo)
python main.py treinar --config config.json --saida agente_q.json

# 4. Comparar os métodos no simulador (tempo fixo x Webster x Agente Q)
python main.py comparar --config config.json --agente agente_q.json

# 5. Analisar vídeo real (gera saida/resultados.csv e, opcionalmente, vídeo anotado)
python main.py analisar --fonte video.mp4 --janela 60 --salvar-video

# Ou uma imagem / pasta de imagens
python main.py analisar --fonte pasta_de_imagens/
```

Se alterar as fases em `config.json` (ex.: 3 ou 4 fases), **retreine o agente**:
a tabela aprendida só vale para o número de fases com que foi treinada.

## Resultado do simulador (config de exemplo, 10 repetições)

rodar simulador

```bash
python sumo_experimento.py comparar --repeticoes 1 --gui
```

Atraso médio em segundos por veículo (menor é melhor):

| Cenário | Fixo 30 s | Webster | Agente Q |
|---|---|---|---|
| Baixo (200 vph/fase) | 17,3 | 10,0 | 7,6 |
| Médio (450 vph/fase) | 17,6 | 11,2 | 10,6 |
| Alto (650 vph/fase) | 21,6 | 21,1 | 22,3 |
| Desbalanceado | 22,7 | 9,9 | 14,2 |

O agente ganha em demanda baixa e média, empata com Webster em demanda alta e **perde
no cenário desbalanceado**. O Webster conhece a demanda de antemão no simulador, o
agente só enxerga filas. Para melhorar: mais episódios, discretização de fila mais fina,
ou trocar a tabela Q por uma rede neural (DQN).

## Limitações (importante para o relatório/TCC)

- **O teste com YOLO real não foi executado** no ambiente de desenvolvimento
  (sem rede para instalar o Ultralytics). A lógica de contagem, o controlador e o
  pipeline de vídeo/imagem foram testados com detecções sintéticas. Rode com um vídeo
  real e confira a contagem manualmente em um trecho curto.
- A precisão depende de câmera elevada, boa iluminação e zonas bem desenhadas.
  Oclusão e noite reduzem a detecção.
- O agente foi treinado em **simulação simplificada** (uma fila crítica por fase,
  chegadas de Poisson). Antes de uso em via real é preciso validação em simulador
  de tráfego (ex.: SUMO) e aprovação do órgão de trânsito.
- **Segurança:** o sistema apenas *recomenda* tempos. Mantenha limites de verde
  mínimo/máximo, tempos de pedestres, amarelo e todo-vermelho conforme as normas
  (CONTRAN/CET) e um modo de falha para tempo fixo.
- Em imagens estáticas não há fluxo, só fila: o fluxo é estimado a partir da fila
  e do parâmetro `--ciclo-ref` (aproximação).
- A fila é medida só dentro da zona desenhada; zonas curtas subestimam filas longas.

## Arquivos

| Arquivo | Função |
|---|---|
| `contador.py` | Detecção, rastreamento, volume e fila por zona |
| `controlador.py` | Webster, simulador de filas, agente Q-learning |
| `main.py` | Linha de comando: treinar, comparar, analisar |
| `calibrar.py` | Desenho interativo das zonas |
| `config.json` | Zonas, fases, faixas e parâmetros do semáforo |
| `agente_q.json` | Agente treinado (config de exemplo, 2 fases) |
