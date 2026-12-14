import sys
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

CASOS_REALES = 18          
COB, RET, Y = "cobertura-inicial", "retraso-respuesta", "casos-totales"
OUT = Path("resultados")
rng = np.random.default_rng(216)

def cargar(ruta):
    df = pd.read_csv(ruta, skiprows=6)
    faltan = {"[run number]", "[step]", COB, RET, Y} - set(df.columns)
    if faltan:
        sys.exit(f"Faltan columnas {faltan}. Columnas del CSV: {list(df.columns)}")
    # una fila por corrida: el último paso
    return df.sort_values("[step]").groupby("[run number]").tail(1)

def ic_mediana(x, n=5000):
    boot = np.median(rng.choice(x, size=(n, len(x))), axis=1)
    return np.percentile(boot, [2.5, 97.5])

def resumen(df):
    filas = []
    for (c, r), g in df.groupby([COB, RET]):
        x = g[Y].to_numpy()
        p5, p95 = np.percentile(x, [5, 95])
        lo, hi = ic_mediana(x)
        filas.append(dict(cobertura=c, respuesta=r, corridas=len(x),
                          mediana=np.median(x), p5=p5, p95=p95,
                          ic95_mediana_inf=lo, ic95_mediana_sup=hi,
                          percentil_de_18=100 * np.mean(x <= CASOS_REALES),
                          contiene_18=p5 <= CASOS_REALES <= p95))
    return pd.DataFrame(filas)

def hipotesis(df, factor, fijo):
    """Kruskal-Wallis por nivel de 'fijo' y Mann-Whitney por pares (corrección de Holm)."""
    kw, mw = [], []
    for nivel, g in df.groupby(fijo):
        grupos = {k: v[Y].to_numpy() for k, v in g.groupby(factor)}
        if len(grupos) < 2:
            continue
        h, p = stats.kruskal(*grupos.values())
        kw.append(dict(factor=factor, fijo=fijo, nivel=nivel, H=h, p=p))
        pares = []
        for a, b in combinations(grupos, 2):
            u, p2 = stats.mannwhitneyu(grupos[a], grupos[b])
            pares.append(dict(factor=factor, fijo=fijo, nivel=nivel, a=a, b=b, p=p2,
                              dif_medianas=np.median(grupos[b]) - np.median(grupos[a]),
                              # probabilidad de que una corrida de 'a' tenga más casos que una de 'b'
                              prob_a_mayor_b=u / (len(grupos[a]) * len(grupos[b]))))
        acumulado = 0
        for i, fila in enumerate(sorted(pares, key=lambda f: f["p"])):
            acumulado = max(acumulado, min(1, fila["p"] * (len(pares) - i)))
            fila["p_holm"] = acumulado
        mw += pares
    return kw, mw

def cajas(df, x, serie, nombre):
    niveles = sorted(df[serie].unique())
    fig, ejes = plt.subplots(1, len(niveles), figsize=(4.5 * len(niveles), 4.5), sharey=True, squeeze=False)
    for ax, n in zip(ejes[0], niveles):
        g = df[df[serie] == n]
        claves = sorted(g[x].unique())
        ax.boxplot([g[g[x] == k][Y] for k in claves])
        ax.set_xticks(range(1, len(claves) + 1), [str(k) for k in claves])
        ax.axhline(CASOS_REALES, color="red", ls="--", label="18 casos reales")
        ax.set_title(f"{serie} = {n}")
        ax.set_xlabel(x)
    ejes[0][0].set_ylabel("casos totales")
    ejes[0][0].legend()
    fig.tight_layout()
    fig.savefig(OUT / nombre, dpi=200)
    plt.close(fig)

if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    OUT.mkdir(exist_ok=True)
    df = cargar(sys.argv[1])
    r = resumen(df)
    r.to_csv(OUT / "resumen.csv", index=False)
    kw1, mw1 = hipotesis(df, COB, RET)
    kw2, mw2 = hipotesis(df, RET, COB)
    pd.DataFrame(kw1 + kw2).to_csv(OUT / "kruskal.csv", index=False)
    pd.DataFrame(mw1 + mw2).to_csv(OUT / "mannwhitney.csv", index=False)
    cajas(df, COB, RET, "cajas_cobertura.png")
    cajas(df, RET, COB, "cajas_respuesta.png")
    print(r.round(2).to_string(index=False))