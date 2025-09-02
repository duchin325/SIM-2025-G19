# viz.py
# Visualización: histograma con matplotlib y tabla de frecuencias en texto
from __future__ import annotations
from typing import List, Tuple

import numpy as np
import matplotlib.pyplot as plt

from logic import FrequencyRow


def create_hist_figure(sample: np.ndarray, bins: int) -> plt.Figure:
    """
    Crea y retorna una Figure de matplotlib con el histograma.
    - Ejes con etiquetas
    - Límites de intervalos como ticks
    - Frecuencias anotadas sobre cada barra
    """
    counts, edges = np.histogram(sample, bins=bins)

    fig, ax = plt.subplots(figsize=(8.5, 5.5), dpi=100)

    widths = edges[1:] - edges[:-1]
    ax.bar(edges[:-1], counts, width=widths, align="edge", edgecolor="black")

    # Etiquetas y título
    ax.set_xlabel("Valor (límites de intervalo)")
    ax.set_ylabel("Frecuencia")
    ax.set_title(f"Histograma (n={len(sample)}, bins={bins})")

    # Ticks en cada límite de intervalo
    ax.set_xticks(edges)
    ax.tick_params(axis="x", labelrotation=45)

    # Anotar frecuencias sobre cada barra
    for left, width, c in zip(edges[:-1], widths, counts):
        if c > 0:
            ax.text(left + width / 2, c, str(int(c)), ha="center", va="bottom", fontsize=8)

    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


def frequency_table_to_text(rows: List[FrequencyRow]) -> str:
    """
    Devuelve una tabla de frecuencias en texto monoespaciado y alineado.
    Columnas: Intervalo | Frec Abs | Frec Rel | Frec Acum | Frec Acum Rel
    """
    # Calcular anchos
    interval_w = max(18, max(len(r.interval) for r in rows) if rows else 18)
    count_w = 9
    rel_w = 12
    cum_w = 11
    cumrel_w = 15

    hdr = (
        f"{'Intervalo'.ljust(interval_w)} "
        f"{'Frec Abs'.rjust(count_w)} "
        f"{'Frec Rel'.rjust(rel_w)} "
        f"{'Frec Acum'.rjust(cum_w)} "
        f"{'Frec Acum Rel'.rjust(cumrel_w)}"
    )

    sep = "-" * (interval_w + 1 + count_w + 1 + rel_w + 1 + cum_w + 1 + cumrel_w)

    lines = [hdr, sep]
    for r in rows:
        line = (
            f"{r.interval.ljust(interval_w)} "
            f"{str(r.count).rjust(count_w)} "
            f"{format(r.rel_freq, '.6f').rjust(rel_w)} "
            f"{str(r.cum_count).rjust(cum_w)} "
            f"{format(r.cum_rel_freq, '.6f').rjust(cumrel_w)}"
        )
        lines.append(line)
    return "\n".join(lines)
