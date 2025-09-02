# logic.py
# Lógica de generación de datos y tabla de frecuencias
from __future__ import annotations
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


MAX_N = 1_000_000


@dataclass
class FrequencyRow:
    interval: str
    count: int
    rel_freq: float
    cum_count: int
    cum_rel_freq: float


def _rng(seed: int | None = None) -> np.random.Generator:
    """Crea un RNG de NumPy, usando 'random' para seed si no se provee."""
    if seed is None:
        seed = random.randint(0, 2**32 - 1)
    return np.random.default_rng(seed)


def generate_sample(
    dist: str,
    params: Dict[str, float],
    size: int,
    seed: int | None = None,
) -> np.ndarray:
    """
    Genera una muestra según la distribución indicada.
    dist: 'uniforme' | 'exponencial' | 'normal'
    params:
        - uniforme: {'a': float, 'b': float}
        - exponencial: {'lam': float}   # lambda > 0
        - normal: {'mu': float, 'sigma': float}
    size: 1..1_000_000
    Retorna: np.ndarray redondeado a 4 decimales (dtype=float64).
    """
    if not (1 <= size <= MAX_N):
        raise ValueError(f"El tamaño de la muestra debe estar entre 1 y {MAX_N}.")

    g = _rng(seed)

    dist = dist.strip().lower()
    if dist == "uniforme":
        a = float(params.get("a", 0.0))
        b = float(params.get("b", 1.0))
        if not (a < b):
            raise ValueError("Para Uniforme se requiere a < b.")
        data = g.uniform(a, b, size=size)

    elif dist == "exponencial":
        lam = float(params.get("lam", 1.0))
        if lam <= 0:
            raise ValueError("Para Exponencial se requiere lambda > 0.")
        # NumPy usa 'scale' = 1/λ
        data = g.exponential(scale=1.0 / lam, size=size)

    elif dist == "normal":
        mu = float(params.get("mu", 0.0))
        sigma = float(params.get("sigma", 1.0))
        if sigma <= 0:
            raise ValueError("Para Normal se requiere sigma > 0.")
        data = g.normal(loc=mu, scale=sigma, size=size)

    else:
        raise ValueError("Distribución no reconocida. Use: uniforme, exponencial o normal.")

    # Redondear a 4 decimales
    data = np.round(data.astype(np.float64), 4)
    return data


def compute_histogram_table(sample: np.ndarray, bins: int) -> Tuple[np.ndarray, np.ndarray, List[FrequencyRow]]:
    """
    Calcula la tabla de frecuencias usando np.histogram.
    Retorna: (counts, edges, rows)
    - counts: frecuencias absolutas por intervalo (len=bins)
    - edges: límites de intervalos (len=bins+1)
    - rows: lista de FrequencyRow con intervalos [li, ls) (último incluye el extremo derecho)
    """
    if bins not in (5, 10, 15, 20, 25):
        raise ValueError("La cantidad de intervalos debe ser 5, 10, 15, 20 o 25.")

    counts, edges = np.histogram(sample, bins=bins)
    n = len(sample)
    rel = counts / n
    cum_counts = np.cumsum(counts)
    cum_rel = np.cumsum(rel)

    rows: List[FrequencyRow] = []
    for i in range(bins):
        left = edges[i]
        right = edges[i + 1]
        # Convenio: [li, ls) para todos, salvo el último que es [li, ls]
        bracket_right = "]" if i == bins - 1 else ")"
        interval_str = f"[{left:.4f}, {right:.4f}{bracket_right}"
        rows.append(
            FrequencyRow(
                interval=interval_str,
                count=int(counts[i]),
                rel_freq=float(rel[i]),
                cum_count=int(cum_counts[i]),
                cum_rel_freq=float(cum_rel[i]),
            )
        )
    return counts, edges, rows
