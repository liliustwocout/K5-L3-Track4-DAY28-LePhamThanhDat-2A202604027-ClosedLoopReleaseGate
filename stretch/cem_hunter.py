"""ST2 · Săn kịch bản thất bại hiếm cho PercMLP_plus bằng Cross-Entropy Method (CEM) vs Monte Carlo đều."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

LAB = Path(__file__).resolve().parents[1]
if str(LAB) not in sys.path:
    sys.path.insert(0, str(LAB))

from lib import sim
from starter.scenarios import min_ttc


def evaluate_sample(v_init: float, gap_cut: float, extra_delay_s: float) -> dict:
    """Chạy 1 lượt mô phỏng PercMLP_plus và trả về mức độ nguy hiểm (thất bại nếu va chạm hoặc min_ttc < 0.4 s)."""
    sc = {
        "v_init": float(v_init),
        "t_cut": 2.0,
        "gap_cut": float(gap_cut),
        "v_lead": 0.05,
        "gap_rear": 2.6,
    }
    ep = sim.run_episode("PercMLP_plus", sc, follower_mode="reactive", extra_delay_s=float(extra_delay_s))
    ttc = min_ttc(ep["gaps_m"], ep["ego_speeds"], ep["lead_speeds"])
    failed = bool(ep["collided"]) or (ttc < 0.4)
    # Hàm mất mát càng nhỏ càng nguy hiểm: va chạm = -1.0, không va chạm = ttc (giây)
    severity = -1.0 if ep["collided"] else float(ttc)
    return {
        "v_init": float(v_init),
        "gap_cut": float(gap_cut),
        "extra_delay_s": float(extra_delay_s),
        "collided": bool(ep["collided"]),
        "min_ttc_s": float(ttc),
        "failed": failed,
        "severity": severity,
    }


def run_uniform_mc(bounds: np.ndarray, budget: int = 120, seed: int = 7) -> list[dict]:
    rng = np.random.default_rng(seed)
    samples = rng.uniform(bounds[:, 0], bounds[:, 1], size=(budget, 3))
    return [evaluate_sample(float(x[0]), float(x[1]), float(x[2])) for x in samples]


def run_cem(
    bounds: np.ndarray,
    budget: int = 120,
    n_iters: int = 4,
    elite_frac: float = 0.25,
    seed: int = 7,
) -> list[dict]:
    """Cross-Entropy Method (CEM) đúng ngân sách `budget` lượt gọi `sim.run_episode`."""
    rng = np.random.default_rng(seed)
    per_iter = budget // n_iters
    mean = np.mean(bounds, axis=1)
    std = (bounds[:, 1] - bounds[:, 0]) * 0.35

    history: list[dict] = []
    for it in range(n_iters):
        n_cur = per_iter if it < n_iters - 1 else (budget - len(history))
        raw = rng.normal(loc=mean, scale=std, size=(n_cur, 3))
        clipped = np.clip(raw, bounds[:, 0], bounds[:, 1])
        batch = [evaluate_sample(float(x[0]), float(x[1]), float(x[2])) for x in clipped]
        history.extend(batch)

        k_elite = max(3, int(round(n_cur * elite_frac)))
        order = np.argsort([r["severity"] for r in batch])
        elites = clipped[order[:k_elite]]
        mean = 0.7 * np.mean(elites, axis=0) + 0.3 * mean
        std = np.maximum(0.7 * np.std(elites, axis=0) + 0.3 * std, np.array([0.04, 0.06, 0.02]))
    return history


def summarize(name: str, records: list[dict]) -> dict:
    n_crash = sum(1 for r in records if r["collided"])
    n_fail = sum(1 for r in records if r["failed"])
    worst = min(records, key=lambda r: (r["severity"], r["min_ttc_s"]))
    return {
        "method": name,
        "budget": len(records),
        "collisions": n_crash,
        "failures_or_ttc_lt_0_4": n_fail,
        "min_ttc_s": worst["min_ttc_s"],
        "worst_params": (
            round(worst["v_init"], 3),
            round(worst["gap_cut"], 3),
            round(worst["extra_delay_s"], 3),
        ),
    }


def main() -> None:
    suites = [
        (
            "Dải chuẩn (extra_delay_s ∈ [0.00, 0.25] s)",
            np.array([[1.40, 2.10], [1.10, 2.80], [0.00, 0.25]]),
        ),
        (
            "Dải trễ mở rộng (extra_delay_s ∈ [0.40, 0.80] s)",
            np.array([[1.40, 2.10], [1.10, 2.80], [0.40, 0.80]]),
        ),
    ]

    for title, bounds in suites:
        mc = run_uniform_mc(bounds, budget=120, seed=28)
        cem = run_cem(bounds, budget=120, n_iters=4, elite_frac=0.25, seed=28)
        s_mc = summarize("Uniform MC (120)", mc)
        s_cem = summarize("CEM (4×30 = 120)", cem)
        print(f"\n=== {title} ===")
        for s in (s_mc, s_cem):
            print(
                f"{s['method']:18s} | crashes={s['collisions']:3d}/120 | "
                f"fail(crash|TTC<0.4)={s['failures_or_ttc_lt_0_4']:3d}/120 | "
                f"min_ttc={s['min_ttc_s']:.3f}s | worst(v, gap, delay)={s['worst_params']}"
            )


if __name__ == "__main__":
    main()
