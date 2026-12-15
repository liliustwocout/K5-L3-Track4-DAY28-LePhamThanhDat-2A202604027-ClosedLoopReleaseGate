"""ST1 · So sánh khoảng tin cậy Wilson, Episode/Frame Bootstrap và Scene-Cluster Bootstrap."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

LAB = Path(__file__).resolve().parents[1]
if str(LAB) not in sys.path:
    sys.path.insert(0, str(LAB))

from lib import sim
from lib.io import load_pack
from starter.diagnosis import scene_cluster_bootstrap_ci, wilson_interval


def episode_bootstrap_ci(
    ep_success: np.ndarray,
    n_boot: int = 1000,
    seed: int = 13,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Bootstrap ngây thơ giả định từng lượt chạy độc lập (lấy mẫu lại 1-1 có hoàn lại)."""
    ep = np.asarray(ep_success, dtype=float).ravel()
    rng = np.random.default_rng(seed)
    n = len(ep)
    boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[b] = float(np.mean(ep[idx]))
    lo = float(np.percentile(boots, 100.0 * (alpha / 2.0)))
    hi = float(np.percentile(boots, 100.0 * (1.0 - alpha / 2.0)))
    return (lo, hi)


def main() -> None:
    pack = load_pack(LAB / "data" / "my_data")
    S = pack.scenarios
    sc_list = [
        {
            "v_init": float(S["v_init"][i]),
            "t_cut": float(S["t_cut"][i]),
            "gap_cut": float(S["gap_cut"][i]),
            "v_lead": float(S["v_lead"][i]),
            "gap_rear": float(S["gap_rear"][i]),
        }
        for i in range(len(S["v_init"]))
    ]
    cids = S["cluster_id"]

    configs = {
        "v1 (SafeRule + det-v1)": (
            "SafeRule",
            S["v1_delay"],
            S["v1_missed"],
        ),
        "v2_monolith (PercMLP + det-v2)": (
            "PercMLP",
            S["v2_delay"],
            S["v2_missed"],
        ),
        "v2_dagger_only (PercMLP_plus + det-v2)": (
            "PercMLP_plus",
            S["v2_delay"],
            S["v2_missed"],
        ),
        "v2_staged_patch (PercMLP_plus + patched)": (
            "PercMLP_plus",
            S["v2_patched_delay"],
            S["v2_patched_missed"],
        ),
    }

    print(f"MSHV={pack.meta.get('mshv')} | N={len(sc_list)} episodes | C={len(np.unique(cids))} scene clusters (4 ep/cluster)\n")
    print(f"{'Cấu hình':42s} | {'Mean':>6s} | {'Wilson 95% (w)':>19s} | {'Ep-Boot 95% (w)':>19s} | {'Cluster-Boot 95% (w)':>22s} | {'Ratio':>6s}")
    print("-" * 126)

    for label, (planner, delays, missed) in configs.items():
        passes = np.array([
            sim.run_episode(
                planner,
                sc_list[i],
                det_detect_delay_s=float(delays[i]),
                det_missed=bool(missed[i]),
            )["success"]
            for i in range(len(sc_list))
        ], dtype=float)
        mean_p = float(np.mean(passes))
        w_lo, w_hi = wilson_interval(int(np.sum(passes)), len(passes))
        e_lo, e_hi = episode_bootstrap_ci(passes, n_boot=1000, seed=13)
        c_lo, c_hi = scene_cluster_bootstrap_ci(passes, cids, n_boot=1000, seed=13)
        w_wid = w_hi - w_lo
        e_wid = e_hi - e_lo
        c_wid = c_hi - c_lo
        ratio = c_wid / e_wid if e_wid > 1e-9 else float("nan")
        print(
            f"{label:42s} | {mean_p:6.3f} | "
            f"[{w_lo:.3f},{w_hi:.3f}] ({w_wid:.3f}) | "
            f"[{e_lo:.3f},{e_hi:.3f}] ({e_wid:.3f}) | "
            f"[{c_lo:.3f},{c_hi:.3f}] ({c_wid:.3f}) | {ratio:6.2f}x"
        )

    # Minh họa bổ sung với dữ liệu tương quan mạnh trong cụm (từ test CP4: 7 cụm đạt 4/4, 3 cụm trượt 0/4)
    corr_ep = np.array([1.0] * 28 + [0.0] * 12)
    corr_cids = np.repeat(np.arange(10), 4)
    w_lo, w_hi = wilson_interval(28, 40)
    e_lo, e_hi = episode_bootstrap_ci(corr_ep, n_boot=1000, seed=42)
    c_lo, c_hi = scene_cluster_bootstrap_ci(corr_ep, corr_cids, n_boot=1000, seed=42)
    print(
        f"\n{'Correlated-Cluster Demo (10 cụm, p=0.70)':42s} | {0.700:6.3f} | "
        f"[{w_lo:.3f},{w_hi:.3f}] ({w_hi - w_lo:.3f}) | "
        f"[{e_lo:.3f},{e_hi:.3f}] ({e_hi - e_lo:.3f}) | "
        f"[{c_lo:.3f},{c_hi:.3f}] ({c_hi - c_lo:.3f}) | {(c_hi - c_lo) / (e_hi - e_lo):6.2f}x"
    )


if __name__ == "__main__":
    main()
