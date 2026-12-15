"""CP5 · Cổng phát hành tự động 6 quy tắc, kiểm định suy giảm độ trễ và thiết kế lá chắn an toàn."""
from __future__ import annotations

import numpy as np


def stress_degradation_drop(success_0ms: float, success_200ms: float) -> float:
    """Tính mức suy giảm tỷ lệ thành công khi tăng thêm 200 ms độ trễ toàn chuỗi.

    Giá trị DƯƠNG nghĩa là hệ thống bị tụt hiệu năng dưới áp lực độ trễ (ví dụ 0.90 -> 0.58 => drop = +0.32).
    """
    return float(success_0ms) - float(success_200ms)


def evaluate_release_gate(evidence: dict, thresholds: dict) -> dict:
    """Chấm một gói ứng viên qua cổng phát hành 6 quy tắc đã chốt trước khi đo.

    Các trường trong `evidence`:
        - `manifest_valid`          (bool)
        - `replay_within_tol`       (bool)
        - `frame_drop_rate`         (float)
        - `min_slice_delta`         (float, ví dụ -0.07 nghĩa là có lát cắt tụt 7 điểm %)
        - `closed_loop_wilson_low`  (float, cận dưới 95 % Wilson của tỷ lệ thành công vòng kín)
        - `reactive_grid_crash_rate`(float, tỷ lệ ô va chạm trên lưới kịch bản với tác nhân phản ứng)
        - `stress_200ms_success`    (float, tỷ lệ thành công vòng kín khi cộng thêm 200 ms độ trễ)

    Sáu quy tắc cần kiểm tra (theo đúng tên khoá):
        - `R1_replay_reproducible`: `manifest_valid and replay_within_tol`
        - `R2_realtime_latency`   : `frame_drop_rate <= thresholds["max_frame_drop_rate"]`
        - `R3_slice_non_regression`: `min_slice_delta >= -thresholds["max_slice_regression"]`
        - `R4_closed_loop_wilson` : `closed_loop_wilson_low >= thresholds["min_wilson_low"]`
        - `R5_scenario_grid_safety`: `reactive_grid_crash_rate <= thresholds["max_grid_crash_rate"]`
        - `R6_latency_robustness` : `stress_200ms_success >= thresholds["min_stress_200ms_success"]`

    Quy tắc ra quyết định `decision`:
        1. `"ROLLBACK"` (chặn khẩn cấp) nếu suy giảm nghiêm trọng:
           `min_slice_delta < thresholds["rollback_slice_delta"]` HOẶC
           `reactive_grid_crash_rate > thresholds["rollback_crash_rate"]`.
        2. `"PROMOTE"` nếu không rơi vào ROLLBACK và **cả 6 quy tắc đều True**.
        3. `"HOLD"` trong các trường hợp còn lại (giữ lại để bổ sung dữ liệu / chạy bóng).

    Trả về `{"passed_all": bool, "rules": dict[str, bool], "failed_rules": list[str], "decision": str}`.
    """
    rules = {
        "R1_replay_reproducible": bool(evidence["manifest_valid"]) and bool(evidence["replay_within_tol"]),
        "R2_realtime_latency": float(evidence["frame_drop_rate"]) <= float(thresholds["max_frame_drop_rate"]),
        "R3_slice_non_regression": float(evidence["min_slice_delta"]) >= -float(thresholds["max_slice_regression"]),
        "R4_closed_loop_wilson": float(evidence["closed_loop_wilson_low"]) >= float(thresholds["min_wilson_low"]),
        "R5_scenario_grid_safety": float(evidence["reactive_grid_crash_rate"]) <= float(thresholds["max_grid_crash_rate"]),
        "R6_latency_robustness": float(evidence["stress_200ms_success"]) >= float(thresholds["min_stress_200ms_success"]),
    }
    failed_rules = [k for k, ok in rules.items() if not ok]
    passed_all = len(failed_rules) == 0
    if (
        float(evidence["min_slice_delta"]) < float(thresholds["rollback_slice_delta"])
        or float(evidence["reactive_grid_crash_rate"]) > float(thresholds["rollback_crash_rate"])
    ):
        decision = "ROLLBACK"
    elif passed_all:
        decision = "PROMOTE"
    else:
        decision = "HOLD"
    return {
        "passed_all": passed_all,
        "rules": rules,
        "failed_rules": failed_rules,
        "decision": decision,
    }


def choose_release_plan(candidate_reports: dict[str, dict]) -> dict:
    """Chọn phương án phát hành từ bảng kết quả cổng của các ứng viên.

    Mỗi mục `candidate_reports[name]` có dạng:
        `{"gate": <kết quả từ evaluate_release_gate>, "closed_loop_wilson_low": float}`.

    Quy tắc:
        - Nhóm đạt cổng (`promoted`): các ứng viên có `gate["decision"] == "PROMOTE"`.
        - Nếu có ít nhất 1 ứng viên đạt cổng: chọn ứng viên có `closed_loop_wilson_low` cao nhất
          (nếu bằng nhau trong 1e-12 thì ưu tiên theo thứ tự chữ cái tên ứng viên), đặt `action = "PROMOTE"`.
        - Nếu KHÔNG có ứng viên nào đạt cổng: giữ nguyên bản đang chạy `selected_candidate = "keep_v1"`,
          đặt `action = "HOLD_ALL"`.

    Trả về dict:
        `{"selected_candidate": str, "action": str, "promoted_candidates": list[str], "blocked_candidates": list[str]}`.
    """
    promoted = sorted(k for k, v in candidate_reports.items() if v["gate"]["decision"] == "PROMOTE")
    blocked = sorted(k for k, v in candidate_reports.items() if v["gate"]["decision"] != "PROMOTE")
    if promoted:
        max_lo = max(float(candidate_reports[k]["closed_loop_wilson_low"]) for k in promoted)
        selected = min(
            k for k in promoted
            if abs(float(candidate_reports[k]["closed_loop_wilson_low"]) - max_lo) <= 1e-12
        )
        action = "PROMOTE"
    else:
        selected = "keep_v1"
        action = "HOLD_ALL"
    return {
        "selected_candidate": selected,
        "action": action,
        "promoted_candidates": promoted,
        "blocked_candidates": blocked,
    }


def tune_safety_shield(tuning_scenarios: list[dict], run_episode_fn) -> dict:
    """Tinh chỉnh tham số lá chắn an toàn vòng kín `(shield_ttc_s, shield_brake)` bọc quanh `PercMLP` trên tập tuning.

    Mục tiêu thực chiến: `PercMLP` bị trần phanh yếu nên va chạm ở các ca cắt ngang sát.
    Thay vì bỏ hẳn `PercMLP`, hãy chọn cặp `(shield_ttc_s, shield_brake)` trên tập `tuning_scenarios`
    sao cho khi chạy `run_episode_fn("PercMLP", sc, follower_mode="reactive", shield_ttc_s=ttc, shield_brake=brk)`:
        1. Tỷ lệ va chạm (`collision_rate`) thấp nhất (lý tưởng = `0.0`).
        2. Trong các cặp đạt `collision_rate` nhỏ nhất, tối đa hoá điểm trung bình (`mean_score`, trong đó
           mỗi lượt không va chạm tính `progress * (0.8 ** near_misses) * (0.9 ** hard_brakes)` và va chạm = `0.0`)
           để tránh đặt `shield_ttc_s` quá lớn làm robot phanh gắt liên tục!

    Gợi ý không gian tìm kiếm: `shield_ttc_s` trong `[0.8, 1.1, 1.4, 1.8, 2.4]`, `shield_brake` trong `[1.6, 2.0, 2.3]`.
    Quy tắc hoà: nếu hai cặp có cùng `collision_rate` và cùng `mean_score` (chênh không quá `1e-9`), giữ cặp xuất hiện
    TRƯỚC khi duyệt lưới (vòng ngoài `shield_ttc_s` tăng dần, vòng trong `shield_brake` tăng dần).

    Sự thật về mô phỏng (đọc từ `lib/sim.py`, `run_episode`), để bạn không phải đoán:
        - Lá chắn chỉ chạy khi bộ nhận thức đang thấy vật cản; TTC cảm nhận = `obs_gap / (v_ego - obs_v_lead)`.
          Khi TTC cảm nhận `< shield_ttc_s`, lệnh gia tốc bị ép `min(lệnh, -shield_brake)` (m/s²).
        - Lệnh còn đi qua hàng đợi độ trễ (mặc định cơ sở 0,10 s) trước khi robot thực thi.
        - Một lượt bị tính 1 lần `hard_brake` mỗi khi gia tốc thực thi xuống dưới `-1.95` m/s² (chuỗi bước liên tục
          chỉ tính 1 lần); do đó `shield_brake` = 1.6 không bao giờ gây `hard_brake`, còn 2.0 và 2.3 thì có.
        - Một lượt bị tính 1 lần `near_miss` khi tốc độ áp sát `> 0` và `khoảng hở thật / tốc độ áp sát < 0.75` s.
        - Tham số `shield_brake` mặc định của `run_episode` là `2.2`, không nằm trong lưới `[1.6, 2.0, 2.3]`.
        - Mỗi lượt chạy dài 220 bước (11,0 s, dt = 0,05 s); đích `x_goal = 12.5` m; `success` cần `progress >= 0.78`.
    Trả về dict:
        `{"shield_ttc_s": float, "shield_brake": float, "tuning_collision_rate": float, "tuning_mean_score": float}`.
    """
    ttc_grid = (0.8, 1.1, 1.4, 1.8, 2.4)
    brake_grid = (1.6, 2.0, 2.3)
    best: dict | None = None
    n_sc = len(tuning_scenarios)
    for ttc in ttc_grid:
        for brk in brake_grid:
            crashes = 0
            scores: list[float] = []
            for sc in tuning_scenarios:
                ep = run_episode_fn(
                    "PercMLP",
                    sc,
                    follower_mode="reactive",
                    shield_ttc_s=ttc,
                    shield_brake=brk,
                )
                if bool(ep.get("collided", False)):
                    crashes += 1
                    scores.append(0.0)
                else:
                    s = (
                        float(ep.get("progress", 0.0))
                        * (0.8 ** int(ep.get("near_misses", 0)))
                        * (0.9 ** int(ep.get("hard_brakes", 0)))
                    )
                    scores.append(s)
            cr = float(crashes / n_sc) if n_sc else 0.0
            ms = float(np.mean(scores)) if scores else 0.0
            cand = {
                "shield_ttc_s": float(ttc),
                "shield_brake": float(brk),
                "tuning_collision_rate": cr,
                "tuning_mean_score": ms,
            }
            if best is None:
                best = cand
            elif cr < best["tuning_collision_rate"] - 1e-9 or (
                abs(cr - best["tuning_collision_rate"]) <= 1e-9
                and ms > best["tuning_mean_score"] + 1e-9
            ):
                best = cand
    assert best is not None
    return best


def safe_policy_action(obs: dict) -> float:
    """[THỬ THÁCH MỞ · CHẤM BẰNG GÓI RELEASE CUỐI BUỔI] Tự thiết kế hàm điều khiển vòng kín an toàn cho robot.

    Bối cảnh thực chiến (không cho sẵn công thức hay tham số cứng):
        Cuối buổi, giảng viên sẽ phát hành gói kịch bản ẩn (`t4d28-final-eval-pack.zip`) trên GitHub Releases
        chứa các tình huống thực tế khắc nghiệt ngoài phân phối mẫu: mặt đường ướt giảm hiệu lực phanh, độ trễ
        tín hiệu cao & dao động, nhiễu đo khoảng cách, rớt khung cảm biến, người đi bộ dừng đột ngột giữa đường,
        và hành lang dài yêu cầu giữ đúng tốc độ tiến độ (không được đi bò rùa để né va chạm!).

    Đầu vào `obs` (dict tại mỗi bước 0,05 s):
        - `v_ego`        : float, vận tốc hiện tại của robot (m/s)
        - `v_cruise`     : float, vận tốc hành trình mục tiêu (m/s)
        - `obs_gap`      : float | None, khoảng hở đo được tới vật cản phía trước (m), `None` nếu đường trống
        - `obs_v_lead`   : float | None, vận tốc ước lượng của vật cản phía trước (m/s)
        - `obs_age_s`    : float, tuổi của khung cảm biến gần nhất (s; > 0 nếu vừa bị rớt khung)
        - `est_delay_s`  : float, độ trễ hệ thống ước lượng (s)
        - `road_wet`     : bool, True nếu mặt đường đang ướt (hiệu lực phanh thực tế bị giảm)
        - `base_perc_cmd`: float, lệnh gia tốc mà `PercMLP` đề xuất

    Đầu ra:
        - `a_cmd` (float) trong đoạn `[-2.4, +1.0]` m/s² (giá trị ngoài đoạn bị cắt về đoạn này).

    Sự thật về mô phỏng (đọc từ `lib/sim.py`, `run_custom_policy_episode`; không phải lời giải):
        - Lệnh đi qua hàng đợi độ trễ `est_delay_s` rồi mới thực thi; lệnh phanh (âm) bị nhân với `brake_eff`
          của kịch bản (mặc định `1.0`; nhỏ hơn 1 nghĩa là phanh thực tế yếu đi, `road_wet` chỉ là cờ báo cho bạn).
        - `hard_brake` được tính 1 lần mỗi khi gia tốc THỰC THI (sau nhân `brake_eff`) xuống dưới `-1.95` m/s².
        - `near_miss` được tính 1 lần mỗi khi tốc độ áp sát `> 0` và `khoảng hở thật / tốc độ áp sát < 0.70` s.
        - Mỗi lượt dài 220 bước (11,0 s, dt = 0,05 s); `x_goal` mặc định 12.5 m; `success` cần `progress >= 0.80`.

    Tiêu chí chấm phân bậc liên tục trên gói Release cuối buổi:
        Không va chạm + hoàn thành tiến độ lộ trình + hạn chế suýt va (`near_miss`) và phanh giật (`hard_brake`).
    """
    v_ego = float(obs["v_ego"])
    v_cruise = float(obs["v_cruise"])
    obs_gap = obs.get("obs_gap")
    obs_v_lead = obs.get("obs_v_lead")
    obs_age = float(obs.get("obs_age_s", 0.0))
    delay_s = float(obs.get("est_delay_s", 0.10))
    road_wet = bool(obs.get("road_wet", False))

    if obs_gap is None:
        return float(np.clip(2.0 * (v_cruise - v_ego), -1.8, 1.0))

    gap = float(obs_gap)
    v_lead = max(0.0, float(obs_v_lead) if obs_v_lead is not None else 0.0)
    # Khi khung bị rớt (obs_age > 0), người đi bộ có thể đã giảm tốc đột ngột hoặc gap thực nhỏ hơn
    v_lead_eff = v_lead * max(0.0, 1.0 - 1.5 * obs_age)
    v_close = max(0.0, v_ego - v_lead_eff)

    # Bù độ trễ điều khiển + tuổi khung cảm biến + biên an toàn cho nhiễu đo
    lookahead_s = delay_s + 0.05 + obs_age
    gap_pred = gap - v_close * lookahead_s - 0.5 * v_lead * obs_age

    b_eff = 0.55 if road_wet else 1.0
    s_min = 0.55 if road_wet else 0.28
    th = 0.90 + 0.6 * delay_s + (0.25 if road_wet else 0.0)
    s_star = 0.85 + s_min + v_ego * th + 0.30 * v_close

    # Gia tốc tự do bám v_cruise
    a_free = 1.6 * (v_cruise - v_ego)
    # Gia tốc hãm động học (theo lực phanh hiệu dụng)
    a_kin = -(v_close * v_close) / (2.0 * max(gap_pred - s_min, 0.08))
    # Điều khiển bám khoảng cách mượt kiểu PD
    a_pd = 0.65 * (gap_pred - s_star) - 1.10 * v_close

    # Chọn lệnh an toàn nhưng vẫn giữ tiến độ
    a_phys = min(a_free, a_pd)
    if v_close > 0.05:
        ttc_pred = gap_pred / v_close
        if ttc_pred < (1.15 + delay_s + (0.30 if road_wet else 0.0)) or gap_pred < s_star:
            a_phys = min(a_phys, a_kin - 0.20)

    # Bù suy giảm lực phanh trên mặt đường ướt
    a_cmd = (a_phys / b_eff) if (a_phys < 0.0 and road_wet) else a_phys

    # Giữ nhẹ trên ngưỡng hard_brake (-1.95) trừ khi thực sự khẩn cấp để tránh phạt phanh giật
    req_decel = (v_close * v_close) / (2.0 * max(gap_pred - 0.15, 0.05))
    emergency = gap_pred <= 0.35 or req_decel > 1.92 or (v_close > 0.2 and gap_pred / v_close < 0.55)
    if not emergency and not road_wet:
        a_cmd = max(a_cmd, -1.92)

    return float(np.clip(a_cmd, -2.4, 1.0))
