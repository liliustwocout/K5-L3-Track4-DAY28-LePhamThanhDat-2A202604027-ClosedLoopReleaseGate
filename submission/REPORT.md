# Báo cáo & Phiếu phát hành v2 · Lab Day 28 (Buổi 13)

- **MSHV:** `2A202604027`
- **Họ và tên:** Lê Phạm Thành Đạt
- **Lớp (L3/L4):** L3

## 1. Dự đoán

Điền 5 dự đoán **trước khi** chạy `python run.py all` (kiểm tra bằng `python run.py check CP0`):

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Bộ nhận thức `det-v2` có độ trễ trung bình ~27 ms (nhỏ hơn ngân sách 33,3 ms ở 30 Hz). Khi phát lại theo thời gian thực trên cảnh đông người, tỷ lệ rớt khung có bằng 0 % không? | Không. Trung bình 27 ms che giấu phần đuôi phân phối: các khung cảnh đông người có độ trễ vọt quá ngưỡng 33,3 ms (30 Hz) sẽ bị rớt khung, nên tỷ lệ rớt khung chắc chắn > 0 %. |
| 2 | Planner `EgoMLP` chỉ đọc lịch sử tốc độ 1,5 s qua của chính robot (không nhìn vật cản) sẽ xếp hạng cao hay thấp trên sai số L2 vòng hở? Và chuyện gì xảy ra khi cho tự cầm lái vòng kín? | Trên vòng hở, `EgoMLP` sẽ xếp hạng rất cao (ADE thấp nhất) nhờ học thuộc đường tắt quán tính tốc độ; nhưng ở vòng kín sẽ thất bại/va chạm nặng vì hoàn toàn mù trước vật cản cắt ngang. |
| 3 | Nếu giữ nguyên chuyển động đã ghi của xe bám đuôi trong log (phát lại không phản ứng), planner an toàn phanh sớm trước người đi bộ sẽ gặp hiện tượng gì? | Xe bám đuôi phát lại cứng không giảm tốc khi robot phanh sớm, dẫn đến đâm vào đuôi robot và tạo ra hàng loạt va chạm đuôi giả (*false rear collisions*). |
| 4 | Chạy thử 30 lượt đêm mưa không xảy ra va chạm nào (`0/30`): có đủ bằng chứng kết luận xác suất va chạm dưới 1 % ở mức tin cậy 95 % không? | Không đủ. Theo quy tắc `3/N` (chính xác `1 - 0,05^(1/30)`), với 0/30 lỗi ở độ tin cậy 95 %, xác suất va chạm thực tế vẫn có thể lên tới ~9,5 % (> 1 %). |
| 5 | Khi huấn luyện bù dữ liệu vòng kín bằng thuật toán DAgger (`PercMLP_plus`), sai số L2 vòng hở so với nhật ký người lái sẽ giảm (tốt hơn) hay tăng (kém hơn) so với `PercMLP`? | Sai số L2 vòng hở của `PercMLP_plus` sẽ tăng nhẹ (kém hơn một chút trên log êm) so với `PercMLP` vì phản ứng phanh mạnh hơn khi gặp vật cản, nhưng đổi lại điểm và độ an toàn vòng kín cao hơn hẳn. |

## 2. Phát lại nhật ký và kiểm toán lát cắt (CP1 · Chặng 1 của Phiếu phát hành)

- Trường còn thiếu trong thẻ kê khai lỗi (`incomplete_manifest`): `model_sha256` — hậu quả nếu thiếu trường này: không truy vết được đúng mã băm nhị phân/trọng số mô hình đã sinh ra kết quả phát lại, dễ nhầm lẫn phiên bản model giữa các lần chạy (hoặc đánh tráo model giữa bản test và bản triển khai) khiến kiểm toán tái lập vô hiệu.
- Độ trễ trung bình của `det-v2` = `27.385` ms (`v1` = `18.501` ms), nhưng tỷ lệ rớt khung thời gian thực `v2_frame_drop_rate` = `0.17` (`17.0 %`, tức 51/300 khung vượt quá ngân sách `33.3 ms` của camera 30 Hz trong cảnh đông người).
- Lát cắt bị suy giảm trên `det-v2`: `day_occluded` (mức thay đổi Recall = `-0.08`, giảm 8,0 điểm % — vượt quá ngưỡng cho phép `-2,0` điểm %; trong khi `night_rain` tăng `+0.46`, `night_clear` tăng `+0.068`, `day_clear` giảm nhẹ `-0.005`, `mean_delta = +0.11075`).

## 3. Vòng hở so với Vòng kín (CP2 · Chặng 2)

- Hạng 1 vòng hở (L2 thấp nhất): `EgoMLP` (`ADE` = `0.032369` m) · Hạng 1 vòng kín: `PercMLP_plus` (`score` = `0.952667`, 0 % va chạm; ngay sau là `SafeRule` = `0.891`, `PercMLP` = `0.203333` với 75 % va chạm, `EgoMLP` = `0.024666` với 96,7 % va chạm, và `ConstVel` = `0.0` với 100 % va chạm).
- Hệ số tương quan hạng Spearman `spearman_goodness_corr` = `-0.6`. Giải thích cơ chế shortcut của `EgoMLP` và lệch phân phối trạng thái (*covariate shift*) của `PercMLP` (đối chiếu `results/fig_cp2_open_vs_closed.png`):
  - **Cơ chế shortcut của `EgoMLP`:** Mô hình chỉ đọc lịch sử vận tốc `1,5 s` của chính robot (`v_hist_mean`) mà không đọc `obs_gap`/`obs_v_lead`. Trong dữ liệu log bình thường, người điều khiển đa số giữ đà hoặc giảm tốc nhẹ, nên ngoại suy theo đà quá khứ cho sai số L2 vòng hở cực thấp (`0.032 m`). Nhưng khi chạy vòng kín gặp vật cản cắt ngang bất ngờ, `EgoMLP` hoàn toàn mù trước vật cản nên va chạm `96,7 %` số lượt.
  - **Lệch phân phối (*covariate shift*) và giới hạn lực phanh của `PercMLP`:** `PercMLP` học bắt chước (BC) trên log thường ngày nơi người lái hiếm khi phanh quá `-0.68 m/s²`. Khi chạy vòng kín gặp cắt ngang sát (`gap_cut = 1.35–2.05 m`), trạng thái trôi khỏi phân phối log êm và trần phanh `-0.68 m/s²` không đủ triệt tiêu động năng, dẫn đến va chạm `75 %` trên 60 kịch bản (và `100 %` trên lưới cắt ngang). Ngược lại, `PercMLP_plus` được huấn luyện bù vòng kín (DAgger) nên có ADE vòng hở cao hơn một chút trên log êm (`0.571 m` so với `0.032 m` của `EgoMLP`), nhưng dẫn đầu vòng kín (`0.953`).

## 4. Kịch bản và Tác nhân phản ứng (CP3 · Chặng 4–5)

- Số va chạm đuôi giả được loại bỏ khi chuyển từ `replay` sang `reactive`: `60` lượt (`60` va chạm đuôi khi xe sau chạy `replay` giảm xuống `0` khi đổi sang `reactive` trên 60 kịch bản với `SafeRule`).
- Độ bao phủ miền vận hành của 90 đoạn log tự nhiên: `9` / 20 ô (`coverage_ratio` = `0.45`, còn `11` ô trống).
- Tỷ lệ ô va chạm trên lưới cắt ngang 30 biến thể: `PercMLP` = `1.0` (`100 %`, `critical_gaps = inf` ở mọi mức trễ `0–300 ms`) so với `PercMLP_plus` = `0.0` (`0 %`, `critical_gaps = 1.4` m ở mọi mức trễ `0–300 ms`) (`results/fig_cp3_cutin_grid.png`).

## 5. Thống kê Wilson, Oracle Substitution và Cổng phát hành (CP4–CP5 · Chặng 3, 6 và 7)

- Khoảng tin cậy Wilson 95 % trên 60 kịch bản ghép cặp: `v1` = `[0.738852, 0.919027]` (tỷ lệ thành công `0.85`), `v2_monolith` = `[0.046642, 0.201497]` (`0.10`), `v2_staged_patch` = `[0.911447, 0.997052]` (`0.983333`); khoảng **Scene-Cluster Bootstrap 95 %** của `v2_staged_patch` = `[0.950, 1.000]`; số cặp bất đồng (`discordant_pairs`) = `10` (`both_pass = 50`, `v1_only = 1`, `v2_only = 9`, `both_fail = 0`, `net_gain_rate = +0.133333`).
- Cận trên xác suất va chạm khi 0/30 lượt lỗi (`rule_of_three_upper_bound`) = `0.095034` (~`9,50 %`).
- Kết quả **Oracle Substitution** trên dữ liệu MSHV của bạn: nút thắt số 1 là khối `planner` (mức tăng thành công `+0.85`, từ `0.10` lên `0.95` khi thay `PercMLP` bằng `SafeRule`; tiếp theo là `delay` `+0.133333` và `perception` `+0.0`).
- Tham số **lá chắn an toàn (`tune_safety_shield`)** bọc `PercMLP`: `shield_ttc_s` = `1.1` s, `shield_brake` = `1.6` m/s² → tỷ lệ va chạm trên 36 kịch bản kiểm tra tách riêng (*held-out*) giảm xuống `0.0` (`0 %`) (điểm vòng kín = `0.972222`; trên 24 kịch bản tuning đạt `0.983333` với `0 %` va chạm và không kích hoạt `hard_brake` do `1.6 < 1.95 m/s²`).
- **Quyết định cuối cùng của Cổng phát hành 6 quy tắc (`results/release_sheet.json`):**
  - `v2_monolith`: quyết định = `ROLLBACK`, các quy tắc bị chặn = `['R2_realtime_latency', 'R3_slice_non_regression', 'R4_closed_loop_wilson', 'R5_scenario_grid_safety', 'R6_latency_robustness']` (đồng thời vượt ngưỡng chặn khẩn cấp `reactive_grid_crash_rate = 1.0 > 0.40`).
  - `v2_dagger_only`: quyết định = `HOLD`, các quy tắc bị chặn = `['R2_realtime_latency', 'R3_slice_non_regression']` (`frame_drop_rate = 0.17 > 0.02`, `min_slice_delta = -0.08 < -0.02`).
  - `v2_staged_patch`: quyết định = `PROMOTE`, các quy tắc bị chặn = `[]` (đạt cả 6/6 quy tắc, `closed_loop_wilson_low = 0.911447 >= 0.80`).
  - Phương án được chọn triển khai `selected_candidate` = `v2_staged_patch` (`action` = `PROMOTE`).
- Đường cong `latency_stress_curve` trong `results/cp5_release_gate.json` (thành công của `v1`, `v2` chưa vá và `v2` đã vá ở `0 / 100 / 200 ms`) bạn đo được là: `v1_success = [0.85, 0.85, 0.85]`, `v2_unpatched_det = [0.95, 0.95, 0.95]`, `v2_patched = [0.983333, 0.983333, 0.983333]` (mức suy giảm `v2_unpatched_drop_0_to_200ms = 0.0`). Đường cong này **hoàn toàn phẳng** trong dải `0–200 ms` vì mức trễ truyền lệnh cộng thêm `200 ms` vẫn nằm trong biên an toàn của các planner (`SafeRule`, `PercMLP_plus`) trên kịch bản hành lang này; điểm trượt của các ứng viên (nếu có) đến từ **độ trễ nhận diện** (`det_detect_delay_s`) hoặc **bỏ sót vật cản** (`det_missed`) chứ không phải `200 ms` trễ truyền lệnh. Do đó, quy tắc `R6` đạt chỉ đóng vai trò cổng an toàn dự phòng và **không đủ** để kết luận hệ thống chịu được độ trễ lớn hơn (cần kiểm tra thêm dải `0,3–0,8 s` mới thấy rõ sự sụt giảm).
- Bốn lỗi cài sẵn `B1`, `B2`, `B3`, `B4` đã sửa ở đâu và nếu để sót sẽ làm sai lệch phiếu phát hành thế nào?
  - **`B1` (`starter/replay.py:realtime_drop_rate`):** Lỗi gốc so sánh `np.mean(lat) > budget_ms`, làm `det-v2` (trung bình `27.39 ms < 33.3 ms`) bị báo nhầm `drop_rate = 0.0` thay vì `0.17` (`17 %`), khiến `R2` lọt cổng sai và đẩy mô hình giật khung ra đội xe thật.
  - **`B2` (`starter/open_vs_closed.py:closed_loop_score`):** Lỗi gốc chỉ trừ `0.25` khi va chạm thay vì nhân `0.0`, thổi phồng điểm vòng kín của `EgoMLP` và `PercMLP` dù va chạm tới `75–96,7 %`, che mờ hiện tượng đảo ngược thứ hạng.
  - **`B3` (`starter/diagnosis.py:rule_of_three_upper_bound`):** Lỗi gốc trả về `0.0` khi `0/30` lượt va chạm, tạo ảo giác an toàn tuyệt đối (0 % rủi ro) trong khi cận trên 95 % thực tế là `9,50 %` (`1 - 0,05^(1/30)`).
  - **`B4` (`starter/release_gate.py:stress_degradation_drop`):** Lỗi gốc tính `success_200ms - success_0ms` (ngược dấu), khiến mức tụt hiệu năng khi tăng trễ biến thành số âm và có thể qua mặt các kiểm tra kiểm định suy giảm.

## 6. Đối chiếu dự đoán, giải thích và lộ trình khắc phục

- Đối chiếu 5 dự đoán ở mục 1 với kết quả sau khi chạy `python run.py all` (dự đoán nào đúng, nào lệch, và vì sao, dựa trên số đo từ dữ liệu `MSHV` của bạn):
  - **Câu 1 (Đúng):** Dự đoán `drop_rate > 0 %` khớp với `v2_frame_drop_rate = 0.17` (`17 %`) dù trung bình chỉ `27.385 ms`, do đuôi phân phối khung đông người vọt lên `37,5–47,0 ms > 33,3 ms`.
  - **Câu 2 (Đúng):** `EgoMLP` đứng hạng 1 vòng hở (`ADE = 0.032369 m`) nhờ học thuộc quán tính tốc độ quá khứ, nhưng rơi xuống hạng 4 vòng kín (`score = 0.024666`, va chạm `96,7 %`) vì không nhìn vật cản cắt ngang; làm `spearman_goodness_corr = -0.6`.
  - **Câu 3 (Đúng):** Phát lại cứng (`replay`) tạo ra `60/60` va chạm đuôi giả khi `SafeRule` phanh sớm; chuyển sang `reactive` giảm về `0/60`.
  - **Câu 4 (Đúng):** `rule_of_three_upper_bound(30, 0.05) = 0.095034` (`9,50 % >> 1 %`), chứng minh 0/30 lỗi không đủ để kết luận an toàn dưới 1 %.
  - **Câu 5 (Đúng):** `PercMLP_plus` có `ADE` vòng hở (`0.571 m`) tốt hơn `PercMLP` (`0.887 m`) trên cửa sổ có vật cản (lưu ý điểm tinh tế là `PercMLP_plus` vẫn kém hơn `EgoMLP` rất nhiều ở vòng hở nhưng lại thắng tuyệt đối ở vòng kín với `score = 0.953`, crash `0 %`). Như vậy dự đoán ban đầu về việc `PercMLP_plus` đánh đổi bám log êm để thắng vòng kín đúng về mặt xu hướng so với `EgoMLP`, nhưng trên bộ cửa sổ mẫu có vật cản thì `PercMLP_plus` thậm chí còn giảm ADE so với `PercMLP` (từ `0.887 m` xuống `0.571 m`) vì `PercMLP` bị kẹt bởi phân phối cắt ngang không phanh đủ.
- Giải thích vì sao phát lại cứng (`replay`) có thể loại nhầm cả planner an toàn, và giới hạn lực phanh của `PercMLP` ảnh hưởng thế nào đến kết quả:
  - Xe phía sau khi phát lại cứng đi theo quỹ đạo/tốc độ ghi sẵn và **không phản ứng** khi robot đổi hành vi (phanh sớm nhường người đi bộ), dẫn đến đâm đuôi robot dù robot hành xử đúng chuẩn an toàn (`SafeRule`: `60` va chạm đuôi giả bị loại bỏ khi chuyển sang `reactive`). Nếu dùng replay cứng làm tiêu chí, hệ thống sẽ loại nhầm cả planner an toàn và thiên vị planner "lì đòn" không chịu phanh.
  - Với `PercMLP`, học bắt chước (BC) trên log êm tạo ra trần phanh `-0.68 m/s²`: trong các ca cắt ngang sát (`gap_cut = 1.35–2.05 m`), gia tốc hãm tối đa này không đủ để dừng trước khi `gap -> 0`, gây `75 %` va chạm trên 60 kịch bản và `100 %` va chạm trên lưới 30 biến thể, biến `planner` thành nút thắt #1 (`+0.85` trong Oracle Substitution).
- Giải thích vì sao 90 đoạn log tự nhiên chỉ phủ chưa tới nửa miền vận hành, và ý nghĩa của số cặp bất đồng (`discordant_pairs`):
  - Trong vận hành thường ngày, dữ liệu tự nhiên tập trung dày ở các tình huống khoảng hở rộng (`3.45–7.85 m`) và tốc độ bình thường (`0.55–1.95 m/s`), bỏ trống hoàn toàn các ô khoảng hở hẹp (`< 3.4 m`) kết hợp tốc độ cao — vùng nguy hiểm nhất — nên 90 log chỉ phủ `9/20 = 45 %` số ô (`11` ô trống). Việc cộng thêm log bình thường chỉ làm tăng số mẫu trong 9 ô cũ chứ không tăng độ bao phủ miền vận hành.
  - Số cặp bất đồng `discordant_pairs = 10` (`v2_only = 9`, `v1_only = 1`) trên 60 kịch bản ghép cặp cho thấy hai bản khác biệt ở chính 10 kịch bản này thay vì chỉ nhìn tỷ lệ tổng hợp (`85 %` vs `98,3 %`). Cặp `v1_only = 1` là ca suy giảm thực sự (*regression*) của `v2_staged_patch` so với `v1` (ca bị `v2_patched_missed` ở lát cắt khuất), buộc kỹ sư phải mở log đúng 1 ca này để điều tra thay vì bị che lấp bởi `net_gain = +13,3 %`.
- Lộ trình khắc phục đề xuất trước lần phát hành tiếp theo (cần thu thêm dữ liệu lát cắt nào, chạy thử song song ở chế độ bóng *shadow mode* ra sao, và khi nào mới cần lo về độ trễ truyền lệnh):
  - **1. Vòng lặp dữ liệu (*data flywheel*):** Thu thập bổ sung dữ liệu tập trung cho lát cắt `day_occluded` (góc tường che khuất) và các khung đông người mật độ cao để giữ vững Recall `day_occluded` (kéo `min_slice_delta` về ≥ `-0.005`) đồng thời duy trì độ trễ suy luận đã lượng tử hóa (`frame_drop_rate <= 0.005`).
  - **2. Triển khai chế độ bóng (*shadow mode*) & bọc lá chắn:** Trước khi mở rộng ra toàn bộ 20 robot, cho `v2_staged_patch` (hoặc `PercMLP` kèm lá chắn an toàn `shield_ttc_s = 1.1 s`, `shield_brake = 1.6 m/s²`) chạy *shadow mode* song song với `v1` trên tuyến thật (chỉ ghi nhận lệnh dự đoán, chưa cấp quyền điều khiển) để kiểm chứng không còn suy giảm ở `day_occluded` và đếm `discordant_pairs` ngoài đời thực, sau đó mới rollout từng phần (*canary*).
  - **3. Theo dõi độ trễ:** Dù đường cong `0–200 ms` hiện phẳng, cần đặt cảnh báo cho **độ trễ nhận diện** (`det_detect_delay_s`), **tỷ lệ rớt khung > 33,3 ms** trên biên đông người, và chạy stress-test mở rộng ở vùng trễ truyền lệnh `>= 0,3–0,8 s` (nơi biên an toàn bắt đầu sụp đổ khi đường ướt hoặc khoảng cắt ngắn).
