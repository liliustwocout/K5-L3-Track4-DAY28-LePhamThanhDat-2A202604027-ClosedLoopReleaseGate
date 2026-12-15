# Phần mở rộng (Stretch ST1 & ST2) · Lab Day 28 (`t4d28`)

- **MSHV:** `2A202604027`
- **Mã nguồn mở rộng:**
  - [stretch/cluster_bootstrap.py](../stretch/cluster_bootstrap.py)
  - [stretch/cem_hunter.py](../stretch/cem_hunter.py)

---

## ST1 (+5 điểm) · Khoảng tin cậy Bootstrap theo cụm cảnh (*Scene-Cluster Bootstrap*)

Chạy lại bằng:

```bash
.venv/Scripts/python stretch/cluster_bootstrap.py
```

### Kết quả thực đo trên dữ liệu MSHV `2A202604027` (`N = 60` kịch bản, `C = 15` cụm cảnh)

| Cấu hình | Tỷ lệ thành công | Wilson 95 % (độ rộng) | Episode Bootstrap 95 % (độ rộng) | Scene-Cluster Bootstrap 95 % (độ rộng) | Tỷ lệ Cluster / Episode |
|---|---|---|---|---|---|
| `v1 (SafeRule + det-v1)` | `0.850` | `[0.739, 0.919]` (`0.180`) | `[0.750, 0.933]` (`0.183`) | `[0.750, 0.950]` (`0.200`) | `1.09x` |
| `v2_monolith (PercMLP + det-v2)` | `0.100` | `[0.047, 0.201]` (`0.155`) | `[0.033, 0.183]` (`0.150`) | `[0.033, 0.167]` (`0.133`) | `0.89x` |
| `v2_dagger_only (PercMLP_plus + det-v2)` | `0.950` | `[0.863, 0.983]` (`0.120`) | `[0.900, 1.000]` (`0.100`) | `[0.900, 1.000]` (`0.100`) | `1.00x` |
| `v2_staged_patch (PercMLP_plus + patched)` | `0.983` | `[0.911, 0.997]` (`0.086`) | `[0.950, 1.000]` (`0.050`) | `[0.950, 1.000]` (`0.050`) | `1.00x` |
| *Correlated-Cluster Demo (10 cụm, p=0.70)* | `0.700` | `[0.546, 0.819]` (`0.274`) | `[0.550, 0.825]` (`0.275`) | `[0.400, 1.000]` (`0.600`) | `2.18x` |

### Nhận xét

1. Trên `v1`, khi các lượt lỗi (ví dụ `night_rain`) phân bố không đều giữa các cụm cảnh, *Scene-Cluster Bootstrap* cho khoảng tin cậy rộng hơn *Episode Bootstrap* (`0.200` so với `0.183`, gấp `1.09x`).
2. Trên `v2_staged_patch` (`59/60` đạt, chỉ có 1 lỗi duy nhất), cả bootstrap theo lượt và theo cụm đều tiệm cận bão hòa ở biên trên `1.000` (độ rộng `0.050`), hẹp hơn Wilson vì bootstrap không cộng thêm hiệu chỉnh mẫu nhỏ của Wilson.
3. Trong minh họa tương quan nội cụm mạnh (`10` cụm, `4` lượt/cụm đồng nhất, `p = 0.70`), *Episode Bootstrap* và *Wilson* giả định 40 mẫu độc lập nên cho độ rộng ~`0.275`, trong khi *Scene-Cluster Bootstrap* cho thấy độ bất định thật lên tới `0.600` (gấp `2.18x`), chứng minh vì sao đánh giá trên nhiều cửa sổ từ cùng một cảnh phố sẽ tạo ảo giác tự tin quá mức nếu không lấy mẫu lại theo cụm cảnh.

---

## ST2 (+5 điểm) · Săn biên va chạm hiếm bằng Cross-Entropy Method (CEM)

Chạy lại bằng:

```bash
.venv/Scripts/python stretch/cem_hunter.py
```

Với ngân sách cố định **120 lượt** gọi `lib.sim.run_episode("PercMLP_plus", ...)` (`4` vòng × `30` mẫu/vòng, giữ top `25 %` elite ở mỗi vòng theo hàm mất mát `severity = -1.0` nếu va chạm, ngược lại `min_ttc`), đối chiếu với `120` mẫu *Uniform Monte Carlo* trên không gian `(v_init, gap_cut, extra_delay_s)`:

### Kết quả thực đo

| Miền tìm kiếm | Phương pháp (120 lượt) | Số va chạm tìm thấy | Số ca thất bại (`crash` hoặc `min_ttc < 0.4 s`) | `min_ttc` nhỏ nhất | Tổ hợp nguy hiểm nhất `(v_init, gap_cut, extra_delay_s)` |
|---|---|---|---|---|---|
| Dải chuẩn `extra_delay_s ∈ [0.00, 0.25] s` | Uniform MC | `1 / 120` | `10 / 120` | `0.000 s` | `(1.789, 1.158, 0.238)` |
| Dải chuẩn `extra_delay_s ∈ [0.00, 0.25] s` | **CEM (4×30)** | **`3 / 120`** | **`21 / 120`** (`2.1x` MC) | `0.000 s` | `(2.064, 1.100, 0.192)` |
| Dải mở rộng `extra_delay_s ∈ [0.40, 0.80] s` | Uniform MC | `51 / 120` | `78 / 120` | `0.000 s` | `(1.423, 1.185, 0.532)` |
| Dải mở rộng `extra_delay_s ∈ [0.40, 0.80] s` | **CEM (4×30)** | **`86 / 120`** | **`106 / 120`** | `0.000 s` | `(1.622, 2.123, 0.730)` |

### Nhận xét trung thực

1. Trên **dải độ trễ chuẩn `0.00–0.25 s`**, `PercMLP_plus` rất bền: va chạm chỉ xuất hiện ở góc cực hẹp `gap_cut ≈ 1.10–1.16 m` và `v_init` cao, còn trục `extra_delay_s <= 0.25 s` gần như ít làm thay đổi kết quả (trung bình chỉ tìm được vài ca rất hiếm). Tuy vậy, CEM vẫn tập trung phân phối vào góc `gap_cut` nhỏ, tìm ra số ca thất bại (`21/120`) cao gấp `2.1` lần Uniform MC (`10/120`) và số va chạm gấp `3` lần (`3` so với `1`).
2. Khi **mở rộng dải trễ lên `0.40–0.80 s`**, ảnh hưởng của độ trễ truyền lệnh bộc lộ rõ rệt: ngay cả ở `gap_cut > 2.0 m` (`2.123 m`), trễ `0.730 s` đã làm `PercMLP_plus` không kịp phản ứng và va chạm. CEM nhanh chóng hội tụ về vùng nguy hiểm, phát hiện `86/120` ca va chạm (`71.7 %`) và `106/120` ca thất bại (`88.3 %`), vượt trội so với Uniform MC (`51/120` và `78/120`).
