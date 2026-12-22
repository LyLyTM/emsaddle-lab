# emsaddle-lab

Mô phỏng EM ở mức population cho hỗn hợp Gauss một chiều, phương sai chung
đã biết (= 1), so sánh **trọng số cố định** với **trọng số tự do**: trọng
số cố định khiến EM kẹt ở cực đại cục bộ dưới tối ưu ngay cả khi các thành
phần tách xa, còn trọng số tự do loại bỏ các cực đại cục bộ đó, chỉ còn
điểm yên ngựa chặt mà EM thoát được từ mọi khởi tạo có trọng số dương và
trung bình phân biệt.

Lấy cảm hứng từ abstract arXiv:2612.34252, *Global Convergence of EM for
Univariate Gaussian Mixtures with Free Weights* (Balanov, Bendory; nộp
21/12/2026). Chỉ đọc abstract nên đây là **tái dựng tường minh**, không
phải construction/số liệu của bài báo: population là lưới hình thang mịn
trên mật độ thật (kiểm chứng hội tụ khi mịn lưới trong test), bản mẫu hữu
hạn dùng mẫu có seed. Thư viện chuẩn thuần.

## Chạy

```bash
python3 -m unittest discover -s tests -v   # 16 test
python3 benchmarks/benchmark.py            # 8 bảng số liệu
```

## Phát hiện chính (số liệu từ benchmark)

1. **Trọng số cố định kẹt, trọng số tự do thoát — mọi độ tách.** Hỗn hợp
   thật 3 thành phần `(-a, 0, a)`, khởi tạo một thành phần fitted phủ hai
   thành phần thật + hai thành phần tách thành phần còn lại, trọng số
   `(2/3, 1/6, 1/6)`: cố định kẹt ở điểm dừng dưới tối ưu với khoảng hụt
   log-likelihood 0,021 (a=1,5) tăng tới 0,227 (a=5); tự do về đúng mật
   độ thật (hụt ~1e-15). Tách càng xa, điểm kẹt cố định càng tệ nhưng EM
   tự do thoát càng nhanh (767 vòng ở a=2, 22 vòng ở a=5; a=1,5 chạm trần
   3.000 vòng dù hụt đã ~0 — chế độ chậm là chồng lấp, không phải tách xa
   trong tái dựng này).
2. **Thừa tham số cũng vậy.** Thật 2 thành phần, fitted 3, trọng số cố
   định bằng nhau 1/3: kẹt hụt 0,049–0,059; tự do trọng số về
   `(1/2, 1/4, 1/4)` và hụt ~1e-9. Điểm dừng cố định thậm chí không phải
   điểm dừng khi thả trọng số: một bước EM tự do dời trọng số > 0,1.
3. **Census khởi tạo cụm: 0/40 so 40/40.** 40 khởi tạo ngẫu nhiên dạng
   gộp/tách ở a=3: trọng số cố định không lần nào tới toàn cục, trọng số
   tự do thành công cả 40.
4. **Điểm dừng dưới tối ưu còn lại là yên ngựa chặt.** Khởi tạo trùng lặp
   `(-a/2, a, a)` giữ cặp trùng nhau mãi mãi và hội tụ về điểm dừng tự do
   thật sự: trung bình `(-m, m, m)`, trọng số `(1/2, 1/4, 1/4)`, hụt
   0,023 (a=2) tới 0,672 (a=4), dư điểm dừng ~1e-13. Theo hướng tách cặp
   trùng `±delta`, log-likelihood **tăng** bậc hai (`+0,062·delta²` ở
   a=2, `+0,238·delta²` ở a=3, `+0,532·delta²` ở a=4); theo hướng dời
   trọng số hay dời trung bình đều giảm. Trùng lặp chính xác không bao
   giờ thoát (điều kiện trung bình phân biệt là thiết yếu), lệch
   `delta=0,001` là thoát về toàn cục.
5. **Thoát yên ngựa chậm khi chồng lấp, nhanh khi tách xa** (khác
   construction hàm mũ theo bình phương độ tách của abstract): tách
   `delta=0,1` khỏi yên ngựa trùng lặp cần 759 vòng ở a=2 nhưng chỉ 36
   vòng ở a=4; thu nhỏ delta 500 lần chỉ thêm ~20 vòng.
6. **Gộp cặp tách là đại số, không hàm mũ.** Cặp fitted tách quanh một
   thành phần thật hợp nhất với nửa khoảng `delta ~ sqrt(c/t)`
   (`delta²·t` tiến về ~0,53 ở a=3): sau 2.000 vòng delta vẫn 0,016 dù
   trọng số đã đúng từ lâu — log-likelihood hội tụ trước tham số rất xa.
7. **Yên ngựa sụp đổ thoát theo log.** Thật `(−a, a)`, fitted `(−delta,
   delta)`: số vòng thoát khớp `log((a/2)/delta)/log(1+a²)` (hệ số nhân
   tuyến tính `1+a²`), delta từ 1e-1 xuống 1e-12 chỉ tốn thêm ~11–16 vòng.
8. **Mẫu hữu hạn hồi sinh điểm kẹt.** Cùng khởi tạo luôn thoát ở
   population, trên mẫu thật EM tự do kẹt xa nghiệm thật ở 17/20 seed
   (a=2, n=30), 15/20 (n=100), 3/20 (n=300), 1/20 (n=1000); tách xa hơn
   cần mẫu nhỏ hơn trong tái dựng này (a=4: 9/20 ở n=30, 0/20 từ n=100).

## Giới hạn

Chỉ đọc abstract; construction thoát hàm mũ và ngưỡng mẫu hàm mũ của bài
báo chưa tái dựng (chế độ chậm ở đây là chồng lấp/cặp tách/mẫu nhỏ).
Population là lưới rời rạc hoá (hội tụ theo độ mịn đã kiểm), phương sai
cố định đúng bằng phương sai thật, chưa xét phương sai tự do hay nhiều
chiều.

## English summary

Population EM for univariate Gaussian mixtures with known common variance:
fixed weights converge to suboptimal local maxima (log-likelihood gap up
to 0.227 at separation a=5; 0/40 clustered initialisations reach the
global optimum), while free weights always escape (40/40) and the only
suboptimal stationary point found is a strict saddle — splitting the
duplicated component raises the log-likelihood quadratically. Slow regimes
in this reconstruction are overlap (759 escape iterations at a=2 vs 36 at
a=4), algebraic split-pair merging (`delta ~ sqrt(c/t)`), and finite
samples (stuck fraction 17/20 at n=30 falling to 1/20 at n=1000).
Standard library only; 16 tests, 8 benchmark tables.
