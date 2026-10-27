# 設計說明 01：相機模型

狀態：已實作（階段 1）
依據：下列公開文獻與教科書；未參考任何 GPL 專案原始碼。

## 介面

`CameraModel` 負責「相機座標系 3D 點」與「原始（有畸變）影像像素」之間的轉換。

- `project(p_cam) -> pixel`：點在模型定義域外時（例如針孔模型的 z ≤ 0）回傳 false。
- `unproject(pixel) -> bearing`：回傳單位方向向量。畸變反解不收斂時回傳 false。
- `scaled(w, h)`：僅限純縮放（無裁切）的解析度變更，fx、cx 乘以 w'/w，fy、cy 乘以 h'/h，畸變係數不變。

前端在原始影像上追蹤，只對特徵點反投影，不對整張影像去畸變。

## 模型一：針孔 + Brown–Conrady 畸變（含有理式延伸）

參數：fx, fy, cx, cy；畸變 k1, k2, p1, p2, k3[, k4, k5, k6]（與 OpenCV、ROS 的係數順序相同）。

正規化座標 x = X/Z, y = Y/Z，r² = x² + y²：

```
radial = (1 + k1 r² + k2 r⁴ + k3 r⁶) / (1 + k4 r² + k5 r⁴ + k6 r⁶)
x_d = x·radial + 2 p1 x y + p2 (r² + 2x²)
y_d = y·radial + p1 (r² + 2y²) + 2 p2 x y
u = fx·x_d + cx,  v = fy·y_d + cy
```

- 5 個係數時 k4 = k5 = k6 = 0，對應 ROS `plumb_bob`，本專案稱 `pinhole_radtan`。
- 8 個係數對應 ROS `rational_polynomial`，本專案稱 `pinhole_rational`。

反投影：畸變沒有封閉解，以 Gauss–Newton 求解 distort(x, y) = (x_d, y_d)，初值取 (x_d, y_d)，
Jacobian 用中央差分，殘差 < 1e-12 視為收斂，最多迭代 30 次。

參考：Brown, "Decentering Distortion of Lenses", 1966；Zhang, "A Flexible New Technique for
Camera Calibration", 2000；Hartley & Zisserman《Multiple View Geometry》第 7 章。

## 模型二：Kannala–Brandt（等距魚眼，4 係數）

參數：fx, fy, cx, cy；k1..k4。

```
θ   = atan2(√(X² + Y²), Z)
θ_d = θ (1 + k1 θ² + k2 θ⁴ + k3 θ⁶ + k4 θ⁸)
u = fx · θ_d · X / √(X² + Y²) + cx   （v 同理）
```

√(X²+Y²) 趨近 0 時取極限 u = fx·X/Z + cx。定義域為 θ < π，所以可以處理 z ≤ 0 的超廣角點。

反投影：以 Newton 法解 θ(1 + k1θ² + …) = θ_d，導數為 1 + 3k1θ² + 5k2θ⁴ + 7k3θ⁶ + 9k4θ⁸，
初值 θ = θ_d。方向向量 = (sinθ·m_x/θ_d, sinθ·m_y/θ_d, cosθ)。

對應 ROS 的 `equidistant` 與 Kalibr 的 `equidistant`。

參考：Kannala & Brandt, "A Generic Camera Model and Calibration Method for Conventional,
Wide-Angle, and Fish-Eye Lenses", IEEE TPAMI 2006。

## 驗證

單元測試涵蓋：無畸變時與針孔公式一致、影像全域格點的投影/反投影往返誤差 < 1e-6 px、
魚眼模型在 θ 接近 90° 時仍可往返、`scaled()` 的結果與重新計算一致。
