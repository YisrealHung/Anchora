# 設計說明 10：RGB-D 擴充

狀態：已實作（階段 7）
依據：下列公開文獻；未參考任何 GPL 專案原始碼。

## 目標

- 使用深度影像，讓軌跡具有**公尺尺度**，初始化不再需要相機平移。
- 深度與彩色影像的對齊由本專案自行實作，不依賴廠商是否提供對齊功能。
- BA 加入深度殘差，讓深度量測持續約束尺度與地圖點。
- 提供 RGB-D 校正驗證：深度比例、深度與彩色的一致性、雜訊模型。
- 以 TUM freiburg1 的深度影像與動作捕捉真值驗證公尺尺度。

## 1. 深度輸入

- `ImageFrame.depth`：與彩色影像配對的原始深度影像（CV_16U），單位由 `depth.scale` 換算成公尺。
- TUM：`depth.txt` 的時間戳與 `rgb.txt` 不同（fr1 約差 15 ms），以最近鄰配對，相差超過 20 ms 的幀不給深度。
  fr1 的深度影像已由 OpenNI 驅動對齊到彩色相機（`registered_to: color`），尺度為 1/5000。

## 2. 深度對齊（自有實作）

`registered_to` 不是要使用的彩色相機時（深度相機另有內參），以下列步驟把深度影像轉到彩色像素格：

1. 深度像素 (u, v, d) → 深度相機模型反投影 → 3D 點 X_d = d·b(u, v)；
2. X_c = T_color_depth · X_d；
3. 用彩色相機模型（含畸變）投影到彩色像素，四捨五入到整數格；
4. **z-buffer**：同一個彩色像素保留最近的深度（被遮擋的點不能覆蓋前景）；
5. 沒有任何深度落入的像素為 0（無深度）。

rig.yaml：`depth.registered_to: <camera>`、`cameras.<camera>`（深度相機內參）、`depth.T_color_depth`（4×4）。
`registered_to` 等於彩色相機時（TUM、RealSense 的 align 輸出）直接使用，不再處理。

## 3. 特徵點深度取樣

在**原始（有畸變）像素座標**上取深度（設計討論中強調過：對齊後的深度圖位於原始彩色像素格，
先去畸變再查會查錯像素）：

- 取特徵像素最近的整數格；
- 深度為 0 或超出 `depth.range` → 無深度；
- 3×3 鄰域一致性：鄰域有效深度的最大值與最小值相差 > max(3σ(z), 2% z) → 無深度
  （物體邊緣的深度常是前景與背景的混合，不可信）。

`TrackedFeature.depth_m`：該特徵的深度（公尺，0 = 無）。

## 4. RGB-D 里程計

`mode: rgbd` 時 `MonocularOdometry` 改用以下行為（其餘流程相同）：

- **初始化**：第一個「有深度的特徵 ≥ `min_features`」的幀直接成為第一個關鍵幀（世界原點），
  地圖點 = 正規化座標 × 深度。不需要兩視圖初始化，也不需要相機移動。
- **新地圖點**：插入關鍵幀時，沒有地圖點、但有可靠深度的軌跡直接由深度建點；沒有深度的
  （太遠、邊緣、反光）仍用三角化，再不行才用暫定點。
- **關鍵幀觀測**同時記錄深度量測。
- **規範（gauge）**：尺度由深度決定，只需固定第一個關鍵幀（6 自由度）。
- **段落銜接**：新段落本身就是公尺尺度，銜接時尺度係數 s = 1。
- **重新錨定（不斷段）**：快速旋轉時動態模糊與 rolling shutter 會讓 PnP 內點比例跌破
  `min_inlier_ratio`，但位姿本身通常只差 1–3°、幾公分（`docs/validation/2026-10-28_rgbd_reanchor.md`）。
  追蹤中（不含試用期）PnP 判定失敗時，若同時滿足
  1. 內點 ≥ `reanchor_min_inliers`（預設 15），
  2. 有深度的非暫定內點 ≥ 同一個數字，而且其中 ≥ `reanchor_min_depth_agreement`（預設 0.6）的點
     在此位姿下的預測深度與當前幀的量測相符：|Δz| ≤ 3√2 σ(z) + 0.03 z（√2：地圖點與量測都有雜訊；
     3% z：容許幾公分的位姿誤差，這個檢查只負責擋下錯誤的位姿），
  3. 當前幀有深度的特徵 ≥ `min_features`，

  就清空視窗，以此位姿與當前幀的深度重建地圖（同初始化，但不從原點開始），**段落不變**、
  不經過試用期，事件為 `re-anchored`。否則照舊斷段並以段落銜接重新初始化。
  與段落銜接相比，新地圖的位置來自當前幀的 PnP 位姿，而不是假設「斷線期間沒有移動」。
  代價：視窗與邊緣化先驗一併丟棄（和斷段相同）。`reanchor_min_inliers: 0` 關閉。
- **保留地圖（2026-12-24）**：在重新錨定之前先檢查。內點 ≥ `reanchor_min_inliers`、比例 ≥ `rgbd_min_inlier_ratio`（0.35），
  而且相對上一個好位姿的移動在 2 m/s、360°/s（加 5 cm、2° 的雜訊餘量）以內時，接受位姿並保留地圖。
  深度相符不到 20% 的幀不當關鍵幀。快速轉動時深度與彩色影像不同步，深度檢查常常誤判正確的位姿
  （`docs/validation/2026-12-24_fast_turn_tracking.md`）。
- **試用期**（`rgbd_probation`，預設 true）：試用期是用來擋下錯誤的兩視圖地圖，深度建立的地圖沒有
  這種歧義；設為 false 時，初始化後直接進入追蹤（可重新錨定、每幀更新段落銜接用的最後位姿）。
  fr1_rpy 實測段數減半，但整條軌跡 ATE 變差約 0.7 cm，因此預設保留試用期
  （`docs/validation/2026-10-28_rgbd_reanchor.md` §5）。

## 5. BA 深度因子

對有深度量測的觀測，加入

```
r_d = (z_pred − z_meas) / σ(z_meas)，  z_pred = (R·X + t).z，  σ(z) = a + b·z²
```

重投影殘差以「1 px 標準差」為單位（`huber_px` 的設計假設），深度殘差也以標準差為單位，兩者可直接相加。
同樣使用 Huber（門檻 `huber_px` 個標準差）。邊緣化時與重投影殘差以相同方式累加
（每個殘差只連到一個位姿與一個點，區塊結構不變）。

雜訊模型預設採用 Kinect 類感測器的實測形式 σ(z) ≈ 0.0012 + 0.0019·(z − 0.4)²（Nguyen 2012），
以 `depth.noise: {a, b}` 近似為 a + b·z²；應依實際感測器量測。

## 6. RGB-D 校正驗證

### 6.1 以標定板（`anchora_calib validate-rgbd`）
每張影像：
1. 彩色影像偵測標定板 → 以 rig 內參 PnP 求板子位姿（只靠彩色與已知板子尺寸，與深度無關）；
2. 板子範圍內（內縮半格）的深度像素反投影成 3D 點；
3. **尺度**：深度點到相機的距離 / PnP 預測的同一視線與板面交點距離，取中位數 → 應 ≈ 1；
4. **偏差與雜訊**：深度點到 PnP 板面的有號距離的中位數（偏差）與 robust σ（雜訊），依距離分組；
5. **對齊**：在 ±8 px 內平移深度影像，找出讓「板子範圍內的深度落在板面上」的比例最高的平移量，
   即深度相對彩色的偏移。板子的白邊也在板面上，偏移只能在白邊寬度以外被分辨：已知白邊寬度時由
   `--board-margin` 提供，同分時取最小的平移；最佳與最差比例相差 < 5% 時（板子貼在牆上）視為無法觀測。

### 6.2 不需要標定板：以單目里程計檢查深度尺度
單目里程計的地圖點深度（任意尺度）乘上某個常數 k 應等於感測器深度：
- 每個關鍵幀對每個「有地圖點且有感測器深度」的特徵記錄比值 depth_sensor / depth_map；
- 比值的分散度（robust 相對標準差）反映深度比例的非線性、雜訊與對齊誤差；
- 比值的中位數 k 是「感測器的公尺」與「地圖單位」的比例；同一條單目軌跡以 Sim(3) 對齊動作捕捉
  真值得到的尺度 s 也是「真實公尺 / 地圖單位」。**k 與 s 一致 ⇔ 深度比例正確**（例如 TUM 的 1/5000）。

`anchora_run --depth-check` 輸出這些統計。

## 驗證結果摘要

TUM fr1：RGB-D 模式 xyz / desk / rpy 有位姿的幀 100% / 97% / 99%，SE(3) ATE 2.3–3.0 cm，
xyz 與 desk 的 Sim(3) 尺度 0.98–1.00；`--depth-check` 的深度比值與動作捕捉求得的尺度在 5 秒時段內
相差 1–6%，證實 1/5000 的深度比例。詳見 `docs/validation/2026-10-27_tum_fr1_rgbd.md`。

## 參數

rig.yaml `depth`：`registered_to`、`scale`、`range`、`noise {a, b}`，以及（未對齊時）`T_color_depth`。

odometry.yaml：`rgbd_min_inlier_ratio`、`reanchor_min_inliers`、`reanchor_min_depth_agreement`、`rgbd_probation`（見 §4）。

## 驗證

- 單元測試：深度對齊（合成平面與遮擋、z-buffer）、深度取樣（範圍、邊緣一致性）、RGB-D 初始化與建點、重新錨定（一幀觀測過半錯誤時不斷段；關閉時斷段；深度矛盾時拒絕）、
  深度因子讓 BA 收斂到公尺尺度、合成 RGB-D 序列 SE(3) 對齊 ATE、標定板驗證在合成資料上偵測到錯誤的深度比例。
- TUM fr1_xyz / desk / rpy：
  - RGB-D 模式：SE(3) 對齊（不允許調整尺度）的 ATE，以及 Sim(3) 對齊得到的尺度是否 ≈ 1；
  - 單目模式 + `--depth-check`：k 與真值尺度 s 的一致性。

## 參考文獻

- Sturm et al., "A Benchmark for the Evaluation of RGB-D SLAM Systems", IROS 2012（資料與評估方式）。
- Khoshelham & Elberink, "Accuracy and Resolution of Kinect Depth Data for Indoor Mapping Applications", Sensors 2012。
- Nguyen, Izadi & Lovell, "Modeling Kinect Sensor Noise for Improved 3D Reconstruction and Tracking", 3DIMPVT 2012。
- Herrera, Kannala & Heikkilä, "Joint Depth and Color Camera Calibration with Distortion Correction", TPAMI 2012。
- Kerl, Sturm & Cremers, "Dense Visual SLAM for RGB-D Cameras", IROS 2013（RGB-D 里程計中深度誤差的建模）。
