# 設計說明 06：PnP 追蹤、關鍵幀與持續三角化

狀態：已實作（階段 4）
依據：下列公開文獻；未參考任何 GPL 專案原始碼。

## 目標

初始化之後，對每一幀：

1. 用已知的 3D 地圖點與前端追蹤到的 2D 位置，以 PnP 求出相機位姿；
2. 在適當時機插入關鍵幀，並三角化新的地圖點，讓地圖跟著相機往前延伸；
3. 輸出每一幀的位姿軌跡（TUM 格式），並能用真值以 Sim(3) 對齊計算 ATE / RPE。

本階段沒有 BA（階段 5），位姿與地圖點都只做局部的線性 / 非線性最小化，因此會有尺度與位置漂移。

## 座標與資料

- 世界座標 = 初始化參考幀的相機座標。尺度：初始地圖點深度中位數 = 1。
- 位姿 `Pose cam_from_world`：X_cam = R·X_world + t。輸出軌跡時轉成 world_from_cam。
- 地圖點 `MapPoint`：ID 直接沿用前端的軌跡 ID（同一個實體點），世界座標、建立時的關鍵幀、觀測次數。
- 關鍵幀 `Keyframe`：時間戳、位姿、該幀所有特徵的正規化座標（依軌跡 ID）。只保留最近
  `max_keyframes` 個，作為三角化新點的基線來源。

這是里程計（VO），不是 SLAM：前端的 KLT 軌跡一旦中斷就不會再接回，所以軌跡消失的
地圖點直接移除，地圖大小只取決於目前畫面內的點數，不會無限成長。重定位與迴圈閉合
屬於之後的階段。

## 狀態機

```
Initializing ──初始化成功──▶ Probation ──連續 N 幀通過──▶ Tracking
     ▲                          │                           │
     └──── 試用期失敗（丟棄地圖）─┘                           │
     └──────────────── 追蹤失敗（新的軌跡段）──────────────────┘
```

- **試用期（Probation）**：TUM 驗證顯示兩視圖初始化約有 1% 的機率給出錯誤的平移方向
  （docs/validation/2026-10-27_tum_fr1_xyz.md）。錯誤的地圖在之後幾幀的 PnP 會出現較高的
  重投影誤差與較低的內點比例。初始化後的 `probation_frames` 幀內，每幀須達到一般的追蹤門檻，
  且試用期結束時 PnP 平均內點比例須 ≥ `probation_min_mean_inlier_ratio`，否則丟棄地圖重新初始化，
  並記錄為「初始化被拒絕」。用平均而非逐幀門檻：真實資料上正常追蹤的內點比例本來就會偶爾
  低於 0.8，逐幀門檻會拒絕好的地圖（docs/validation/2026-10-27_tum_fr1_xyz_vo.md）。
- **追蹤失敗**：PnP 內點數 < `min_pnp_inliers` 或內點比例 < `min_inlier_ratio`。單目 VO 沒有絕對尺度，
  重新初始化後的尺度與座標都與前一段無關，所以輸出的軌跡會分成多個「段」（segment），
  評估時每段各自對齊。

## 每幀追蹤

1. 取出目前幀中「有地圖點」的特徵，組成 2D（正規化座標）–3D 對應。
2. PnP：SQPnP（Terzakis & Lourakis 2020；階段 4 原用 EPnP，見設計說明 09）+ RANSAC 求初值，門檻 `pnp_threshold_px / fx`；再以 Levenberg–Marquardt
   在內點上最小化重投影誤差。
3. 判斷是否失敗（見上）。
4. PnP 外點不參與本幀位姿；地圖點連續 `max_outlier_streak` 次被判為外點才移除。
   未經 BA 的三角化點偶爾會超出門檻，立即刪除會讓地圖每幀流失 8–20%。
5. 前端軌跡已消失的地圖點移除。

## 關鍵幀策略

距上一個關鍵幀至少 `kf_min_frames` 幀之後，滿足任一條件就插入：
- 目前追蹤到的地圖點數 < 上一個關鍵幀的 `kf_min_tracked_ratio`（地圖正在被消耗）；
- 相對上一個關鍵幀的平移 / 地圖點深度中位數 ≥ `kf_min_baseline_ratio`（有足夠基線做三角化）；
- 距上一個關鍵幀已超過 `kf_max_frames` 幀。

## 持續三角化

插入關鍵幀時，對目前幀中「還沒有地圖點」的每條前端軌跡：
1. 在保留的關鍵幀中找最早觀測到它的那一個（基線最大）；
2. 以兩個關鍵幀的位姿做 DLT 三角化（與設計說明 05 共用 `triangulateDlt`）；
3. 檢驗：兩個視圖深度 > 0、重投影誤差 < `max_reprojection_px`、視差角 ≥ `min_triangulation_parallax_deg`；
4. 通過者加入地圖。沒通過的軌跡留到下一個關鍵幀再試（基線會更大）。

## 參數（`OdometryConfig`）

| 參數 | 預設 | 說明 |
| --- | --- | --- |
| min_pnp_inliers | 30 | PnP 內點數下限 |
| min_inlier_ratio | 0.5 | PnP 內點比例下限 |
| pnp_threshold_px | 3.0 | RANSAC 門檻（TUM 驗證後由 2.0 調整） |
| probation_frames | 15 | 初始化後的試用期 |
| probation_min_mean_inlier_ratio | 0.75 | 試用期平均內點比例下限 |
| max_outlier_streak | 3 | 連續外點次數上限 |
| kf_min_frames | 3 | 關鍵幀最小間隔 |
| kf_max_frames | 20 | 關鍵幀最大間隔 |
| kf_min_tracked_ratio | 0.7 | 追蹤到的地圖點比例低於此值就插入 |
| kf_min_baseline_ratio | 0.05 | 平移 / 深度中位數高於此值就插入 |
| max_keyframes | 10 | 保留的關鍵幀數 |
| max_reprojection_px | 2.0 | 三角化檢驗 |
| min_triangulation_parallax_deg | 1.0 | 三角化檢驗 |

## 軌跡輸出與評估

- 輸出：TUM 格式 `timestamp tx ty tz qx qy qz qw`（world_from_cam），每段之間以
  `# segment N` 註解分隔。
- 評估工具 `anchora_eval`（自行實作，取代 GPL 的 evo）：
  - 依時間戳把估計與真值配對（最近鄰，`max_dt` 以內）；
  - 每段以 Umeyama 法求 Sim(3)（單目）或 SE(3) 對齊；
  - ATE：對齊後位置誤差的 RMSE / 平均 / 中位數 / 最大值；
  - RPE：固定時間間隔（預設 1 s）的相對位姿誤差，平移以對齊尺度換算成公尺，旋轉以度表示；
  - 覆蓋率：有位姿的幀數 / 總幀數（反映追蹤失敗與初始化等待的時間）。

## 驗證

- 合成場景（已知 3D 點與相機軌跡、0.3 px 雜訊）：完整追蹤不重置，Sim(3) 對齊後 ATE
  < 軌跡長度的 2%；關鍵幀持續插入，地圖點數維持在門檻之上。
- 錯誤地圖注入：試用期內 PnP 內點比例不足時會丟棄地圖並重新初始化。
- Umeyama 對齊：已知相似變換精確還原。
- TUM freiburg1_xyz：`anchora_run` 輸出軌跡，`anchora_eval` 計算 ATE、RPE 與覆蓋率。

## 參考文獻

- Lepetit, Moreno-Noguer & Fua, "EPnP: An Accurate O(n) Solution to the PnP Problem", IJCV 2009。
- Terzakis & Lourakis, "A Consistently Fast and Globally Optimal Solution to the Perspective-n-Point Problem", ECCV 2020（SQPnP）。
- Fischler & Bolles, "Random Sample Consensus", CACM 1981。
- Umeyama, "Least-Squares Estimation of Transformation Parameters Between Two Point Patterns", TPAMI 1991。
- Sturm et al., "A Benchmark for the Evaluation of RGB-D SLAM Systems", IROS 2012（ATE / RPE 的定義）。
- Nistér, Naroditsky & Bergen, "Visual Odometry", CVPR 2004（關鍵幀式里程計的基本架構）。
- Hartley & Zisserman《Multiple View Geometry》第 12 章（三角化）。
