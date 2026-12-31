# 設計說明 04：前端特徵追蹤

狀態：已實作（階段 2）
依據：下列公開文獻；未參考任何 GPL 專案原始碼。

## 目標

每一幀輸出一組帶 ID 的特徵點軌跡，供階段 3 之後的初始化、PnP 與 BA 使用。

- 特徵均勻分布在整張影像（幾何估計的條件數較好）。
- 同一個實體點在連續幀中維持同一個 ID。
- 錯誤的對應在進入後端之前就被剔除。
- 在 x86 單核心上，640×480 每幀前端處理 < 10 ms（階段 6 的總預算是 20 ms）。

## 介面

```
class IFeatureTracker {
  TrackedFrame track(const ImageFrame& frame);   // 依序呼叫，每幀一次
};
```

`TrackedFrame` 包含：時間戳、每個特徵的 `{id, 像素座標, 正規化座標, 年齡(已追蹤幀數)}`、
以及統計數字（追蹤成功、前後向檢查剔除、RANSAC 剔除、新偵測、各階段耗時）。

`CpuKltTracker`（光流）是目前唯一的實作；曾有的 ORB 描述子追蹤已移除，見[設計說明 21](21_orb_tracker.md)。之後 ARM（NEON）與 GPU（CUDA）版本實作同一介面，
上層程式不需要改動（開發報告「運算層」）。

## 處理流程（每幀）

1. **前處理**：轉灰階；可選 CLAHE（對抗 webcam 自動曝光造成的亮度變化）。
2. **影像金字塔**：每幀只建立一次（`buildOpticalFlowPyramid`），本幀當「目前」，
   下一幀時直接當「前一幀」重用。
3. **正向追蹤**：金字塔 Lucas–Kanade，前一幀 → 目前幀。
4. **反向檢查**：目前幀 → 前一幀再追一次，回到起點的距離 > `fb_threshold_px`（預設 1.0）
   即剔除。這能有效抓到遮擋、重複紋理、出畫面等造成的錯誤追蹤。
   - **全黑影像**（`min_track_correlation`）：純雜訊也追得到，前後向檢查照樣通過，PnP 會以為相機停住。
     所以再比對追蹤視窗在前後兩幀的相關性；中位數低於門檻就不輸出任何特徵，直到下一幀確認為止。
     純雜訊約 0.11–0.14，幾乎全白的牆 0.21–0.25（訊號弱但合起來仍算得出位移，要留著），一般影像 0.9 以上。
     只在有 IMU 或多台相機時啟用；單台又沒有 IMU 時，丟掉特徵只會跟丟。
5. **幾何外點剔除**：
   - 有相機模型時：用 `CameraModel::unprojectNormalized` 把兩幀的點轉成正規化座標，
     以 RANSAC 估計本質矩陣 E，殘差門檻 = `ransac_threshold_px / fx`。
   - 沒有相機模型時（未校正的快速測試）：在像素座標上以 RANSAC 估計基礎矩陣 F。
   - 退化情況：中位數光流 < `min_flow_for_ransac_px`（預設 0.5 px，幾乎靜止）或點數 < 8 時跳過，
     因為此時 E/F 無法被可靠估計，硬做反而會誤刪好點；前後向檢查仍然有效。
   - 安全閥：RANSAC 若判定超過 `max_ransac_reject_ratio`（預設 0.5）的點為外點，視為退化估計
     （例如整個畫面是平面時 F 不唯一），本幀不套用剔除，並在統計中標記。前後向檢查之後的
     真實外點比例極少超過一半。
   - 迭代上限 `ransac_max_iterations`（預設 250）：這一步只負責剔除明顯外點，後面的 PnP 與 BA
     本身有穩健估計，所以以上限換取可預期的最壞情況耗時（原本 1000 次時單幀可達 7 ms）。
6. **補點**：影像切成 `grid_cols × grid_rows` 個格子，每格目標數 = `max_features / 格數`。
   對特徵不足的格子補偵測，新點與既有點的距離至少 `min_distance_px`。
   偵測是最耗時的一步，所以不是每幀都做：追蹤中的點少於 `redetect_ratio × max_features`
   （預設 85%）、或距上次偵測已 `redetect_max_interval` 幀（預設 5，讓逐漸變空的格子也會補上）時才偵測。

## 自己的光流、最初影像校正與軌跡上限

多台相機、沒有 IMU 與輪子時預設開啟，其他情況關閉（[比較](../validation/2026-12-31_rig_backend_and_flow.md)）。

- **自己的光流**（`klt_method: own`，`patch_flow.cpp`）：反向組合的 Lucas–Kanade，用 SIMD 計算。
  大視窗 24×11 個像素（每隔一列取一列，涵蓋 24×21），小視窗 8×9，梯度只算一次，不必建立整張梯度影像。
  步驟與檢查和原本相同，精度差不多，時間約一半。
- **最初影像校正**（`first_patch_half: 9`，`first_patch.cpp`）：逐幀追蹤的小誤差會累積，點會慢慢滑走。
  每個點記住第一次看到時周圍 19×19 的影像，每幀再和它對一次：先沿用上次的變形，只修正 9×9 範圍的位移；
  不夠像（相關 < 0.97）才重新估計仿射變形與亮度。修正超過 1 px 或相關 < 0.8 就不採用，連續 3 次後改記現在的影像。
- **軌跡上限**（`limit_tracks: true`）：格子的配額只管補點，點移動後會擠在一起。往後看的相機最明顯，全部往中間擠，邊緣又一直補。
  總數超過 `max_features` 時，從最擠的格子刪掉最年輕的軌跡。

## 網格角點偵測（自行實作的 Shi–Tomasi 選點）

1. 對整張影像計算最小特徵值響應 R（`cornerMinEigenVal`，Shi & Tomasi 1994）。
2. 門檻 = max(`quality_level` × 全圖最大響應, `min_response`)。用**全圖**最大值而不是格內最大值，
   這樣沒有紋理的格子（白牆、天空）不會被迫挑出雜訊點。
3. 3×3 非極大值抑制（R 等於其膨脹結果的位置）。
4. 每個格子內把候選點依響應由大到小排序，貪婪地挑選，跳過距離既有點或已選點
   小於 `min_distance_px` 的候選。
5. 新點以 `cornerSubPix` 做次像素精修。精修位移 > 1 px 或落到邊界外時保留整數位置：
   在角點不明顯的紋理上，精修可能漂移數個像素，破壞最小間距與邊界條件。

每格配額 = ⌊max_features / 格數⌋，總數不超過 max_features。

**增量計算**：通常只有少數格子需要補點，所以響應只在這些格子（各向外擴 4 px）上計算。
門檻用的全圖最大響應會被快取，只在超過一半格子需要補點、或每 30 幀時重新對全圖計算。
實測（i5-8300H，640×480）偵測時間由 5.4 ms 降到約 0.9 ms。

**多核心**：全圖響應分成 12 條、各格的候選點也分開算，再依序挑選，結果逐位元相同。三台以上時每台相機只用一個執行緒，不分。

與 OpenCV `goodFeaturesToTrack` 的差異：網格配額、全圖門檻、增量計算，以及與既有軌跡一起做距離抑制。

## 參數（`FrontendConfig`，預設值針對 640×480）

| 參數 | 預設 | 說明 |
| --- | --- | --- |
| max_features | 單台 RGB-D 800；單目與兩台 200；三台以上每台 140 | 全圖目標特徵數。200 個時，急轉彎中有深度的特徵太少，會跟丟（`docs/validation/2026-12-28_more_features_tum6.md`） |
| grid_cols × grid_rows | 8 × 6 | 配額網格 |
| min_distance_px | 單台 RGB-D 7；單目、多台 RGB-D 15 | 特徵最小間距。要和 `max_features` 一起改，否則放不下更多特徵 |
| quality_level | 0.01 | 相對全圖最大響應 |
| min_response | 1e-5 | 絕對下限 |
| border_px | 8 | 邊界內縮 |
| klt_window | 21（單目 41） | LK 視窗邊長 |
| klt_refine_window | 9（單目 0 = 關閉） | 第二次 LK 的小視窗，消除背景對深度邊緣特徵的拉扯（`docs/validation/2026-12-25_klt_window_bias.md`） |
| klt_refine_min_tracks | 140 | 剩下的一致軌跡不少於此數時，才剔除大小視窗結果不一致的軌跡 |
| klt_levels | 3（單目 4） | 金字塔層數（不含原圖） |
| klt_iterations / klt_epsilon | 30 / 0.01 | LK 收斂條件 |
| fb_threshold_px | 1.0（單目 2.0） | 前後向誤差上限 |
| min_track_correlation | 0.17 | 追蹤視窗相關性的中位數低於此值，視為全黑影像；0 = 不檢查。適用 `klt_window` 21；感光元件的雜訊若有空間相關性，可能要調高 |
| ransac_threshold_px | 1.0 | 對極幾何殘差上限 |
| ransac_confidence | 0.999 | |
| min_flow_for_ransac_px | 0.5 | 低於此中位數光流就跳過 RANSAC |
| max_ransac_reject_ratio | 0.5 | 剔除比例超過此值視為退化，不套用 |
| ransac_max_iterations | 250 | 對極 RANSAC 迭代上限 |
| redetect_ratio | 0.85 | 追蹤點少於此比例才補偵測 |
| redetect_max_interval | 5 | 最多隔幾幀一定補偵測一次（1 = 每幀） |
| klt_method | 多台 `own`，其他 `opencv` | `own` 時視窗大小固定，`klt_window` 不改變它 |
| first_patch_half | 多台 9，其他 0 = 關閉 | 最初影像的半徑 |
| first_patch_max_shift_px / first_patch_min_correlation | 1.0 / 0.8 | 校正的上限與最低相關 |
| limit_tracks | 多台 true，其他 false | 軌跡總數不超過 `max_features` |
| use_clahe | false | 局部對比增強，只用於追蹤與偵測；ORB 描述子用原始影像 |

## 已知限制（之後階段處理）

- 魚眼鏡頭超過 90° 的點沒有正規化座標，目前在 RANSAC 前被略過；階段 7 之後改用單位方向向量的對極約束。
- 快速旋轉時 KLT 需要較大的搜尋範圍；之後可用 IMU（階段 8）預測特徵位置作為初值。
- 偵測器目前只有 Shi–Tomasi；`IFeatureTracker` 介面保留替換成 FAST 或學習式特徵的空間。

## 量測結果（階段 2 完成時）

合成 640×480 序列 200 幀（平移 + 旋轉），i5-8300H，Release：

| 階段 | 平均耗時 |
| --- | --- |
| 前處理 + 金字塔 | 1.1–1.3 ms |
| KLT 正向 + 反向 | 3.0–3.9 ms |
| RANSAC | 0.7–0.9 ms |
| 網格偵測 | 0.8–1.0 ms |
| **合計** | **平均 6–7.7 ms，p95 7.7–10.2 ms** |

追蹤保留率 99.4%。TUM 真實影像上的量測與最慢 5% 幀的分析見
`docs/validation/2026-10-27_rgbd_latency.md`。真實影像（模糊、曝光變化）的數字需用 `anchora_track --headless` 在
EuRoC 或自錄資料上重新量測。

## 驗證

- 單元測試：合成紋理影像做已知次像素平移，追蹤誤差 < 0.05 px 且 ID 保持不變；
  網格分布與最小間距；無紋理區域不產生特徵；被遮擋區域的特徵被前後向檢查剔除；
  在合成 3D 場景加入 20% 外點時，本質矩陣 RANSAC 的剔除率與誤刪率。
- 工具 `anchora_track`：webcam 或 EuRoC / 錄製資料的即時視覺化與統計，可用 `--headless`
  在資料集上輸出平均追蹤數、軌跡長度與耗時，作為之後調參的基準。

## 參考文獻

- Shi & Tomasi, "Good Features to Track", CVPR 1994。
- Lucas & Kanade, "An Iterative Image Registration Technique with an Application to Stereo Vision", IJCAI 1981。
- Bouguet, "Pyramidal Implementation of the Lucas Kanade Feature Tracker", Intel 技術報告 2000。
- Baker & Matthews, "Lucas-Kanade 20 Years On: A Unifying Framework", IJCV 2004（反向組合）。
- Kalal, Mikolajczyk & Matas, "Forward-Backward Error: Automatic Detection of Tracking Failures", ICPR 2010。
- Fischler & Bolles, "Random Sample Consensus", CACM 1981。
- Nistér, "An Efficient Solution to the Five-Point Relative Pose Problem", TPAMI 2004。
- Hartley, "In Defense of the Eight-Point Algorithm", TPAMI 1997。
- Zuiderveld, "Contrast Limited Adaptive Histogram Equalization", Graphics Gems IV 1994。

**單目的預設不同**（`monocularFrontendConfig()`，`anchora_run --mode mono` 沒給 `--config` 時使用）：視窗 41、4 層、前後向 2.0 px。
快速、模糊的動作（TUM desk 第 196–205 幀，光流 35–48 px/幀）中，原預設有 60% 的軌跡過不了前後向檢查，
單目地圖沒有深度可以補，位姿就掉了；放寬後 desk 不再追丟（`docs/validation/2026-11-02_frontend_klt.md`）。
RGB-D 維持原預設（放寬後 xyz 的 ATE 反而變差）。

