# 設計說明 22：固定的舊關鍵幀與區域地圖比對

狀態：已實作。**1–4 台 RGB-D 或雙目、沒有接 IMU 與輪子時預設開啟**（單台 2026-12-29 起，多台 2026-12-31 起）；接了 IMU 或輪子時預設關閉，因為還沒有量過。
單目會忽略後兩個開關。
依據：下列公開論文；未參考任何 GPL 專案原始碼。
實測：[固定的舊關鍵幀](../validation/2026-12-29_fixed_keyframes.md)、[多台相機](../validation/2026-12-31_rig_backend_and_flow.md)。

## 為什麼

視窗只有 10 個關鍵幀。離開視窗的關鍵幀被折進先驗（邊緣化），它們看過的點之後就和舊位置斷開，`fr3` 閉合前的漂移因此較大。
在論文版上逐項拆掉元件後，影響最大的是「看過同一批點的舊關鍵幀，位姿固定、觀測照算」，其次是「每幀和區域地圖比對」
（[後端拆解](../validation/2026-12-29_backend_ablation.md)）。

## 開關

要關閉時，寫在里程計設定檔，用 `--odometry-config`（ROS 2 節點用參數 `odometry_config`）指定：

```yaml
ba_fast_solver: false
fixed_older_keyframes: false
local_map_matching: false
```

| 開關 | 作用 |
| --- | --- |
| `ba_fast_solver` | 視窗最佳化改用專用的求解器，成本函數相同。單台與多台相機都可用，含單目 |
| `fixed_older_keyframes` | 舊關鍵幀以固定位姿參與視窗最佳化，取代邊緣化（此時 `enable_marginalization` 沒有作用） |
| `local_map_matching` | 每幀尋找軌跡已中斷的點，找到就接回原來的點 |

**三個一起開才有正式比較過。** 只加後兩項、不加快速求解器時，`fr1_desk` 的光流在單次開發測試中反而變差。

自己寫程式呼叫時，用 `rgbdOdometryConfig()` 取得預設值（`OdometryConfig{}` 仍是全關），並在 `setCamera` 之後加一行 `tracker->setKeepKeypoints(odometry.usesLocalMap())`，否則找不到任何點。
`anchora_run` 與 ROS 2 節點已經加好。

## 一、固定的舊關鍵幀

- 關鍵幀離開視窗時，把它對地圖點的觀測（位置與深度）記在那些點上（`recordViews`）。
- 視窗最佳化時，每個點最多取 10 筆舊觀測，依時間平均挑選，一定包含最早的一筆。位姿用當時最新的（迴路修正後也跟著移動），但不最佳化。
- 舊觀測少於 60 筆時，另外固定視窗中最舊的關鍵幀，否則整個視窗沒有依靠。
- 最佳化後誤差超過 `ba_outlier_px` 的舊觀測會刪掉。

## 二、區域地圖比對（`src/odometry/local_map.cpp`）

1. **記住外觀**：每幀記下使用中的點最後的描述子、層級、方向與距離。軌跡結束後，點移到「退役」清單，最多 60000 個，超過先丟最舊的。
   退役的點相對於一個關鍵幀保存，地圖移動時跟著走。
2. **挑候選**：退役的點與視窗內這一幀沒追到的點，只留距離、方向和當時相近的。
3. **搜尋**：軌跡先解出位姿，在投影位置 8 px 內比對；軌跡解不出位姿時，改在預測位姿的 30 px 內找，再用 RANSAC 解。
   漢明距離 ≤ 80、要 ≤ 次佳的 0.9 倍，深度也要相符。
4. **合併位姿**：軌跡與找回的點一起重新求解；內點沒有變多就不採用。
5. **判斷跟丟**：軌跡的內點不足，但有 20 個以上找回的點支持時，不算跟丟。
6. **接回**：找回的點和現在的軌跡位置相差在 2 cm + 深度的 2 % 內，就合併成一個點，保留舊位置與所有舊觀測。
   第一項因此能連到更早的關鍵幀。

光流在特徵的位置另算描述子（只有第 0 層）。軌跡本身不變。

**靠近或遠離之後**：第 0 層的描述子只認得差不多的距離。預期的點原本在較遠處看過時，把目前影像縮小到第 3 或第 6 層，
在它附近的特徵位置重算描述子再比對。合成測試由 3 m 靠近到 1.9 m，找回的點由 44 增為 95 個。

**多台相機**：每台各自比對自己看過的點，平行執行；找回的點合在一起，用 `solveRigPnp` 重新求位姿。
別台相機建立的點不在這裡比對，由 ORB 地標負責。

重新定錨時地圖會重建，但仍在同一個座標系：先把視窗的點退役，位姿所依據的那些點再接回來。

## 三、專用的視窗求解器（`WindowSolver`）

Levenberg-Marquardt，導數用解析式；每個點用自己的 3×3 區塊消去，剩下的 60 個位姿未知數用稠密 Cholesky 解。
支援的項目和 Ceres 版相同：重投影、深度（各有 Huber）、固定或有先驗的地標、邊緣化先驗、固定的舊關鍵幀。多台相機時，每個觀測再乘上該相機固定的安裝位置，未知數仍然只有一個車體位姿。
負載下每次由約 100–135 ms 降到 16–22 ms，結果比較快回到追蹤端。

## 限制

- IMU、輪式里程計、單目（只有求解器適用）沒有用真實資料測過；多台相機只用模擬資料測過。單台的三個開關只測過全關與全開。
- **錯誤的迴路比較不容易把地圖拉歪**，因為舊觀測會推翻它；但正確的迴路之後，ORB 也會在約 60 幀內退回幾公分。
- 退役的觀測保留原來的編號。同一點換了軌跡後，全域 BA 仍把前後兩段當成兩個點，和關閉時一樣。
- 光流在 `fr1_room` 沒有改善，波動變大。

## 測試

- `TheFastSolverFindsTheOptimumOfCeres`：八種組合，和 Ceres 的最佳解相同。
- `OlderKeyframesHoldTheWindow`：整個視窗偏 6 cm，只有舊關鍵幀能拉回來；錯的舊觀測會被挑出。
- `TheLocalMapFindsPointsAgainUnderTheirNewTracks`：來回走一趟，回程的點接回舊點；換了紋理就不接。
- `ReanchoringStoresTheObservationsOfAKeyframeOnce`：重新定錨時，觀測只存一次。
- `KeepingTheKeypointsDoesNotChangeTheTracks`、`TheFixedKeyframeSwitchesAreOnForRgbdCamerasAlone`。
- `TheLocalMapFindsPointsAgainFromMuchCloser`：靠近後仍找得到。
- `RigLocalMap.EveryCameraFindsItsPointsAgain`：兩台相機各自找回自己的點，其中一台全黑時另一台照常。

把測試用的 `OdometryConfig{}` 也改成全開時，`RgbdDoesNotCloseALoopAtAPlaceThatOnlyLooksAlike` 會失敗。它故意關掉迴路檢查，要求錯誤的迴路把地圖拉歪；
舊觀測推翻了那個迴路，前提不成立。這個測試檢查的是迴路檢查本身，所以維持全關。

## 參考文獻

- R. Mur-Artal, J. M. M. Montiel, J. D. Tardós, "ORB-SLAM: A Versatile and Accurate Monocular SLAM System," IEEE T-RO 2015
- R. Mur-Artal, J. D. Tardós, "ORB-SLAM2: An Open-Source SLAM System for Monocular, Stereo and RGB-D Cameras," IEEE T-RO 2017
- C. Campos et al., "ORB-SLAM3: An Accurate Open-Source Library for Visual, Visual-Inertial and Multi-Map SLAM," IEEE T-RO 2021
- B. Triggs et al., "Bundle Adjustment — A Modern Synthesis," 2000（逐點消去）
