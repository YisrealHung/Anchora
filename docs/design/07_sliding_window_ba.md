# 設計說明 07：滑動視窗 BA 與邊緣化

狀態：已實作（階段 5）。單台 RGB-D（沒有 IMU 與輪子）自 2026-12-29 起改用[固定的舊關鍵幀](22_fixed_keyframes.md)，不做邊緣化；其他組合仍照本文。
依據：下列公開文獻；未參考任何 GPL 專案原始碼。

## 目標

階段 4 的位姿只由 PnP 逐幀求得，地圖點只做一次兩視圖三角化，誤差會不斷累積（TUM fr1_xyz：
RPE 旋轉 1.3–2.8°/s，段內尺度漂移）。本階段在每次插入關鍵幀時，對視窗內所有關鍵幀位姿與
地圖點做 bundle adjustment；關鍵幀離開視窗時，用 Schur 補把它的資訊轉成「先驗」保留下來，
而不是直接丟掉。

## 相依元件

Ceres Solver 2.2（BSD-3），vcpkg 以 `default-features: false` + `schur` 安裝：
**不含 SuiteSparse / CXSparse（LGPL/GPL）、不含 LAPACK、不含 METIS**。求解器使用
`DENSE_SCHUR`：地圖點以 Schur 消去後，剩下的相機系統（≤ 10 個關鍵幀 × 6 維）用稠密 Cholesky
（Eigen）求解，完全不需要稀疏矩陣函式庫。

## 變數與參數化

- 關鍵幀位姿：6 維向量 `[ω, t]`，ω 為旋轉向量（angle-axis），表示 cam_from_world。
  旋轉可能到達 π（走廊折返），旋轉向量在那裡會跳號，所以先驗殘差不能直接用向量差，見下方。
- 地圖點：世界座標 3 維。
- 地圖點的**宿主（host）**：第一個觀測到它的關鍵幀（`first_keyframe`，三角化時即已決定）。

## 殘差

- **重投影殘差**：r = f · (π(R X + t) − x_obs)，單位為像素，π 為正規化投影。Huber 損失，δ = `huber_px`。
  雅可比以 Ceres 自動微分求得。
- **邊緣化先驗**：r = J_p d + r₀，d = [log(R R₀ᵀ), t − t₀]，x₀ = [ω₀, t₀] 為邊緣化當下的線性化點（2026-12-24 起，原為 x − x₀）。

## 規範（gauge）自由度

單目 BA 有 7 個自由度不可觀（位置 3、旋轉 3、尺度 1）。
- 尚未發生邊緣化時：固定初始化的兩個關鍵幀（第一個 = 世界原點，第二個決定尺度）。
- **視窗在自己附近的座標裡求解**（2026-12-27 起）：t = −Rc，離原點 c 很遠時，一點點轉動就伴隨很大的 t。
  先驗忽略的二次項因此會推動整個視窗，在 40 m 處可達數十公分。所以求解前把原點移到最新關鍵幀附近（超過 1 m 才移），寫回時再換回世界座標。
- 邊緣化之後：先驗攜帶了「相對於被固定 / 被邊緣化變數」的資訊，已經能錨定規範，
  不再額外固定任何變數。初始化的兩個關鍵幀在離開視窗前仍保持固定。

## 每次插入關鍵幀時的 BA

1. 殘差集合：視窗內每個關鍵幀的每個觀測，只要對應的地圖點存在：
   - 只使用「尚未納入先驗」的觀測（關鍵幀索引 > `marginalized_until`，見下）。
   - 地圖點可變；視窗內可用觀測少於 2 次的點本次固定（深度不可觀，會讓 Schur 的 3×3 區塊奇異）。
2. Ceres：`DENSE_SCHUR`、Levenberg–Marquardt、最多 `max_iterations` 次迭代。
3. 寫回位姿與地圖點；目前幀的位姿 = 剛插入的關鍵幀在 BA 後的位姿。
4. BA 後重投影誤差 > `outlier_px` 的觀測從該關鍵幀刪除；在視窗內剩不到 2 個觀測的非凍結點
   會在下次 BA 時被固定。

## 邊緣化（關鍵幀離開視窗時）

離開的關鍵幀 k（視窗最舊者）：

1. **要邊緣化的變數 m**：關鍵幀 k 的位姿（若不是固定的）＋ 關鍵幀 k 仍有可用觀測的所有地圖點
   （k 是視窗中最舊的關鍵幀，所以它就是這些點在視窗內的宿主）。
2. **相關殘差**：這些地圖點在視窗內所有關鍵幀的可用重投影殘差，以及目前的先驗。
3. 在目前估計值（線性化點）逐一計算每個殘差的 r 與雅可比（位姿 2×6、點 2×3），Huber 以 IRLS 權重
   w = ρ'(‖r‖²) 處理。每個殘差只連到一個位姿和一個點，因此資訊矩陣按區塊累加：
   點的 3×3 區塊 H_ll、位姿的 6×6 區塊、以及位姿–點的 6×3 耦合區塊；先驗則加到位姿區塊上。
4. **Schur 補**，分兩步：
   - 逐點消去：H_pp' −= H_pl H_ll⁻¹ H_lp'，b_p −= H_pl H_ll⁻¹ b_l（3×3 反矩陣，點與點之間不耦合）；
   - 得到視窗內所有可變位姿的系統（≤ 6 × 視窗大小）後，再消去離開的位姿（6×6，LDLT）。

   第一版用 `Problem::Evaluate` 取出稠密雅可比再整體求 H。合成測試中宿主點約 2000 個時，
   雅可比約 40000 × 6000（約 1.9 GB），邊緣化無法完成。逐區塊累加後，記憶體與時間都只與點數
   成線性關係，同一個 240 幀的合成測試從無法完成降到 3.4 秒（含所有 BA 與邊緣化）。
5. **先驗因子**：H' = V S Vᵀ，捨去 ≤ 1e-8·max(S) 的特徵值，J_p = √S Vᵀ，r₀ = √S⁻¹ Vᵀ b'，
   x₀ = 保留位姿的目前值。
6. 這些地圖點的 `marginalized_until` 設為目前最新關鍵幀的索引：已用過的觀測進入了先驗，
   不再使用（避免重複計算）。之後的新關鍵幀觀測是新資訊，點會**重新成為可變數**，
   並在下一個宿主離開時再被邊緣化一次。

   第一版把這些點永久「凍結」（位置固定、仍供 PnP 使用）。TUM 驗證發現邊緣化反而比直接丟棄
   舊關鍵幀更差：fr1_xyz 的軌跡很長，大量凍結點的誤差被永久固定在系統裡。改成上述做法後，
   邊緣化的 ATE 與 RPE 平移都優於直接丟棄（見 docs/validation/2026-10-27_tum_fr1_xyz_ba.md）。

先驗只涵蓋關鍵幀位姿（不含地圖點），維度 ≤ 6 × (視窗大小 − 1)，因此先驗因子很小。
這是因為「被邊緣化的關鍵幀」上的地圖點都以它為宿主，一起被邊緣化，不會在其他地圖點之間產生填充（fill-in）。

## 地圖點生命週期（相對階段 4 的調整）

階段 4 在前端軌跡結束時立刻刪除地圖點。BA 需要它在視窗內關鍵幀的觀測，所以改為：
軌跡結束的點不再參與 PnP，但只要視窗內還有它尚未納入先驗的觀測就保留；否則刪除。

## 參數（`BaConfig`，屬於 `OdometryConfig`）

| 參數 | 預設 | 說明 |
| --- | --- | --- |
| enable_ba | true | 關閉時不做 BA（用於比較） |
| ba_huber_px | 2.0 | Huber 損失門檻 |
| ba_max_iterations | 10 | 每次 BA 的 LM 迭代上限 |
| ba_outlier_px | 4.0 | BA 後刪除觀測的門檻 |
| enable_marginalization | true | 關閉時離開視窗的關鍵幀直接丟棄，改為固定視窗最舊的兩個關鍵幀（用於比較） |

（YAML 鍵名如上；程式中位於 `OdometryConfig::ba`。）

## 驗證

- 合成序列：BA 後 ATE 應明顯低於無 BA；加入邊緣化後的尺度漂移應小於「直接丟棄」。
- 邊緣化正確性：在小問題上，「完整 BA 的解」與「先邊緣化再對剩餘變數求解的解」在線性化點附近一致
  （Schur 補的定義）；並檢查先驗的 H 為半正定、零空間維度符合規範自由度。
- TUM freiburg1_xyz：與階段 4 比較 ATE、RPE、Sim(3) 尺度、追蹤失敗次數與每幀耗時。

## 已知限制

- 沒有使用 First-Estimate Jacobians：先驗在線性化點固定，但之後的殘差在新的估計值上線性化，
  理論上可能引入少量不一致的資訊。
- 階段 5 的 BA 在插入關鍵幀的那一幀同步執行（20–40 ms）；階段 6 已改為背景執行緒（設計說明 08）。

## 參考文獻

- Triggs, McLauchlan, Hartley & Fitzgibbon, "Bundle Adjustment — A Modern Synthesis", 2000。
- Sibley, Matthies & Sukhatme, "Sliding Window Filter with Application to Planetary Landing", JFR 2010。
- Leutenegger et al., "Keyframe-Based Visual–Inertial Odometry Using Nonlinear Optimization", IJRR 2015。
- Engel, Koltun & Cremers, "Direct Sparse Odometry", TPAMI 2018（以宿主幀組織地圖點、邊緣化時一併移除的想法，論文第 IV 節）。
- Usenko et al., "Visual-Inertial Mapping with Non-Linear Factor Recovery", RA-L 2020（Basalt）。
- Agarwal, Mierle et al., Ceres Solver 文件（DENSE_SCHUR、CostFunction）。
- Holland & Welsch, "Robust Regression Using Iteratively Reweighted Least-Squares", 1977（IRLS）。
- Huber, "Robust Estimation of a Location Parameter", 1964。
