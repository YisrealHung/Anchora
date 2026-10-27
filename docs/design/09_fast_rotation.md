# 設計說明 09：快速旋轉 — 運動預測與 rolling shutter 補償

狀態：已實作
依據：下列公開文獻；未參考任何 GPL 專案原始碼。

## 問題診斷（TUM freiburg1_rpy）

階段 6 之後 fr1_rpy 仍斷線 5 次。把每次斷線前 6 幀的前端統計、PnP 統計與真值角速度並列
（`docs/validation/2026-10-27_tum_fr1_rpy_rotation.md`）：

- 斷線前真實角速度 **60–140 °/s**，每幀光流 10–35 px。
- **前端**：前後向檢查失敗每幀 30–66 條、對極 RANSAC 剔除 10–35 條，軌跡平均只活 8 幀（fr1_xyz 為 18.5 幀）。
- **PnP**：即使前端幾乎沒有流失（例如第 670–676 幀），內點比例也只有 50–60%。
  fr1 的彩色相機是 rolling shutter：一幀由上到下逐列曝光。角速度 100 °/s、讀出時間 20 ms 時，
  畫面上下兩端相差約 2°，在 f ≈ 517 px 下約 18 px，遠大於 3 px 的 PnP 門檻。同樣的扭曲也讓
  前端的對極約束失效，造成大量 RANSAC 剔除。

兩個問題都和「已知的旋轉運動」有關，因此用同一個運動估計解決。

## 運動先驗（MotionPrior）

- 里程計每得到一個位姿，就用前後兩幀的位姿估計相機座標系下的角速度：
  R_wc(t₁) = R_wc(t₀)·Exp(ω·Δt)，ω = Log(R_wc(t₀)ᵀ R_wc(t₁)) / Δt。
- 假設角速度在相鄰幀之間大致不變，下一幀使用同一個 ω。
- 傳給前端：`tracker.setMotionPrior({ω, valid})`。初始化完成前沒有先驗，行為與之前相同。

只預測旋轉、不預測平移：手持相機的光流主要來自旋轉，旋轉造成的位移與深度無關，
不需要地圖就能逐點預測。

## A. KLT 運動預測

相機在 Δt 內轉了 Exp(ωΔt)，同一個方向的視線在新相機座標中變成 b₁ = Exp(−ωΔt)·b₀。
每個舊特徵點：像素 → 相機模型反投影 → 旋轉 → 投影，得到預測位置，作為 KLT 的初始位置
（`OPTFLOW_USE_INITIAL_FLOW`）。金字塔 KLT 只需修正「預測誤差」而不是整段光流，
大幅運動下比較不會收斂到錯誤位置。反向檢查以原本的點為初值，判斷標準不變。

## B. Rolling shutter 補償

- 第 v 列的曝光時間相對於幀中心：t_v = (v − (H−1)/2) / H × T_readout。
- 該列看到的視線 b_v 屬於時刻 t_v 的相機；換到幀中心時刻的相機：b_mid = Exp(ω·t_v)·b_v。
- 前端輸出的正規化座標改為 b_mid 的 x/z。之後的對極 RANSAC、初始化、PnP、三角化、BA
  全部自動使用補償後的觀測，不需各自修改。像素座標保持原始值（KLT 與畫面顯示用）。
- 只補償旋轉造成的扭曲：平移在讀出時間內造成的位移相對很小（0.3 m/s × 20 ms = 6 mm）。

### 讀出時間
`T_readout` 是相機的硬體特性，記錄在 rig.yaml：`cameras.<name>.readout_s`（0 = global shutter，不補償）。
應該用 rolling shutter 校正工具量測（例如 Kalibr 的 rolling shutter 相機校正，BSD），
或查感測器規格。TUM fr1 沒有公布，本次以 fr1_rpy 做掃描估計，再用 fr1_desk、fr1_xyz 確認
沒有過度擬合（見驗證紀錄）。

## 介面

```
struct MotionPrior { Eigen::Vector3d angular_velocity; bool valid; };   // rad/s，相機座標
IFeatureTracker::setMotionPrior(const MotionPrior&);
CpuKltTracker::setRollingShutterReadout(double seconds);
MonocularOdometry::motionPrior() const;                                 // 給下一幀
Eigen::Vector3d rollingShutterCorrect(bearing, row, height, readout_s, ω);   // core，可單獨測試
```

## 實作中加入的修正（設計時未預期）

合成旋轉測試暴露了三個問題，修正後才是 fr1_rpy 改善的主因（見驗證紀錄）：

1. 暫定點改為依「覆蓋比例」觸發（設計說明 08 已更新）。
2. PnP 先只用三角化點求位姿，暫定點只作為後備，事後依位姿分類為內點或外點。
3. PnP 最小解算器由 EPnP 改為 SQPnP：幾乎只剩暫定點時（都在同一相機中心附近、深度相同）
   EPnP 退化，SQPnP 不會。

## 驗證結果摘要

fr1_rpy 覆蓋率約 52% → 76%，追蹤失敗約 5 → 2 次；fr1_desk 90.4% → 92%；fr1_xyz 不變。
KLT 預測與 rolling shutter 補償本身在 TUM 上的效果落在重複執行的變動範圍內；
rolling shutter 讀出時間無法由掃描可靠決定（只能排除 ≥ 40 ms），因此 TUM 校正檔不設定。
詳見 `docs/validation/2026-10-27_tum_fr1_rpy_rotation.md`。

## 驗證

- 單元測試：rolling shutter 補償在合成的旋轉 + 逐列曝光觀測上，把視線還原到幀中心時刻；
  KLT 預測在 120 px 的旋轉位移下維持追蹤（沒有預測的對照組會大量流失）；
  角速度估計與已知旋轉一致。
- TUM：fr1_rpy 的斷線次數、覆蓋率、ATE；fr1_xyz、fr1_desk 不退步；讀出時間掃描。

## 參考文獻

- Forssén & Ringaby, "Rectifying Rolling Shutter Video from Hand-held Devices", CVPR 2010（以旋轉模型校正 rolling shutter）。
- Hedborg, Forssén, Felsberg & Ringaby, "Rolling Shutter Bundle Adjustment", CVPR 2012。
- Karpenko, Jacobs, Baek & Levoy, "Digital Video Stabilization and Rolling Shutter Correction using Gyroscopes", Stanford CSTR 2011。
- Hwangbo, Kim & Kanade, "Inertial-Aided KLT Feature Tracking for a Moving Camera", IROS 2009（以旋轉預測 KLT 初值）。
- Bouguet, "Pyramidal Implementation of the Lucas Kanade Feature Tracker", 2000。
