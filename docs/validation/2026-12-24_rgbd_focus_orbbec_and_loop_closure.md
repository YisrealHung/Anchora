# 開發與驗證報告：Anchora 聚焦 RGB-D、SE(3) 迴路閉合與 Orbbec Gemini Pro 實機測試

日期：2026-12-24  
環境：Windows 11 + WSL2（Ubuntu 24.04 / 22.04，GCC 13 / GCC 11），遠端錄影機 Raspberry Pi 4（Ubuntu 22.04.5 LTS ARM64，`192.168.1.60`）  
實機硬體：Orbbec / WheelTEC Gemini Pro（偵測型號 `SV1301S_U3`，VID `0x2BC5`，PID `0x0614` / `0x0511`，韌體 `RD3013`）

---

## 1. 策略收斂與專案瘦身（Phase 0）

為避免專案同時維護單目、RGB-D、非同步雙 USB 相機與 XFeat 導致過度膨脹，本次將 Anchora（`myvo/`）重新聚焦：

- **封存舊實驗**：將先前的單目精度實驗與雙非同步 USB 相機（`unsynced_stereo`、`camera_pair`、`stereo_calibrator`、`anchora_simstereo` 等）完整提交封存至 `feature/mono-accuracy` 分支（commit `2af1c54`）。
- **聚焦 `main` 分支**：專注於 **CPU 即時 RGB-D 視覺里程計**（對標 ORB-SLAM3，維持 Apache-2.0 可商用授權、Ceres 不含 SuiteSparse），將 `anchora_run` 預設模式改為 `--mode rgbd`，並補入 `config/rig_tum_fr2.yaml` 與 `config/rig_tum_fr3.yaml`（commit `89f0fc6`）。
- **IMU 評估結論與預留**：實機探測確認手上的 Orbbec `SV1301S_U3` **無內建 IMU**，因此短期全力最佳化純 RGB-D；同時在程式碼中保留 `ImuSample`（`include/anchora/io/imu_sample.hpp`）與 `TumRecorder::writeImu()`，方便未來接入帶 IMU 的相機（如 Gemini 2 / 335 / D435i）。

---

## 2. Orbbec Gemini Pro 硬體探測與跨平台整合

### 2.1 實機規格確認
- Windows 安裝 `SensorDriver_V4.3.0.22.exe` 後，透過 **Orbbec SDK v1.10.37**（MIT + Orbbec 免費商用授權）成功驅動並探測實機：
  - 裝置名稱：`SV1301S_U3`（序號 `AY2MC31012B`，韌體 `RD3013`）
  - 支援感測器：`Color`（640×480 @ 30 FPS）、`Depth`（原始 640×400 @ 30 FPS，可軟體 D2C 對齊至 640×480 彩色像素格，單位 `0.001 m`）、`IR`；**無 Gyro / Accel**。
  - 出廠內參：`fx = fy = 454.7022`，`cx = 325.8848`，`cy = 245.2368`，`D = [0.048074, -0.064394, 0.000346, 0.000289, 0]`。
  - Orbbec SDK v1.10.37 同時提供 Windows x64、Linux x64 與 Linux ARM64 預編譯函式庫。

### 2.2 C++ 與 Python 整合（commits `e32faf0`, `3cc2e53`, `57e22a3`, `0deaefd`, `f4e2d40`）
- **`OrbbecSource`**（`include/anchora/io/orbbec_source.hpp`、`src/io/orbbec_source.cpp`）：以 CMake 選項 `-DANCHORA_WITH_ORBBEC=ON -DORBBEC_SDK_DIR=...` 控制，支援 D2C 對齊、出廠 `factoryRig()` 匯出與可選 IMU 緩衝。
- **`TumRecorder`**（`include/anchora/io/recorder.hpp`、`src/io/recorder.cpp`）：支援錄製標準 TUM RGB-D 格式（`rgb/`、`depth/`、`rgb.txt`、`depth.txt` 與可選 `imu.csv`），並通過單元測試 `TumRecorder.RoundTripsRgbDepthAndImu`。
- **免編譯跨平台錄影腳本**（`scripts/record_orbbec_tum.py`）：以 Python `ctypes` 直接呼叫 `OrbbecSDK.dll` / `libOrbbecSDK.so` + OpenCV，自動匯出 `rig_orbbec.yaml`。

---

## 3. RGB-D 演算法改進與 TUM 基準驗證

### 3.1 RGB-D SE(3) 子地圖對齊與旋轉矩陣修復（commit `72045a7`）
- **問題**：先前 RGB-D 追丟超過 `relocalize_max_frames`（5 幀）後開新段，只靠 `chain()` 猜測起點，未將新段接回舊地圖；且 `alignWithPrevious()` 原本計算新→舊旋轉的公式誤寫為 `R_co * R_cn^T`（正確應為 **`R = R_co^T * R_cn`**），在轉彎場景會產生嚴重偏移。
- **改動**：
  1. `startFromDepth()` 開新段時將舊段 ORB 地標移至 `previous_landmarks_`，交由背景執行緒持續進行 SE(3) 對齊（`scale = 1.0` + 深度一致性檢查 + 3 關鍵幀共識，平移誤差 ≤ 10 cm）。
  2. 修正相對旋轉公式為 `R = R_co^T * R_cn`，並新增涵蓋非單位旋轉的單元測試 `MonocularOdometry.RgbdAlignsNewSegmentWithRotation`（對齊後 SE(3) ATE **2.4 mm** vs 未對齊 998 mm）。

#### TUM `fr1` 決定性 A/B 評測（`synchronous_ba: true`, `ba_num_threads: 1`，整條 SE(3) Refined ATE）

| 序列 | 修改前（`align=off`） | 修改後（SE(3) 對齊） | 改善幅度 | ORB-SLAM3（同環境基準） |
| --- | --- | --- | --- | --- |
| `fr1_xyz` | 1.22 cm | 1.22–1.35 cm | 持平（1 段） | 1.05 cm |
| `fr1_desk` | **32.43 cm** | **2.24 cm** | **−93%（14.5×）** | 1.70 cm |
| `fr1_rpy` | **4.37 cm** | **2.90 cm** | **−34%** | 2.15 cm |

### 3.2 6-DoF SE(3) 位姿圖最佳化與長序列迴路閉合（commits `dd32f1d`, `adc9fb0`）
- **位姿圖最佳化器**（`include/anchora/optimization/pose_graph.hpp`、`src/optimization/pose_graph.cpp`）：
  - 以 Ceres 在 SO(3) × R³ 上最佳化關鍵幀相對位姿邊與迴路邊（含 Huber 核），完全不依賴 SuiteSparse。
  - 自動切換求解器：≤ 120 關鍵幀使用 `DENSE_NORMAL_CHOLESKY`，> 120 關鍵幀使用 O(N) 記憶體的 `CGNR + JACOBI`。
  - 單元測試（`tests/test_pose_graph.cpp`）：
    - 60 關鍵幀圓形迴路（Dense）：漂移 **1.015 m → 0.5 mm**（旋轉 0.063°），耗時 **39.6 ms**。
    - 160 關鍵幀大迴路（CGNR）：漂移 **2.554 m → 0.4 mm**（旋轉 0.086°），耗時 **94.5 ms**。
- **RGB-D 背景迴路偵測與修正**（`monocular_odometry.cpp`）：
  - 於背景地標執行緒每 `loop_every: 3` 個關鍵幀搜尋早於 `loop_min_gap: 40` 個關鍵幀且在 **6 m 空間鄰近範圍內**的舊 ORB 地標，經 SQPnP + 深度一致性驗證 + **2 幀相機中心時間一致性閘門**（避免原點力臂誤差）後，於主執行緒執行位姿圖最佳化並同步修正所有關鍵幀、地圖點與 ORB 地標。

#### TUM `fr3_long_office_household` 實測（2,585 幀、21.5 m 室內繞桌大迴路，預設非同步即時模式）

| 設定 | 迴路閉合次數 | 線上 ATE | Refined ATE | ATE / 路徑長 | 每幀耗時（平均 / p95） |
| --- | --- | --- | --- | --- | --- |
| `loop_closure: false` | 0 | 18.96 cm | **28.95 cm** | 1.31% | 6.5 / 12.6 ms |
| **`loop_closure: true`** | **2**（#2249 修正 62.4 cm；#2451 微調 4.6 cm） | **15.04 cm** | **6.73 cm**（**4.3× 改善**） | **0.30%** | **6.0 / 11.6 ms** |

---

## 4. 樹莓派 4 遠端錄影建置與實機採集調優

在樹莓派 4（`ros2bot@192.168.1.60`，Ubuntu 22.04.5 LTS ARM64）完成免編譯錄影環境建置：

1. **修復 DNS**：於 `/etc/systemd/resolved.conf.d/dns.conf` 設定全域 DNS（`8.8.8.8` / `1.1.1.1`），解決 `Temporary failure resolving 'ports.ubuntu.com'`。
2. **安裝 SDK 與權限**：部署 `OrbbecSDK v1.10.37 ARM64` 至 `~/orbbec_sdk/` 並安裝 `99-obsensor-libusb.rules`。
3. **解決實機錄影 2 個關鍵問題**：
   - **時間戳異常**：`SV1301S_U3` 在 Linux 下的 `ob_frame_time_stamp_us()` 回傳 15 MHz 原始計數（比真實微秒大 15,000 倍），改用系統單調時鐘 `time.monotonic_ns()`。
   - **SD 卡掉幀**：初版單執行緒寫無損 PNG 僅能撐 13–18 FPS（`room_loop` 掉 1,062 幀）；升級為 **RGB JPG（品質 95%）＋深度 16-bit PNG＋3 執行緒並行寫盤**後，300 幀壓測達成 **滿速 30 FPS、`queue=1`、`dropped=0`**。

---

## 5. 實機 50.8 公尺走廊迴路（`room_loop2`）：Anchora vs ORB-SLAM3

使用升級後的樹莓派 4 錄影腳本，手持 Orbbec Gemini Pro 繞行室內與長走廊一圈再回到起點，採集 **`room_loop2`**（3,866 幀、128.5 秒、滿速 30 FPS、411 MB）。

### 5.1 並排對照

| 指標 | Anchora RGB-D（`min_features: 40`） | ORB-SLAM3 RGB-D（無頭隔離編譯） |
| --- | --- | --- |
| 有位姿幀數 / 覆蓋率 | 2,958 / 3,866（**76.5%**） | 3,373 / 3,866（**87.2%**；原寫 95.1% 是把重複的位姿行也算進去，2026-12-25 更正） |
| 關鍵幀數 | 517 | 849 |
| 路徑總長 | （跨段未合併） | **50.79 m** |
| 起終點閉合誤差 | —（回程時舊段地標已被清除） | **0.007 m（7 mm）** |
| 平均每幀耗時 | **7.1 ms**（p95 11.6 ms） | 14.5 ms（中位數 15.4 ms） |
| 連續追蹤表現 | 前段 42.3 s 連續、後段 53.8 s 連續（第 3,077 幀成功重定位） | 走廊折返處同樣失鎖開新地圖，但回程觸發 `*Merge detected` 合併回 Map 0 |

### 5.2 ORB-SLAM3 2D 俯視路徑圖（`room_loop2`）

![ORB-SLAM3 RGB-D Top-Down Path (room_loop2)](images/orbslam3_room_loop2_path.png)

---

## 6. 從實機測試確認的下一步優先改進

1. **RGB-D 預設門檻下修**：針對 640×400 深度圖與真實室內場景，將 RGB-D 模式預設初始化門檻改為 `init_min_features = 40`、`min_pnp_inliers = 20`（`room_loop2` 第 1,272 幀原有 26/41 內點與 100% 深度吻合，不應判失鎖）。
2. **長程跨段地圖合併（對標 ORB-SLAM3 Atlas Merge）**：目前 `align_max_keyframes = 60` 會在走回起點前就清除第一段的 `previous_landmarks_`；改為在 RGB-D 長序列中保留舊段地標並定期比對，即可在折返後把後段地圖精準合併回起點 Map 0。
3. **長迴路全局精修**：在 `fr3_long_office_household` 上，SE(3) 位姿圖已將 ATE 壓至 6.73 cm；後續可評估多迴路邊約束與局部/全局 BA 精修，進一步逼近 ORB-SLAM3（~1–2 cm）。

---

## 7. 本日 `main` 分支提交紀錄

| Commit | 說明 |
| --- | --- |
| `89f0fc6` | Focus main on RGB-D: default `anchora_run` to `rgbd`, add TUM fr2/fr3 rigs |
| `e32faf0` | Add `OrbbecSource` (OrbbecSDK v1), `ImuSample`, and `TumRecorder` for RGB-D |
| `72045a7` | RGB-D SE(3) submap alignment and fix `R_old_new` rotation formula |
| `dd32f1d` | Add RGB-D 6-DoF SE(3) loop closure and Ceres pose graph optimization |
| `3cc2e53` | Add cross-platform Orbbec RGB-D TUM recording script (`ctypes` + OpenCV) |
| `57e22a3` | Fix `rig_orbbec.yaml` schema keys in `record_orbbec_tum.py` |
| `adc9fb0` | Improve RGB-D loop detection: spatial pre-filter and camera-center consistency |
| `0deaefd` | Add headless progress output and clean Ctrl+C handling for Pi 4 recording |
| `f4e2d40` | Speed up Pi 4 RGB-D recording: host clock, RGB JPEG, 3 writer threads |
