# 版本紀錄

## 未發布

- 單台 RGB-D 可選的後端改動，預設關閉、結果不變：離開視窗的關鍵幀以固定位姿繼續支撐視窗（`fixed_older_keyframes`）、
  每幀找回軌跡已中斷的點（`local_map_matching`）、專用的視窗求解器（`ba_fast_solver`）。三個一起開時，三條沒調過參數的 TUM
  即時誤差是 0.63 倍（光流）與 0.52 倍（ORB）；ORB 每幀時間的 p95 略超過上限，`fr1_room` 沒有改善，所以預設不變。
  見 [設計說明 22](docs/design/22_fixed_keyframes.md) 與 [比較紀錄](docs/validation/2026-12-29_fixed_keyframes.md)。
- 每幀的追蹤方法可以選：光流（`tracker: klt`，預設，結果不變）或 ORB 描述子（`tracker: orb` 或 `--tracker orb`，只支援 RGB-D）。
  ORB 可以接回中斷幾幀的點，但即時誤差是光流的 1.1–2.0 倍，也無法確定急轉彎較少跟丟，所以預設不變。
  見 [設計說明 21](docs/design/21_orb_tracker.md) 與 [比較紀錄](docs/validation/2026-12-28_orb_tracker.md)。
- 單台 RGB-D 的特徵數由 200 增為 800，最小間距由 15 改為 7 px：急轉彎較不容易跟丟，每幀約多 3–7 ms。
  單目與多台 RGB-D 不變。較慢的電腦可在 `config/frontend.yaml` 改回 200 與 15。
  見 [TUM 六條 A/B](docs/validation/2026-12-28_more_features_tum6.md) 與
  [速度比較](docs/validation/2026-12-28_more_features_default.md)。

## v0.9.0（2026-12-27，預覽版）

第一個有版本號的發布。測試結果與未達標項目見 [測試總報告](docs/validation/2026-12-27_test_report_v0.9.0.md)。

**主要功能**

- 1 台 RGB-D 的即時里程計：迴路閉合、重新定位、地圖合併、全域 BA。

**實驗性功能**（沒有多台相機或輪子的實機資料）

- 1–4 台硬體同步的 RGB-D 相機，可加 IMU。
- 輪式里程計，可和任何相機數量、IMU 搭配。
- ROS 2 Jazzy 節點（`ros2/anchora_ros`）。
- Gazebo 模擬場景與評測工具（`sim/`）。

**和上一個提交（`0225765`）相比**

- 新增不會跳動的連續位姿（`--continuous-trajectory`，ROS 的 `odom`）。
- 離原點遠時，視窗最佳化不再讓整個視窗平移數十公分。
- 全黑影像不再被當成「停住」，改由 IMU 或輪子接續。
- 重複的圖案不再讓迴路對錯位置；跟丟後接回舊地圖時，會比較各個候選位置。
- `--realtime` 提前讀取影像，並顯示落後相機多少。

**已知限制**

- 大場景的即時誤差仍大：真實超市（146 m）約 1.9 m。
- ROS 2 節點接 4 台相機時，測試電腦跟不上，會大量丟幀。
- 關燈又沒有 IMU 時，曾出現 1 次錯誤迴路。
- 沒有做過長時間連續執行的測試。
