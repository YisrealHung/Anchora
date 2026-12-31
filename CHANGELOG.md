# 版本紀錄

## 未發布

試過的做法與採用、放棄的原因，見 [研究總表](docs/validation/2026-12-29_research_overview.md)。

- **2–4 台相機更準也更快**（沒有 IMU 與輪子時）：和單台一樣使用固定的舊關鍵幀與每幀找回中斷的點，並改用自己的光流（`klt_method: own`）、
  用最初的影像校正（`first_patch_half`）、限制軌跡總數（`limit_tracks`）。模擬資料上即時誤差平均約是原本的一半。
  單台不換光流，因為有一條路線會接受錯誤的迴路。見 [比較](docs/validation/2026-12-31_rig_backend_and_flow.md)。
- 修正：相機靠近或遠離之後，找不到原本看過的點（`local_map_matching`）。
- 找角點分給多個核心，單台、兩台與單目的每幀時間縮短，結果逐位元相同。
- 自己寫程式呼叫時，前端與後端的預設值用 `rgbdFrontendConfig(相機數, 有沒有 IMU 或輪子)` 與 `rgbdOdometryConfig(…)` 取得。
- **支援 1–4 台雙目相機**：從左右影像算出特徵點的深度，其餘流程與 RGB-D 相同。只用模擬驗證過。見 [設計說明 23](docs/design/23_stereo.md)。
- **修正：一個落在相機後方的點會讓整次視窗最佳化作廢**（多台相機），或把位姿帶偏 1–2 公分（單台）。現在會先剔除這種觀測。
- 多台相機也使用專用的視窗求解器，最佳解和 Ceres 相同。
- 三台以上時每台最多 140 個特徵（原本 200），並關掉 OpenCV 自己的執行緒（`cv::setNumThreads(1)`），避免互相搶核心。
  原本的設定追不上 30 Hz。見 [1–4 台相機的模擬比較](docs/validation/2026-12-31_multi_camera_simulation.md)。
- 雙目找對應的計算改用整數，結果逐位元相同，速度較快。
- **單台 RGB-D（沒有接 IMU 與輪子）換了後端**：離開視窗的關鍵幀以固定位姿繼續支撐視窗（`fixed_older_keyframes`）、
  每幀找回軌跡已中斷的點（`local_map_matching`）、專用的視窗求解器（`ba_fast_solver`）。三條沒調過參數的 TUM，
  即時誤差平均是原本的 0.63 倍；`fr1_room` 沒有明顯改善。每幀平均由約 10 ms 增為 13–14 ms。要回到原本的做法，把這三個參數都設為 `false`。單目、有 IMU 或輪子時不變。
  見 [設計說明 22](docs/design/22_fixed_keyframes.md) 、[比較紀錄](docs/validation/2026-12-29_fixed_keyframes.md) 與 [新預設值的驗證](docs/validation/2026-12-29_new_defaults.md)。
- 自己寫程式呼叫時，單台 RGB-D 的預設值要用 `rgbdOdometryConfig()` 取得，並呼叫 `tracker.setKeepKeypoints(odometry.usesLocalMap())`；`OdometryConfig{}` 維持原本的做法。
- 移除用 ORB 描述子追蹤的選項（`tracker`、`--tracker`、前端設定的 `orb_*`）：六條 TUM 的即時誤差都比光流差，跟丟與速度也沒有優勢。
  光流的結果不變；關鍵幀的 ORB 特徵照舊。前端設定檔若寫了這些參數，要刪掉，否則會回報不認得的參數。
  見 [設計說明 21](docs/design/21_orb_tracker.md)。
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
