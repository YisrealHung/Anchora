# 設計說明 19：Gazebo 模擬與 ROS 2 節點

用途：在沒有多台實體相機的情況下，用大場景、長路線與精確真值，比較 1–4 台 RGB-D（可加 IMU）的里程計精度。
模擬影像不等於真實影像：結果用來比較各組合與找問題，**不代表實機精度**。

環境：Ubuntu 24.04、ROS 2 Jazzy、Gazebo Harmonic（`sim/install_ros.sh`）。

## 流程

```bash
# 建置（WORKSPACE/src/anchora_sim 指向 sim/anchora_sim）
source /opt/ros/jazzy/setup.bash; cd WORKSPACE; colcon build --packages-select anchora_sim; source install/setup.bash
ros2 run anchora_sim make_worlds.py WORLDS
# 錄製，並檢查資料
ros2 launch anchora_sim sim.launch.py worlds:=WORLDS world:=building route:=loop cameras:=4 imu:=true seed:=1 out:=REC
ros2 run anchora_sim check.py REC
# 1–4 台 × 有無 IMU × 5 次，再評分。1、2 台 4 個同時跑；3、4 台一次只跑一個，否則跟不上相機速度
sim/run_accuracy.sh ANCHORA_BUILD ANCHORA_SOURCE REC RUNS
ros2 run anchora_sim evaluate.py REC RUNS
```

不給 `out` 時只開模擬，可以用 `/cmd_vel` 自己開車。

## 機器人

- 差速輪，相機高 0.6 m，依序朝前、後、左、右。640×480、30 Hz、焦距 525。
- `seed` 決定相機安裝的小幅偏移（±2 cm、±3°）、IMU 零偏、輪徑與輪距的誤差（1% 以內）。同一個 `seed` 可完全重現。
- 相機外參直接取自機器人模型，等於假設校正完全正確。

## 場景與路線

| 場景 | 內容 | 路線 |
| --- | --- | --- |
| `depot` | 官方範例倉庫（30 × 15 m），Open Robotics，CC BY 4.0。不放進本專案，由 Gazebo 自行下載 | 64 m，繞貨架一圈 |
| `building` | 自動產生，56 × 40 m：走廊、大廳、兩處外觀相同的房間、整面白牆的轉角、3–6 mm 的門檻與鐵板 | 216 m，含大迴路與反向走回 |
| `building`，`dark` | 同上，只在大廳 | 約 60 m，關燈 1、2、3、5 秒 |

關燈由錄製程式模擬：影像換成接近全黑的雜訊，深度保留（深度相機自己打光）。

## 錄製

- 模擬暫停，每次只前進一張影像的時間，等所有相機都收到才繼續。電腦再慢也不會漏幀，資料與執行速度無關。
- 真值是車體位姿乘上第一台相機的安裝位置，取影像的同一時刻。
- Gazebo 的深度沒有隨距離變大的雜訊，錄製時加上 `0.0015 + 0.0019 z²`（m）。
- 深度只留 6.5 m 以內、單位 2 mm。更細只是多存雜訊，檔案卻大四成。

## 自動檢查（`check.py`）

張數、時間戳、黑畫面、IMU 與真值是否一致，以及**重投影**：把特徵點依深度與真值投影到 3 張之後，再用 KLT 量實際位置。
中位數要小於 0.5 px。這能同時確認內參、外參、座標軸方向與時間對齊。影像中心差半個像素不會在這裡顯現，因此另用相隔 15 張的影像反推中心，和內參差超過 0.3 px 就失敗（只有前後移動的相機看得出來）。

## 即時節點（`ros2/anchora_ros`）

- 只負責收發：訂閱 `/<相機>/image`、`/<相機>/depth_image` 、`/imu` 與 `/wheel_odometry`（後兩者選用），直接呼叫 `RigTracker` 與 `MonocularOdometry`，發布位姿與 TF。
- `/odometry` 與 TF `odom` → `base_link`：**連續位姿**，不會跳動但會漂移，給控制器用。
- `/map_pose` 與 TF `map` → `odom`：**修正後的位姿**，迴路、全域 BA 與接圖時會跳動，給導航用（ROS REP 105 的慣例）。
- 跟丟後開了新地圖時，`map` → `odom` 維持不變，等接回舊地圖才修正。
- 各相機時間差在 `sync_tolerance_ms`（預設 2 ms）內算同一刻。
- 算不完時丟掉最舊的，位姿才不會越來越落後。丟掉與不完整的幀數會印出來。
- 不用 `cv_bridge`：它會把系統的 OpenCV 帶進來，和 Anchora 自己的版本衝突。

```bash
ros2/anchora_ros/build.sh WORKSPACE ANCHORA_BUILD/vcpkg_installed
ros2 launch anchora_ros anchora.launch.py rig:=REC/rig.yaml anchora:=ANCHORA_SOURCE cameras:=front,back
ros2 run anchora_ros play.py REC OUT.on --cameras front,back   # 播放錄影，並記錄回來的位姿
```

## WSL2 的注意事項

- 不設定 `GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA` 時，Gazebo 會改用軟體繪圖，而且不會提醒。啟動檔已自動設定。確認方式：`~/.gz/rendering/ogre2.log` 的 `GL_RENDERER`。
- `gz sim` 結束時會當掉（代碼 −11）。這時錄製已完成，資料不受影響。

## 限制

- 不含手持的六自由度晃動、滾動快門、動態模糊、外參誤差與實體相機。
