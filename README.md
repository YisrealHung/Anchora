# Anchora

（2026-10-29 前名為 MyVO。名稱取自 anchor：舊地圖的地標「錨定」目前的估計，是精度提升的關鍵。）

以 Apache-2.0 授權、只依公開論文自行實作（不使用任何 GPL 程式碼）的 CPU 即時視覺里程計，支援單目與 RGB-D；
RGB-D 可用 1–4 台硬體同步的相機，也可以再加 IMU 與輪式里程計。
目標是「低延遲、可商用」：在一般筆電上每幀 20 ms 以內，同時盡量接近 ORB-SLAM3 的精度。

- 設計說明（寫在程式之前）：`docs/design/`
- 驗證紀錄（每項改動的量測與取捨）：`docs/validation/`
- 單元測試：224 個（GoogleTest），`scripts/build.ps1` 會一併執行

## 目前的成績（v0.9.0，2026-12-27）

**預覽版**：1 台 RGB-D 是主要功能；2–4 台、IMU、輪式里程計與 ROS 2 節點是實驗性功能。
完整結果、未達標項目與限制見 [測試總報告](docs/validation/2026-12-27_test_report_v0.9.0.md)，版本差異見 [CHANGELOG.md](CHANGELOG.md)。

1 台 RGB-D 和 ORB-SLAM3 v1.0 的比較：同一台電腦、同一個評估程式，事後修正軌跡的 ATE 中位數（SE(3) 對齊）。

| 序列 | Anchora | ORB-SLAM3 |
| --- | --- | --- |
| `fr1_xyz` | 1.2 cm | **1.0 cm** |
| `fr1_desk` | 2.0 cm | **1.7 cm** |
| `fr1_rpy` | **2.0 cm** | 2.3 cm |
| `fr1_room` | **5.5 cm** | 8.0 cm |
| `fr2_desk` | **1.4 cm** | 1.9 cm |
| `fr3_long_office` | 1.9 cm | **1.1 cm** |
| 每幀平均（實機 `room_loop2`） | **6.9–7.0 ms** | 11.6–12.0 ms |
| 授權 | Apache-2.0 | GPLv3 |

機器人當下拿到的即時誤差較大，TUM 六條序列為 1.4–10.6 cm。

## 架構

### 執行緒與資料流

```
                    每一幀（主執行緒，追蹤）
 影像 ─► 前端 KLT 追蹤 ─► 特徵深度取樣（RGB-D）─► PnP 求位姿 ─► 是否插入關鍵幀？
          │ 網格 Shi-Tomasi 角點、金字塔 KLT、            │ 否：輸出位姿
          │ 旋轉預測、前後向檢查、對極檢查（USAC）        │ 是：建立新地圖點，啟動兩個背景工作 ▼
          │
          ├────────── 背景工作 1：視窗 BA（低優先）─────────────────────────────┐
          │   最近 10 個關鍵幀與地圖點、Ceres DENSE_SCHUR、Huber、深度殘差、     │
          │   Schur 邊緣化先驗；加上「舊 ORB 地標」的觀測與位置先驗（錨點）       │ 下一幀開始時
          │                                                                      │ 合併結果
          └────────── 背景工作 2：ORB 地標地圖更新（低優先，RGB-D）─────────────┤
              ORB 偵測（500 個、8 層、網格分布）→ 依投影與預測尺度搜尋舊地標 →   │
              找到的舊地標交給 BA 當錨點；沒配到的關鍵點以深度建立新地標；       │
              新地標若很少被找到就淘汰                                           ┘

 追丟 ─► RGB-D：先用 ORB 與所有地標比對 + PnP 重新定位（最多試 5 幀），成功就留在同一段
        └► 失敗：開新段，以「段落銜接」放在最後的好位姿（間隔 ≤ 1 秒時）
```

### 各模組

| 模組 | 內容 | 設計說明 |
| --- | --- | --- |
| `camera` | 針孔 + Brown-Conrady / rational、Kannala-Brandt 魚眼 | 01 |
| `calibration` | `rig.yaml`、匯入（ROS、OpenCV）、模式判斷、合理性檢查、ChArUco 標定、深度校正檢查 | 02、10 |
| `io` | 網路攝影機、EuRoC、TUM（彩色 + 深度）、錄影 | 03 |
| `frontend` | 網格 Shi-Tomasi、金字塔 KLT（旋轉預測、rolling shutter 補償）、對極檢查（OpenCV USAC）、按需偵測；關鍵幀 ORB（網格分布） | 04、09、12 |
| `initialization` | 單目兩視圖初始化（以 GRIC 選本質矩陣或單應矩陣、多重假設） | 05 |
| `odometry` | PnP 追蹤、試用期、關鍵幀、連續三角化、暫定點（純旋轉）、段落銜接、RGB-D 重新錨定、ORB 地標地圖、重新定位、事後修正軌跡 | 06、08、10、12 |
| `optimization` | 滑動視窗 BA（Ceres）、逐點 Schur 邊緣化、深度殘差、地標錨點 | 07、12 |
| `depth` | 深度單位、自有深度對齊、特徵深度取樣（邊緣一致性檢查） | 10 |
| `evaluation` | TUM 軌跡、Umeyama 對齊、ATE / RPE、段落處理 | — |
| `common` | 時間戳、背景執行緒優先順序 | — |

`anchora_core`（相機與校正）只依賴 Eigen 與 yaml-cpp，可在沒有 OpenCV 的平台上建置；`anchora_vision` 加入 OpenCV
（core、imgproc、calib3d、features2d、video 等，Apache-2.0）與 Ceres（不含 SuiteSparse）。

### 演算法要點

**每一幀（主執行緒）**

1. 前端：上一幀的特徵以金字塔 KLT 追蹤（以上一個角速度預測起點），前後向誤差 > 1 px 或對極檢查的外點
   剔除（USAC：RANSAC 加上對最佳模型的局部最佳化，比一般 RANSAC 少剔除正確點、也更快）；追蹤數量不足或每 5 幀，在空的網格補偵測 Shi-Tomasi 角點（最多 200 個）。
2. RGB-D：每個特徵取深度（3×3 鄰域一致才採用）。
3. PnP：已三角化的地圖點優先，SQPnP + RANSAC，再 Levenberg-Marquardt；暫定點只在三角化點不足時參與。
4. 判斷：內點數與內點比例；新地圖先經過試用期（平均內點比例）。RGB-D 內點比例略低但深度吻合時，
   在同一段以深度重建地圖（重新錨定），不開新段。
5. 關鍵幀：間隔、追蹤比例下降或基線足夠時插入；新點由三角化（單目）或深度（RGB-D）建立。

**背景（關鍵幀觸發）**

- 視窗 BA：10 個關鍵幀，重投影（與深度）殘差、Huber 核；最舊的關鍵幀以逐點 Schur 補邊緣化成位姿先驗。
- ORB 地標地圖（RGB-D）：地標直接由關鍵幀的 ORB 關鍵點與深度建立，與 KLT 地圖點分開。每個關鍵幀依投影與
  預測尺度搜尋舊地標（漢明 ≤ 50、比例 0.8）；建立超過 10 個關鍵幀、已在視窗外的地標被找到時，以位置先驗
  （α = 0.3 × 建立時的資訊矩陣）加入 BA，把視窗拉回舊地圖，抑制漂移。
- 兩個背景工作都以較低的執行緒優先順序執行，讓追蹤優先使用 CPU。

**追丟後**

- RGB-D：目前幀的 ORB 與所有地標只用描述子比對，PnP RANSAC，再以深度確認；成功就在原地圖、同一段繼續。
  失敗時接下來最多再試 5 幀（追丟常伴隨幾幀模糊），都失敗才開新段。
- 單目：重新初始化，間隔 ≤ 1 秒時以段落銜接延續先前的座標與尺度。

## 開發歷程摘要（2026-10-27 ～ 10-29）

| 項目 | 結果 | 紀錄 |
| --- | --- | --- |
| 與 ORB-SLAM3 比較 | Anchora 約快 2 倍，但精度差 1.3–4 倍、斷段多；差距不是迴環造成（18 次都沒觸發） | `2026-10-27_vs_orbslam3.md` |
| RGB-D 重新錨定 | desk 整條 ATE 13.6–35 → 3.0–12.7 cm，rpy 段數 6 → 3–5 | `2026-10-28_rgbd_reanchor.md` |
| RGB-D 跳過試用期 | 段數減半但 ATE 變差，**不採用**（保留為選項） | 同上 §5 |
| 特徵數 200 → 400 | ATE 約 −5%，p95 +5 ms，不採用 | `2026-10-28_refined_output.md` §4 |
| 事後修正的軌跡輸出 | 只差 0–12%：差距在估計本身，不在輸出方式 | `2026-10-28_refined_output.md` |
| BA 視窗加長一倍 | xyz ATE 約 −15% | `2026-10-28_map_reuse_step1.md` §6.2 |
| 以描述子 / 影像塊辨認 KLT 新軌跡 | 每個關鍵幀只找回 0.5–3 點，**放棄** | 同上 |
| 特徵可重複性 | 間隔 10 秒以上：Anchora 角點 24%、ORB 1000 個 89% 能認回（xyz） | `2026-10-28_feature_repeatability.md` |
| ORB 地標地圖（只統計） | 離開視窗 1.5 秒以上找回的點：xyz 29、rpy 5.2、desk 2.7 / 關鍵幀 | `2026-10-28_orb_map_phase1.md` |
| 地標錨定視窗 BA | xyz ATE 2.28 → 1.37–1.54 cm；rpy、desk 每段 ATE 約 −17% | `2026-10-28_orb_map_phase2.md` |
| 降低延遲 | 背景低優先 + 地圖 ORB 500：rpy p95 回到關閉時的水準 | 同上 §5 |
| 重新定位 | rpy 段數 4 → 2、desk 2 → 1；desk 整條 ATE 13.1 → 3.3–4.7 cm | `2026-10-29_relocalization.md` |
| WSL 建置 | Linux 版與 Windows 精度相同；發現對極測試依賴單一種子（50 組中 20 組會失敗） | README「建置（Linux / WSL）」 |
| 對極檢查改用 USAC | 每幀 p95 −1～−5 ms，ATE 持平，誤刪的正確點 4.6% → 0.6% | `2026-10-29_usac.md` |

所有比較都是「關閉 / 開啟交錯執行、同一時段、多次取中位數」；只跑 1–3 次時的結論，有兩次在多跑幾次後被推翻。

## 授權與依據

- 所有演算法依公開論文自行實作；設計說明列出參考文獻。ORB-SLAM3（GPLv3）只在獨立的環境中當作外部評測對象，
  Anchora 不連結、不包含、不改寫它的任何程式碼，也不使用它的詞彙表 `ORBvoc.txt`。
- ORB 使用 OpenCV `features2d` 的實作（Apache-2.0）；特徵分布、投影搜尋、地標管理、重新定位皆自行實作。
- `scripts/check_licenses.py` 檢查相依套件不得為 GPL / LGPL / AGPL，並檢查原始碼中疑似複製的文字；
  `setup_deps.ps1` 每次安裝後都會執行。新增相依套件時也要在 `THIRD_PARTY_NOTICES.md` 加上一列。

## 建置（Windows）

需求：Visual Studio 2022（含 C++ 工作負載，內附 CMake 與 Ninja）、Git、Python 3。

```powershell
.\scripts\setup_deps.ps1      # 將 vcpkg clone 到 D:\vcpkg、建置相依套件、檢查授權
.\scripts\build.ps1           # 設定 + 建置 + 執行單元測試
```

執行檔在 `build/windows-msvc/`。

## 建置（Linux / WSL）

需求：GCC 13 以上、CMake 3.21 以上、Git、Python 3、curl、zip / unzip、pkg-config。不需要 sudo，Ninja 由 vcpkg 提供。

```bash
scripts/setup_deps.sh         # vcpkg 裝到 ~/vcpkg（VCPKG_ROOT），從原始碼建置相依套件並檢查授權
scripts/build.sh              # 設定 + 建置 + 執行單元測試；--skip-tests、--gui
```

執行檔在 `build/linux-gcc/`。

- 不使用發行版的套件：Ubuntu 的 Ceres 連結了 SuiteSparse（含 LGPL / GPL 元件，授權檢查會拒絕），OpenCV 也低於 4.7。
- 預設不建置 GTK（無視窗、適合 WSL 與評測機）；桌面上要用即時工具的視窗時，兩個腳本都加 `--gui`。
- 平行編譯數依記憶體自動決定（每 2 GB 一個工作），可用 `VCPKG_MAX_CONCURRENCY` 覆寫。WSL 5 GB 時，相依套件
  初次建置約 1 小時。
- 在 WSL（Ubuntu 24.04、GCC 13）上，RGB-D xyz 的 ATE 與 Windows 相同（1.4–1.5 cm），每幀 p95 約 13 ms。

## 目錄

```
include/anchora/camera          相機模型
include/anchora/calibration     rig.yaml、匯入、模式判斷、檢查、標定板工具、深度校正檢查
include/anchora/io              網路攝影機、EuRoC、TUM、錄影
include/anchora/frontend        網格角點、KLT 追蹤、對極 RANSAC、關鍵幀 ORB
include/anchora/geometry        兩視圖幾何、旋轉工具
include/anchora/initialization  單目初始化
include/anchora/odometry        追蹤、關鍵幀、地圖、ORB 地標、重新定位
include/anchora/optimization    滑動視窗 BA 與邊緣化
include/anchora/depth           深度處理與對齊
include/anchora/evaluation      軌跡讀寫、對齊、ATE / RPE
include/anchora/common          時間、執行緒優先順序
apps/                        anchora_calib、anchora_record、anchora_track、anchora_run、anchora_eval、anchora_features
config/                      前端、初始化、里程計參數與相機設定範例
tests/                       單元測試
docs/design/                 設計說明
docs/validation/             驗證紀錄
scripts/                     相依套件、建置、授權檢查、評估腳本
sim/                         Gazebo 模擬：機器人、場景、錄製、檢查與評分（設計說明 19）
ros2/anchora_ros/            ROS 2 Jazzy 即時節點（設計說明 19）
```

## 使用方式

### 校正網路攝影機

```powershell
# 1. 標定板：若 config/board_charuco.yaml 不存在就建立，並輸出可列印的 PNG
anchora_calib board --board config/board_charuco.yaml -o board.png

# 2a. 以 Anchora 標定（即時；SPACE / 自動擷取，C 結束）
anchora_calib calibrate --board config/board_charuco.yaml --camera 0 -o rig.yaml --ros-out ost.yaml

# 2b. 或匯入既有的 ROS camera_calibration 結果
anchora_calib import ost.yaml -o rig.yaml

# 3. 在新的視角上驗證
anchora_calib validate --rig rig.yaml --board config/board_charuco.yaml --camera 0

# 4. 查看某個模式會使用的設定
anchora_calib report --rig rig.yaml --mode mono --width 640 --height 480
```

標定與執行時請關閉自動對焦，並使用相同的解析度。

### 錄影

```powershell
anchora_record --camera 0 -o recordings/desk_01    # R 開始 / 停止，Q 離開
```

錄影使用 EuRoC 的資料夾格式，可用與公開資料集相同的讀取器重播。

### 特徵追蹤與單目初始化

```powershell
# 即時（有校正時用本質矩陣 RANSAC）。Q 離開、SPACE 暫停、G 顯示網格
anchora_track --camera 0 --rig rig.yaml

# 錄影或 EuRoC 資料集，不開視窗，輸出摘要與每幀 CSV
anchora_track --euroc recordings/desk_01 --rig rig.yaml --headless --csv track_stats.csv

# 單目初始化：側向移動相機（純旋轉無法產生深度），R 重來；輸出地圖點與兩個相機中心的 PLY
anchora_track --camera 0 --rig rig.yaml --init --ply initial_map.ply
```

### 視覺里程計

```powershell
# 即時：左側影像（綠色 = 參與位姿的地圖點），右側路徑俯視圖
anchora_run --camera 0 --rig rig.yaml --trajectory trajectory.txt

# 單目資料集，與真值比較（每段以 Sim(3) 對齊）
anchora_run --tum <TUM 序列資料夾> --rig config/rig_tum_fr1.yaml --headless --trajectory traj.txt
anchora_eval --estimate traj.txt --groundtruth <TUM 序列資料夾>/groundtruth.txt

# RGB-D（公尺尺度；預設啟用 ORB 地標地圖與重新定位）
anchora_run --tum <TUM 序列資料夾> --rig config/rig_tum_fr1.yaml --mode rgbd --headless --trajectory traj.txt
anchora_eval --estimate traj.txt --groundtruth <TUM 序列資料夾>/groundtruth.txt --se3 --merge-segments

# Orbbec Gemini Pro：加上專用的前端參數（CLAHE）
anchora_run --orbbec --rig rig.yaml --config config/frontend_orbbec.yaml
```

RGB-D 的感測器組合（目前以錄好的資料執行，見設計說明 17、18）：

| 組合 | 指令 |
| --- | --- |
| 1 台 RGB-D | `anchora_run --tum DIR --rig rig.yaml` |
| 1 台 RGB-D + IMU | 同上，加 `--mode rgbd_imu`（讀 `DIR/imu.txt`） |
| 1–4 台 RGB-D | `anchora_run --rig-dir DIR --rig rig.yaml`（`DIR/<相機名>/` 各是一個 TUM 序列） |
| 1–4 台 RGB-D + IMU | 同上，加 `--mode rgbd_imu` |
| 以上任一組合 + 輪式里程計 | 再加 `--wheels [FILE]`（預設讀 `DIR/wheel_odometry.txt`，見設計說明 20） |

ROS 2 Jazzy 節點（實驗性，見設計說明 19）：

```bash
bash ros2/anchora_ros/build.sh WORKSPACE VCPKG_INSTALLED && source WORKSPACE/install/setup.bash
ros2 launch anchora_ros anchora.launch.py rig:=rig.yaml anchora:=SOURCE_TREE cameras:=front,back use_imu:=true
```

發布影像的程式（相機驅動）也要設定 `FASTRTPS_DEFAULT_PROFILES_FILE`，指向 `ros2/anchora_ros/config/shared_memory.xml`。
否則影像會塞滿 Fast DDS 的共享記憶體，IMU 與輪子的訊息可能停住。

常用的輸出選項：

| 選項 | 內容 |
| --- | --- |
| `--trajectory FILE` | 每幀當下的位姿（TUM 格式，`# segment N` 分段） |
| `--refined-trajectory FILE` | 同樣的幀，改以參考關鍵幀的最終位姿重新組合（與離線系統的輸出方式相同） |
| `--continuous-trajectory FILE` | 每幀當下的連續位姿：不受地圖修正影響，不會跳動，但會慢慢漂移（給控制器用） |
| `--csv FILE` | 每幀分項耗時（前端各步驟、深度、PnP、關鍵幀、BA 合併） |
| `--reuse-log FILE` | 關鍵幀的地標配對（含已知正確的對照組），用於離線檢查 |

參數檔：`config/frontend.yaml`、`config/initializer.yaml`、`config/odometry.yaml`（`--config`、`--init-config`、
`--odometry-config`）。`odometry.yaml` 中與地圖相關的主要參數：

| 參數 | 預設 | 說明 |
| --- | --- | --- |
| `reuse_mode` | `anchor` | `off` / `rgbd`（只統計）/ `anchor`（地標錨定視窗 BA），只在 RGB-D 作用 |
| `reuse_prior_weight` | 0.3 | 地標位置先驗的權重；負值表示固定不動 |
| `orb_features` | 500 | 每個關鍵幀的 ORB 數量 |
| `relocalize` / `relocalize_max_frames` | true / 5 | 追丟後重新定位、最多嘗試的幀數 |
| `background_low_priority` | true | 背景 BA 與地標更新以較低優先順序執行 |
| `imu_bridge_s` | 3.5 | 影像求不出位姿時，用 IMU 接續的最長秒數；0 表示關閉 |
| `wheel_bridge_m` | 15 | 影像求不出位姿時，用輪式里程計接續的最長路程；0 表示關閉 |
| `align_min_support_ratio` | 1.1 | 跟丟後接回舊地圖的位置，要比其他候選位置多解釋這麼多倍的舊地標；0 表示不檢查 |
| `loop_min_support_ratio` | 1.0 | 迴路要比「維持原位」多解釋這麼多倍的舊地標，才會採用；0 表示不檢查 |
| `synchronous_ba` + `ba_num_threads: 1` | false / 2 | 兩者一起設定時結果可逐位元重現（測試、比較用） |

單目軌跡沒有公尺尺度。追丟後會重新初始化並開新段；間隔在 1 秒內時，新段延續前一段的座標與尺度
（`anchora_eval --merge-segments` 以單一對齊評估整條軌跡）。

### RGB-D 深度校正

```powershell
anchora_calib validate-rgbd --rig rig.yaml --board board.yaml --tum <含標定板的序列>
anchora_run --tum <TUM 序列資料夾> --rig rig.yaml --depth-check   # 單目，不需要標定板
```

rig 的 `depth` 區段提供深度比例、範圍與雜訊模型；深度相機未對齊彩色相機時，Anchora 依 `cameras.<深度相機>` 與
`depth.T_color_depth` 自行對齊。

### 評測工具

```powershell
# 單目初始化在 TUM 上的統計
anchora_track --tum <TUM 序列資料夾> --rig config/rig_tum_fr1.yaml --headless --init --init-repeat --init-log init.csv
python scripts/eval_init_tum.py init.csv <TUM 序列資料夾>/groundtruth.txt

# 特徵在 N 秒後能否只靠描述子認回並解出位姿（Anchora 角點 vs ORB）
anchora_features --tum <TUM 序列資料夾> --rig config/rig_tum_fr1.yaml --groundtruth <TUM 序列資料夾>/groundtruth.txt --methods grid,orb
```

資料集放在專案之外，不再散布。

## 尚未完成

- 多相機與輪式里程計只在合成與模擬資料上驗證過，還沒有實機錄影，也沒有外參校正工具。
- 大場景的即時誤差仍大：真實超市（146 m）約 1.9 m。
- ROS 2 節點接 4 台相機時，測試電腦跟不上。
- 沒有做過長時間連續執行的測試。
- 單目自 2026-11 後沒有再完整量測，精度仍不如 ORB-SLAM3。
- 深度對齊與標定板深度檢查尚未在實體感測器上驗證。
