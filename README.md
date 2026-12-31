# Anchora

Anchora 是只用 CPU 的即時視覺里程計，支援 RGB-D 與雙目相機：輸入彩色與深度影像，或左右兩張影像，輸出相機每一刻的位置與方向，單位是公尺。
程式依公開論文自行實作，以 **Apache-2.0** 授權，可以商用。

| 感測器組合 | 狀態 |
| --- | --- |
| 1 台 RGB-D | 主要功能 |
| 1–4 台硬體同步的 RGB-D，可加 IMU、輪式里程計 | 實驗性：多台與輪子只在合成與模擬資料上驗證過 |
| 1–4 台雙目 | 實驗性：只在模擬資料上驗證過，影像要先校正對齊；搭配 IMU 或輪子沒有測過 |
| ROS 2 Jazzy 節點 | 實驗性，不支援雙目 |
| 單目 | 可用，沒有公尺尺度，精度不如 RGB-D |

目前版本是 v0.9.0 預覽版。測試結果與未達標的項目見 [測試總報告](docs/validation/2026-12-27_test_report_v0.9.0.md)，版本差異見 [CHANGELOG.md](CHANGELOG.md)。
試過哪些做法、採用或放棄的原因，見 [研究總表](docs/validation/2026-12-29_research_overview.md)。

## 核心想法

名稱取自 anchor（錨）：用看過的舊地標「錨定」目前的位置，抑制漂移。做法是把兩種特徵分開用：

- **每一幀用光流追蹤**：Shi–Tomasi 角點加 KLT，不算描述子。
- **關鍵幀才抽 ORB 特徵**：在背景執行，用來認出舊地標、找迴路、跟丟後重新定位。

角點位置準，但軌跡斷了就接不回來；ORB 認得回來，但位置較粗。分工後，每一幀的位姿較準，地圖仍能長期重用。

單台 RGB-D 時，軌跡斷掉的點也會在每一幀用描述子找回來，見[找回中斷的點](#找回中斷的點)。

## 系統架構

```mermaid
flowchart TB
  A["彩色 + 深度影像<br/>或左 + 右影像"] --> B["KLT 光流追蹤，取特徵深度"]
  B --> C["PnP 求位姿<br/>單台 RGB-D：找回中斷的點後再解一次"]
  C --> D["輸出位姿"]
  C -->|跟丟| R["用 ORB 地標重新定位"]
  C -->|關鍵幀| G["以深度建立地圖點"]
  G --> I["背景：ORB 地標地圖<br/>找回舊地標"]
  G --> J["背景：依地點找迴路"]
  I -->|舊地標當錨點| H["背景：視窗 BA<br/>最近 10 個關鍵幀＋固定的舊關鍵幀"]
  J -->|找到迴路| L["位姿圖修正"]
  L --> K["背景：全域 BA"]
  H --> M["更新地圖，下一幀使用"]
  K --> M
```

位姿圖修正在前景執行，約 400 個關鍵幀時要 24–30 ms。其他重的工作都在背景，不會擋住追蹤。

## 演算法

下面說明每一步做什麼、為什麼這樣做。連結是完整的設計說明，參考文獻也列在裡面。

### 1. 前端追蹤

1. 影像切成 8×6 格，每格補上 Shi–Tomasi 角點，讓特徵分布均勻。單台 RGB-D 最多 800 個；單目與兩台 RGB-D 每台最多 200 個，三台以上每台最多 140 個。
2. 用上一刻的角速度（有 IMU 時用陀螺儀）預測特徵會移到哪裡，再以金字塔 KLT 追蹤。
3. 先用 21 px 的大視窗找到位置，再用 9 px 的小視窗求精。大視窗會同時包到前景與背景，單獨使用會讓位移偏小、軌跡偏短。
4. 反向再追一次，差超過 1 px 就剔除；再以對極幾何（USAC）剔除其餘的錯誤追蹤。

多台相機時（沒有 IMU 與輪子），前端有三處不同：

- **自己的光流**：反向組合的 Lucas–Kanade，只取部分像素，時間約一半，精度差不多。省下的時間給下一項。
- **用最初的影像校正**：逐幀追蹤的誤差會累積，點會慢慢滑走。每個點記住第一次看到時的影像，每幀再對一次。
- **限制軌跡總數**：往後看的相機，點會往中間擠，邊緣又一直補點。超過上限時，刪掉最擠處最年輕的軌跡。

單台相機還沒有採用，因為有一條模擬路線會接受錯誤的迴路（[比較](docs/validation/2026-12-31_rig_backend_and_flow.md)）。

設計說明：[前端追蹤](docs/design/04_frontend_tracking.md)、[快速旋轉](docs/design/09_fast_rotation.md)

### 2. 深度與位姿

- **取深度**：特徵周圍 3×3 像素的深度要一致才採用，避開物體邊緣的混合深度。
- **雙目**：每個特徵取一小塊影像，沿右影像的同一列找最像的位置，再修正到次像素，由左右位移算出深度。位置不明確或被遮住的點就不給深度（[雙目相機](docs/design/23_stereo.md)）。
- **求位姿**：用地圖點與目前特徵的對應，以 SQPnP + RANSAC（3 px）求解，再用 Levenberg–Marquardt 求精。
- **內點不足時不急著丟地圖**：移動量合理就保留地圖；不合理但深度相符，就在原位姿用這一幀的深度重建地圖。

深度的雜訊隨距離增加，後面所有最佳化都用這個模型決定權重：

$$\sigma(z) = a + b z^2$$

#### 找回中斷的點

光流的點只要有一幀跟不上，軌跡就斷了。有深度、沒有 IMU 與輪子時，每一幀還會（多台相機各自比對）：

1. 記住每個點最後的 ORB 描述子、距離與觀看方向。軌跡斷掉後，點仍留在清單裡。
2. 用剛算出的位姿把這些點投影到影像，在 8 px 內找描述子與深度都相符的特徵。距離差很多時，先把影像縮小再算描述子。
3. 找到的點和光流的點一起重新求位姿。符合的點變多才採用，並接回原來的地圖點，不另建新的點。

光流的點太少、但有 20 個以上找回的點支持時，不算跟丟。

設計說明：[RGB-D](docs/design/10_rgbd.md)、[追蹤與關鍵幀](docs/design/06_tracking_and_keyframes.md)、[固定的舊關鍵幀與區域地圖比對](docs/design/22_fixed_keyframes.md)

### 3. 視窗 BA

每次插入關鍵幀，就在背景同時調整最近 10 個關鍵幀的位姿與地圖點，讓下式最小：

$$\sum \rho\left(\lVert f(\pi(RX+t)-x)\rVert^2\right) + \sum \rho\left(\left(\frac{z_{pred}-z}{\sigma(z)}\right)^2\right) + E_{old} + E_{anchor}$$

| 項目 | 意思 |
| --- | --- |
| 第一項 | 重投影誤差：地圖點投影到影像，和實際看到的位置差多少像素 |
| 第二項 | 深度誤差：預測的深度和量到的差幾個標準差。它讓尺度維持在公尺 |
| $E_{old}$ | 離開視窗的關鍵幀仍要發揮作用，做法見下 |
| $E_{anchor}$ | 找回的舊地標應該留在原來的位置，見下一節 |

$\rho$ 是 Huber 函數，降低離群值的影響。求解前會把原點移到視窗附近，否則離起點很遠時，一點點轉動就會讓整個視窗平移數十公分。

**離開視窗的舊關鍵幀**（ $E_{old}$ ）有兩種做法：

- **1–4 台 RGB-D 或雙目，沒有接 IMU 與輪子**：舊關鍵幀的位姿固定不動，但它們看過的點仍參與計算，每個點最多取 10 筆，平均分布在不同時間。
  這樣長軌跡不會被切斷，漂移明顯較小：單台在三條沒有調過參數的 TUM 上，即時誤差平均降為 0.63 倍。
- **其他組合**：用 Schur 補濃縮成先驗（邊緣化）。新做法在這些組合還沒有量過，所以沒有啟用。

沒有 IMU 與輪子的 RGB-D 或雙目，不論幾台相機，都使用自己寫的求解器（Schur 補＋Levenberg–Marquardt）；其他組合使用 Ceres。兩者的成本函數相同。

設計說明：[固定的舊關鍵幀](docs/design/22_fixed_keyframes.md)、[視窗 BA](docs/design/07_sliding_window_ba.md)、[背景執行](docs/design/08_async_ba_and_robustness.md)

### 4. ORB 地標與錨定

1. 每個關鍵幀抽 500 個 ORB 特徵（8 層尺度），用深度直接建立地標。
2. 把舊地標投影到目前影像，在附近搜尋描述子相符的特徵。
3. 找回的舊地標加入視窗 BA，並用位置先驗把它拉在原位：

$$E_{anchor} = \alpha (X-X_0)^\top \Lambda (X-X_0), \qquad \alpha = 0.3$$

$X_0$ 是地標原來的位置， $\Lambda$ 是它的可信程度，由深度雜訊算出。地標被拉住，視窗裡的相機也跟著回到舊地圖，漂移因此減少。
$\alpha$ 不設成無限大，因為舊地標本身也有誤差。

設計說明：[ORB 關鍵幀地圖](docs/design/12_orb_keyframe_map.md)

### 5. 迴路閉合

漂移大時，舊地標會離預測位置很遠，所以不靠位置搜尋，改成依地點找：

1. **投票選地點**：目前畫面和所有舊地標比對描述子，配對集中在哪一段舊關鍵幀，就是候選地點。
2. **多個關鍵幀一起確認**：同一個修正量要能同時解釋最近幾個關鍵幀。
3. **擋掉錯誤的迴路**，三項都要通過：
   - 深度和量測相符。
   - 修正量不超過這段路可能累積的漂移（卡方檢定）。
   - 比「維持原位」解釋更多舊地標。貨架、地板這類重複圖案錯開一格也對得上，靠這項排除。
4. **修正**：位姿圖把誤差分攤到整段路，用稀疏 Cholesky 求解；離地標越遠的迴路，權重越低。

設計說明與紀錄：[多相機與迴路](docs/design/17_multi_rgbd.md)、[依地點找迴路](docs/validation/2026-12-26_loop_by_place.md)

### 6. 全域 BA

迴路或地圖合併後，在背景重新最佳化所有關鍵幀與地圖點，再併回正在使用的地圖。
併回時，視窗內的關鍵幀整塊移動，彼此的相對位姿不變，追蹤不會中斷。執行結束時會再做一次，用來輸出修正後的軌跡。

### 7. 跟丟與地圖合併

1. 跟丟後，用目前畫面的 ORB 和所有地標比對，成功就留在原地圖繼續。
2. 連續 5 幀都失敗才開新地圖，舊地圖存起來，最多 8 張。
3. 之後持續比對保存的地圖。認出來時，要明顯勝過其他候選位置，才會合併。

設計說明：[地圖保存與合併](docs/design/16_rgbd_map_archive.md)

### 8. 1–4 台相機

- 所有相機的特徵合在一起求**同一個**位姿，不是各算各的再平均。一台看著白牆時，其他台仍能定位。
- 地標存世界座標，任何一台都能認出其他台建立的地標，反方向走回原路也認得。
- 相機必須硬體同步，外參要先校正好，執行時不調整。

設計說明：[1–4 台 RGB-D](docs/design/17_multi_rgbd.md)、[雙目相機](docs/design/23_stereo.md)

### 9. IMU 與輪式里程計

兩者都是選用，採**鬆耦合**：影像正常時不改變位姿，影像不可靠時才接手。

| | 平常 | 影像看不到東西時 |
| --- | --- | --- |
| IMU | 用轉速預測特徵位置；定期估計速度、重力與零偏 | 預積分推算位姿，最長 3.5 秒 |
| 輪子 | 核對輪子與影像量到的移動是否相符 | 用輪子的移動推算，最長 15 m |
| 兩者都有 | 同上 | 距離用輪子，轉向用 IMU |

- **全黑影像要另外判斷**：光流在純雜訊裡仍會「追蹤成功」，看起來像停住不動。所以會比對追蹤視窗在前後兩幀像不像，太低就視為看不到。
- **恢復影像時**：把推算的位姿與它的不確定度，和看到的地標一起求解，避免地標少時位姿偏掉。

設計說明：[IMU](docs/design/18_rgbd_imu.md)、[輪式里程計](docs/design/20_wheel_odometry.md)

### 10. 三種輸出

| 輸出 | 特性 | 用途 |
| --- | --- | --- |
| 即時位姿（ROS `map`） | 地圖修正時會跳動 | 導航、定位 |
| 連續位姿（ROS `odom`） | 不會跳動，但會慢慢漂移 | 馬達與控制器 |
| 修正後的軌跡 | 執行結束後才有，最準 | 建圖、評測 |

## 和 ORB-SLAM3 的比較

### 精度與速度

| 項目 | Anchora | ORB-SLAM3 v1.0 |
| --- | --- | --- |
| `fr1_xyz` | 1.0 cm | 1.0 cm |
| `fr1_desk` | 1.9 cm | **1.7 cm** |
| `fr1_rpy`（v0.9.0 的結果，新版未重測） | **2.0 cm** | 2.3 cm |
| `fr1_room` | **5.6 cm** | 8.0 cm |
| `fr2_desk` | **1.3 cm** | 1.9 cm |
| `fr3_long_office` | 1.6 cm | **1.1 cm** |
| 每幀平均時間（實機錄影 `room_loop2`） | 12.9–13.1 ms | 12.0–13.0 ms |
| 每幀平均時間（實機錄影 `room_loop3`） | 13.7–14.2 ms | 13.5–13.9 ms |
| 有位姿的影像（`room_loop2`） | **90.2%** | 87.5% |
| 有跟丟的執行（`room_loop3`） | 15 次中 1 次 | 11 次中 0 次 |
| 授權 | **Apache-2.0** | GPLv3 |

- 精度各有勝負，每幀時間相近。
- 速度是電腦空著、單獨執行的結果（16 個邏輯核心，各 2 次）。電腦忙碌時 Anchora 變慢較多，同時跑 2 個程式時，`fr1_room` 有 11–24% 的影像超過 33 ms。見 [新預設值的驗證](docs/validation/2026-12-29_new_defaults.md)。
- `room_loop3` 的跟丟次數來自不同批次，而且次數不多，不能說兩者有差別。
- 誤差是 TUM RGB-D 修正後軌跡的 ATE 中位數，SE(3) 對齊。`fr1_room` 執行 12 次，其他各 3 次（[紀錄](docs/validation/2026-12-29_raco.md)的角點版）。兩者在同一台電腦、用同一個程式評估，但不是同一天執行。
- 兩邊都沒有開 `-march=native`。ORB-SLAM3 官方預設有開，原廠設定下可能更快。
- 以上是修正後的誤差。Anchora 當下拿到的即時誤差較大，表中五條重測的序列為 1.1–9.6 cm。
- 在真實超市（146 m）兩者的誤差相近（1.85 m 與 2.1 m），但調整尺度後 ORB-SLAM3 的路線形狀明顯較準（0.4 m 對 1.75 m）。

### 做法的差異

| | Anchora | ORB-SLAM3 |
| --- | --- | --- |
| 每幀的特徵 | Shi–Tomasi 角點，單台 RGB-D 最多 800 個 | ORB，約 1000 個 |
| 每幀的對應 | KLT 光流對上一幀，再用描述子找回中斷的點；多台相機另外對最初的影像 | 描述子比對，對上一幀與局部地圖 |
| 位姿 | PnP + RANSAC，不依賴運動預測 | 從預測的位姿開始，只最佳化位姿 |
| 局部最佳化範圍 | 依時間：最近 10 個關鍵幀 | 依內容：看到相同地方的關鍵幀 |
| 舊資訊 | 單台 RGB-D：最近 10 個以外的關鍵幀固定不動，但參與計算；其他組合：濃縮成先驗。都加上舊地標錨定 | 外圍關鍵幀固定不動，但參與計算 |
| 地圖點 | 兩組：光流用的點、ORB 地標 | 一組，所有工作共用 |
| 找迴路 | 對所有地標比對描述子並投票，不需要詞彙表 | DBoW2 詞袋，需要詞彙表檔案 |
| IMU | 鬆耦合，影像失效時接手 | 緊耦合，一起最佳化 |
| 雙目 | 支援，只用模擬驗證過 | 支援 |
| 多台相機 | 1–4 台 RGB-D 或雙目 | 不支援 |
| 輪式里程計 | 支援 | 不支援 |

**各自適合的情況**

- **Anchora**：需要商用授權、多台相機，或要搭配輪子的機器人。
- **ORB-SLAM3**：需要緊耦合的視覺慣性、魚眼相機，或經過實機資料驗證的雙目，而且能接受 GPLv3。

ORB-SLAM3 的做法取自它的論文（原始碼的接觸範圍見「授權與依據」）。逐部分的說明見 [架構比較](docs/validation/2026-12-24_architecture_vs_orbslam3.md)。

## 已知限制

- 大場景的即時誤差仍大：真實超市（146 m）約 1.9 m。
- 長時間對著白牆或玻璃牆時，沒有 IMU 的單台相機會跟丟。
- 多台相機、雙目與輪子沒有實機錄影，也沒有外參校正工具。
- 多台相機在長路線上，每幀時間 p95 可能略超過 33 ms（最多36 ms），見 [多台相機的比較](docs/validation/2026-12-31_rig_backend_and_flow.md)。
- 一整排長得幾乎一樣的房間，迴路檢查可能認錯，位置會跳好幾公尺。
- 雙目不檢查左右影像的上下是否真的對齊；白牆、重複圖案的地方沒有深度。
- ROS 2 節點接 4 台相機時，測試電腦跟不上。
- 沒有做過長時間連續執行的測試。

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
| 1–4 台雙目 | 同 RGB-D，用 `right.txt` 的右影像取代深度影像，在 `rig.yaml` 寫 `stereo_baseline`（見設計說明 23） |
| 1–4 台 RGB-D + IMU | 同上，加 `--mode rgbd_imu` |
| 以上任一組合 + 輪式里程計 | 再加 `--wheels [FILE]`（預設讀 `DIR/wheel_odometry.txt`，見設計說明 20） |

ROS 2 Jazzy 節點（實驗性，見設計說明 19）：

```bash
bash ros2/anchora_ros/build.sh WORKSPACE VCPKG_INSTALLED && source WORKSPACE/install/setup.bash
ros2 launch anchora_ros anchora.launch.py rig:=rig.yaml anchora:=SOURCE_TREE cameras:=front,back use_imu:=true
```

發布影像的程式（相機驅動）也要設定 `FASTRTPS_DEFAULT_PROFILES_FILE`，指向 `ros2/anchora_ros/config/shared_memory.xml`。
否則影像會塞滿 Fast DDS 的共享記憶體，IMU 與輪子的訊息可能停住。

常用的選項：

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
| `ba_fast_solver` | RGB-D、沒有 IMU 與輪子時 true，其他 false | 專用求解器，1–4 台相機都可用 |
| `fixed_older_keyframes`、`local_map_matching` | RGB-D、沒有 IMU 與輪子時 true，其他 false | 固定的舊關鍵幀、每幀找回中斷的點。三個要一起開或一起關 |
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

## 目錄

```
include/anchora/camera          相機模型
include/anchora/calibration     rig.yaml、匯入、模式判斷、檢查、標定板工具、深度校正檢查
include/anchora/io              網路攝影機、EuRoC、TUM、錄影
include/anchora/frontend        網格角點、KLT 追蹤、對極 RANSAC、關鍵幀 ORB
include/anchora/geometry        兩視圖幾何、旋轉工具
include/anchora/initialization  單目初始化
include/anchora/odometry        追蹤、關鍵幀、地圖、ORB 地標、找回中斷的點、重新定位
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

## 授權與依據

Anchora 的流程依公開論文自行實作，主要參考：

- **前端**：Shi–Tomasi 角點（1994）、金字塔 KLT（Lucas–Kanade 1981、Bouguet 2000）、前後向檢查（Kalal 2010）。
- **位姿**：SQPnP（Terzakis & Lourakis 2020）、RANSAC（Fischler & Bolles 1981）。
- **架構與地圖**：追蹤與建圖分開執行取自 PTAM（Klein & Murray 2007）；ORB 特徵（Rublee 2011）；用投影找回舊地標、把外圍關鍵幀固定不動取自 ORB-SLAM 論文（Mur-Artal 2015）。
- **最佳化**：Bundle Adjustment（Triggs 2000）、滑動視窗與邊緣化（Sibley 2010、OKVIS 2015、DSO 2018）。
- **深度與 IMU**：深度雜訊模型（Nguyen 2012）、IMU 預積分（Forster 2017）。

依地點投票找迴路、和「維持原位」比較、多台相機共用地標，以及輪子接續的規則，是本專案自己的設計。
完整文獻列在各份[設計說明](docs/design/)。

- KLT、SQPnP、RANSAC 與 ORB 的基本運算使用 OpenCV（Apache-2.0），非線性最佳化使用 Ceres（BSD-3-Clause）。
- 演算法依 ORB-SLAM 系列論文實作，沒有參考原始碼。目前找到唯一查過原始碼的紀錄，是 2026-12-24 排查評測問題：
  看了 `Tracking.cc` 記錄影格時間附近的幾行，以及範例程式 `rgbd_tum.cc` 的修改差異，沒有用在 Anchora。
- ORB-SLAM3（GPLv3）只當作外部評測對象，
  Anchora 不連結、不包含、不改寫它的程式碼，也不使用它的詞彙表 `ORBvoc.txt`。
- `scripts/check_licenses.py` 檢查相依套件不得為 GPL / LGPL / AGPL，並檢查原始碼中疑似複製的文字；
  `setup_deps.ps1` 每次安裝後都會執行。新增相依套件時也要在 `THIRD_PARTY_NOTICES.md` 加上一列。
