# 設計說明 02：校正子系統

狀態：已實作（階段 1）；RGB-D 與 IMU 驗證於階段 7、8 補上。
依據：開發報告「校正子系統」一節，以及下列文獻；未參考任何 GPL 專案原始碼。

## 原則

1. 一組硬體一份 `rig.yaml`，只描述硬體本身。
2. 執行設定只選 `mode` 與 `image_type`，程式自動取用需要的欄位。
3. 啟動時印出取用報告：使用、忽略、缺少的欄位，以及合理性檢查結果。
4. 工具的優先順序：驗證 > 匯入廠商參數 > 自行校正。

## rig.yaml 格式（version 1）

```yaml
version: 1
rig_name: my_webcam
cameras:
  color:
    model: pinhole_radtan        # pinhole_radtan | pinhole_rational | kannala_brandt4
    resolution: [640, 480]
    K: [fx, fy, cx, cy]
    D: [k1, k2, p1, p2, k3]
    P: [12 個值, 列優先]          # 選填：已校正影像用
    R: [9 個值, 列優先]           # 選填：雙目校正旋轉
    rolling_shutter: true
    readout_s: 0.0               # 選填：rolling shutter 讀出時間（設計說明 09）
    source: ros_camera_calibration
depth:                            # 選填；雙目改用 stereo_baseline，見 23_stereo.md
  registered_to: color
  scale: 0.001
  range: [0.3, 5.0]
  noise: { a: 0.0015, b: 0.0019 } # sigma(z) = a + b z²
imu:                              # 選填
  rate_hz: 200
  gyro_noise: ...
  gyro_walk: ...
  acc_noise: ...
  acc_walk: ...
  T_cam_imu: [16 個值, 列優先]
  time_offset_s: 0.0
  source: kalibr
```

## 模式需求

| mode | 必要 | 選用 | 忽略 |
| --- | --- | --- | --- |
| mono | cameras.color | P（rectified） | depth, imu |
| rgbd | cameras.color, depth | P | imu |
| mono_imu | cameras.color, imu | P | depth |
| rgbd_imu | cameras.color, depth, imu | P | — |

`image_type: raw` 使用 K + D；`rectified` 使用 P 的左上 3×3，畸變為 0。

解析度：執行解析度與校正解析度不同時預設報錯，因為 webcam 換解析度常會裁切。
使用者確認只是等比例縮放時，可用 `allow_rescale` 自動縮放內參。

## 匯入格式

| 來源 | 偵測方式 | 對應 |
| --- | --- | --- |
| ROS camera_calibration（ost.yaml） | 有 `camera_matrix` 與 `distortion_model` | plumb_bob → pinhole_radtan；rational_polynomial → pinhole_rational；equidistant → kannala_brandt4 |
| OpenCV FileStorage | 第一行 `%YAML:1.0` | `camera_matrix`、`distortion_coefficients`、`image_width`、`image_height` |
| Kalibr camchain | 有 `cam0` 與 `intrinsics` | radtan → pinhole_radtan；equidistant → kannala_brandt4；`T_cam_imu` 寫入 imu |

匯入時合併進既有的 rig.yaml，只覆寫對應區段。

## 合理性檢查

- fx/fy 相差超過 5%：警告。
- 主點偏離影像中心超過 10%：警告。
- 針孔模型 |k1| > 1：警告，可能應改用魚眼模型。
- 影像邊界與內部格點的投影往返誤差 > 1e-3 px，或反投影失敗：錯誤（常見原因是畸變多項式在畫面邊緣折返）。

## 校正與驗證工具（anchora_calib）

- 標定板：棋盤格（`findChessboardCornersSB`）或 ChArUco（OpenCV objdetect）。
- 校正：張正友法（Zhang 2000），以 OpenCV `calibrateCamera` / `fisheye::calibrate` 求解；
  輸出整體 RMS 與每張影像的誤差，並統計影像覆蓋率。
- 驗證：用 rig.yaml 的內參與本專案自己的相機模型，把角點反投影成正規化座標，
  以 PnP 求出標定板位姿，再投影回影像計算誤差。這同時驗證了校正參數與本專案相機模型的實作。
  RMS < 0.5 px 為通過，0.5–1.0 px 為警告。

參考：Zhang 2000；Garrido-Jurado et al., "Automatic generation and detection of highly reliable
fiducial markers under occlusion", Pattern Recognition 2014（ArUco）。
