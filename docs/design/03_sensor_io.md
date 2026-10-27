# 設計說明 03：感測器輸入與錄製

狀態：已實作（階段 1）。

## 時間戳

所有量測都帶 `int64` 奈秒時間戳。webcam 沒有硬體時間戳，取 `grab()` 成功當下的
`steady_clock`；之後加入 IMU 時，兩者用同一個時鐘來源。

## ImageSource 介面

```
bool next(ImageFrame* frame);   // false = 資料結束或裝置錯誤
```

實作：
- `WebcamSource`：OpenCV VideoCapture。Windows 預設用 Media Foundation，
  並嘗試關閉自動對焦（不是每台 webcam 都支援，失敗時印出警告）。
- `EurocSource`：讀取 EuRoC MAV 資料集格式（`mav0/cam0/data.csv` + `data/<ts>.png`）。

## 錄製格式

`Recorder` 直接寫成 EuRoC 的目錄格式，所以錄下的資料和公開資料集用同一個讀取器重播：

```
<out>/mav0/cam0/data.csv        #timestamp [ns],filename
<out>/mav0/cam0/data/<ts>.png
```

影像以 PNG 無損儲存，避免二次壓縮影響特徵追蹤。

參考：Burri et al., "The EuRoC micro aerial vehicle datasets", IJRR 2016（僅參考其公開的資料格式）。
