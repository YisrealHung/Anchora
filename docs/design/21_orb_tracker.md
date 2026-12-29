# 設計說明 21：用 ORB 描述子追蹤（已移除）

狀態：**2026-12-29 移除，以下只作為紀錄。** 最後一版在提交 `f571f7f`。

- **原因**：六條 TUM 的即時誤差中位數都比光流差，`fr1_room`、`fr2_desk`、`fr3` 是 1.5–2.2 倍；設計說明 22 的三個開關全開時也都較差。
  跟丟沒有看出差別，每幀時間也沒有優勢。見[比較紀錄](../validation/2026-12-28_orb_tracker.md)與
  [正式比較](../validation/2026-12-29_fixed_keyframes.md)。
- **沒測過**：低幀率，或兩幀之間移動很大的情況。
- **仍然保留**：ORB 特徵本身。關鍵幀用它認出舊地標、找迴路、重新定位（[設計說明 12](12_orb_keyframe_map.md)）。

依據：下列公開文獻與 OpenCV；未參考任何 GPL 專案原始碼。

## 為什麼要有第二種

光流從上一張影像一路跟過來，點只要有一幀跟不上，這條軌跡就斷了，之後就算又看得到也只能當新的點。
ORB 是比對描述子：點消失幾幀後，只要再被找到，就能接回原來的編號，後端的地圖點也跟著繼續使用。

兩種做法各有代價，當時由使用者選：

| | 光流 `klt`（預設） | ORB `orb` |
| --- | --- | --- |
| 找回同一點的方法 | 跟著亮度移動 | 比對描述子 |
| 中斷幾幀後 | 接不回來 | 10 幀內可以接回 |
| 位置精度 | 次像素，較準 | 以該層的像素為單位，細的幾層再做次像素修正 |
| 單目 | 可用 | 不支援 |

實測的差別見 [光流與 ORB 比較](../validation/2026-12-28_orb_tracker.md)。

## 當時的選法

```
anchora_run --tum DIR --rig rig.yaml --tracker orb
```

或在前端設定檔寫 `tracker: orb`（`config/frontend.yaml`，ROS 2 節點用參數 `frontend_config` 指定）。
命令列優先於設定檔。關鍵幀、視窗 BA、迴路等後端完全相同。

## 流程（每幀）

1. **找點**（`detectOrbParallel`）：8 層金字塔各自平行找 FAST 角點，用 Harris 響應挑較強的，再依 8×6 格分散，
   共 1000 個。某一層的角點不夠時，把 FAST 門檻由 20 降為 7：模糊的影像用 20 只找得到約 30 個點。
2. **次像素修正**（`refineOrb`）：0–3 層的點移到附近真正的角點；移動超過該層一個像素就保留原位置。
3. **預測位置**：每條軌跡依角速度預測現在應該在哪裡，還沒找回的軌跡也一樣。
4. **第一輪比對**：預測位置周圍 40 px 內、相差最多 1 層的特徵。漢明距離 ≤ 50，而且要 ≤ 次佳的 0.8 倍。
   一個特徵只能給一條軌跡，給距離最小的。
5. **第二輪比對**：第一輪的配對以 RANSAC 估計一個仿射變換，修正預測位置，剩下的軌跡在 12 px 內再找一次。
   角速度突然改變時，靠這一步補回來。
6. **對極幾何**：只檢查上一幀也看得到的軌跡，門檻是光流的 2 倍。
7. **記憶**：沒找到的軌跡保留 10 幀；沒有配到軌跡的特徵成為新軌跡。

## 和後端的關係

後端用編號認地圖點。一個點的軌跡中斷後，只要視窗內還有關鍵幀的觀測，地圖點就會留著
（`MonocularOdometry::pruneMap`），所以接回編號就等於接回地圖點，後端不需要修改。

`TrackerStats` 沿用原本的欄位：`lost_klt` 在這裡是「這一幀沒有找回」，`lost_fb` 永遠是 0。

## 不適用的設定

- `use_clahe`、`klt_*`、`max_features`、`min_distance_px`、`redetect_*` 只影響光流。
  所以搭配 `config/frontend_orbbec.yaml` 使用時，裡面的 CLAHE 沒有作用。
- `min_track_correlation`（全黑影像檢查）也只影響光流。雜訊的描述子前後兩幀不會相符，合成測試中幾乎沒有假軌跡，
  但沒有用真實的關燈錄影驗證過。

## 參數

| 參數 | 預設 | 說明 |
| --- | --- | --- |
| `tracker` | `klt` | `klt` 或 `orb` |
| `orb_features` | 1000 | 每幀的特徵數 |
| `orb_memory_frames` | 10 | 找不到的軌跡保留幾幀 |
| `orb_max_hamming` | 50 | 描述子距離上限（共 256 位元） |
| `orb_max_ratio` | 0.8 | 最佳與次佳距離的比值上限 |
| `orb_search_px` | 40 | 第一輪搜尋半徑 |
| `orb_refine_px` | 12 | 第二輪搜尋半徑 |

## 限制

- 多台相機、IMU、輪式里程計的程式路徑相同，但沒有用 ORB 追蹤實測過。
- 關鍵幀的地標仍在背景另外抽一次 ORB，沒有共用這裡的結果。

## 參考文獻

- E. Rublee et al., "ORB: An Efficient Alternative to SIFT or SURF", ICCV 2011.
- E. Rosten and T. Drummond, "Machine Learning for High-Speed Corner Detection", ECCV 2006.
- C. Harris and M. Stephens, "A Combined Corner and Edge Detector", 1988.
- D. Lowe, "Distinctive Image Features from Scale-Invariant Keypoints", IJCV 2004（次佳比值檢查）.
- R. Mur-Artal et al., "ORB-SLAM: A Versatile and Accurate Monocular SLAM System", T-RO 2015
  （分格偵測、角點不夠時降低門檻；只參考論文）.
