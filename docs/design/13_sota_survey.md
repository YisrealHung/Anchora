# 設計說明 13：其他 SOTA 系統的做法評估（不只 ORB-SLAM3）

日期：2026-10-30

## 0. 目的與限制

到目前為止，Anchora 的改進方向主要對照 ORB-SLAM3。這份報告檢視其他代表性系統，找出能解決
Anchora **現有缺口**的做法。評估時的限制：

- **CPU、即時、低延遲**（目前每幀 p95 約 13–20 ms）。
- **授權**：Anchora 是 Apache-2.0。GPL 專案只能參考論文；BSD / MIT / Apache 的程式碼可以參考，
  必要時可移植（保留版權聲明）；非商用授權（CC BY-NC-SA、SuperPoint）一律不用。

### Anchora 目前的缺口（依量測）

| 缺口 | 量測 | 紀錄 |
| --- | --- | --- |
| 1. 單目長時間純旋轉時追丟、要等上百幀才能重新初始化 | rpy 有位姿的幀 70–80%（ORB-SLAM3 98.8%） | `2026-10-30_mono_coverage.md` |
| 2. 單目尺度漂移 | 固定錨點後 xyz 1.6 cm（ORB-SLAM3 0.9 cm）；沒有回到舊區域時無法修正 | `2026-10-30_mono_orb_map.md` |
| 3. RGB-D 快速轉動後分段 | desk 在 WSL 上 3 次都是 2 段 | `2026-10-30_vs_orbslam3_wsl.md` |
| 4. 舊點的重新辨識能力 | ORB 在模糊、視角變化下找不回地標；單目重新定位沒有可量測的好處 | 同上 |

## 1. 調查的系統與授權

授權於 2026-10-30 由各 GitHub 儲存庫的 LICENSE 確認。

| 系統 | 類型 | 授權 | 對 Anchora 的意義 |
| --- | --- | --- | --- |
| ORB-SLAM3 | 特徵點、BA、迴路閉合 | GPL-3.0 | 只參考論文（現況） |
| DSO / LDSO | 直接法（光度誤差）、滑動視窗；LDSO 加迴路閉合 | GPL-3.0 | 只參考論文 |
| SVO Pro | 半直接法、深度濾波器 | GPL-3.0 | 只參考論文 |
| VINS-Mono / VINS-Fusion、OpenVINS | 視覺慣性 | GPL-3.0 | 只參考論文 |
| **Basalt** | 視覺慣性、滑動視窗 + 邊緣化、非線性因子恢復 | **BSD-3-Clause** | 程式碼可參考 |
| **OKVIS / OKVIS2** | 關鍵幀視覺慣性 SLAM | **BSD（3 條款）** | 程式碼可參考 |
| **Kimera-VIO** | 視覺慣性 + 位姿圖 | **BSD-2-Clause** | 程式碼可參考 |
| **DROID-SLAM** | 深度學習、稠密光流、BA | **BSD-3-Clause** | 需要 GPU；只能當離線對照 |
| **DPVO / DPV-SLAM** | 深度學習、patch 光流；DPV-SLAM 加兩種迴路閉合 | **MIT** | 需要 GPU；迴路閉合的設計可參考 |
| MASt3R-SLAM | 3D 重建先驗、稠密 | CC BY-NC-SA 4.0 | **不可用**（非商用） |
| stella_vslam（OpenVSLAM 的分支） | 特徵點 SLAM | BSD-2-Clause | 前身 OpenVSLAM 曾因與 ORB-SLAM2 的相似性下架，**避免參考程式碼** |
| **XFeat** | 學習式特徵（CPU 即時） | **Apache-2.0** | 可直接使用 |
| **LightGlue** | 學習式匹配 | **Apache-2.0**（含權重） | 可用，但 CPU 上較慢 |
| **ALIKED** | 學習式特徵 | **BSD-3-Clause** | 可用 |
| **DISK** | 學習式特徵 | **Apache-2.0** | 可用 |
| SuperPoint（Magic Leap 官方） | 學習式特徵 | 學術非商用 | **不可用** |

## 2. 各缺口的解法比較

### 缺口 1：純旋轉（影響最大）

| 做法 | 來源 | 原理 | 評估 |
| --- | --- | --- | --- |
| 放寬視差要求 | ORB-SLAM | 插入關鍵幀時降低視差門檻 | Anchora 的暫定點已是類似的權宜做法；實測（方案 A）越放寬越糟 |
| **模型選擇：一般運動 / 純旋轉** | Gauglitz et al. 2012；Pirchheim et al. ISMAR 2013 | 關鍵幀之間分辨「一般運動」與「純旋轉」；純旋轉時只估旋轉，並把這些關鍵幀組成**局部全景地圖**，登記到 3D 地圖中，等有平移再三角化 | **直接對應缺口 1**。旋轉由 2D-2D 對應即可求（2 點 RANSAC），不需要深度，也不必假設深度 |
| **延遲三角化** | DT-SLAM（Herrera et al. 3DV 2014） | 沒有足夠基線的軌跡保持為 2D 特徵，在 BA 中以**只約束旋轉 / 對極**的殘差參與；等有足夠基線的關鍵幀再三角化 | 與上一項互補：沒有深度的軌跡**仍然對位姿有貢獻**，取代「假設深度」的暫定點 |
| 深度濾波器 | SVO（Forster et al.） | 每個新點是一個逆深度的機率種子，每幀以新觀測更新，收斂後才變成地圖點 | 讓地圖在小平移時補充得更快；實作量中等 |
| 慣性量測（陀螺儀） | Basalt、OKVIS2、VINS | 旋轉直接由陀螺儀積分，視覺失效時也不會斷 | 最穩健，但需要 IMU 硬體；TUM fr1 沒有陀螺儀資料，無法在現有資料集驗證 |

**結論**：Anchora 的暫定點相當於「假設深度」。文獻中更穩健的做法是**不假設深度**：純旋轉時改用只估旋轉的模型（Pirchheim 2013），
並讓沒有深度的軌跡以只約束旋轉的殘差參與 BA（DT-SLAM）。這也解釋了方案 B 第一版的失敗：暫定點幾乎與任何旋轉都吻合，無法替位姿作證。

### 缺口 2：單目尺度漂移

| 做法 | 來源 | 評估 |
| --- | --- | --- |
| 舊地標固定錨點 | （已完成） | 只在回到看過的區域時有效 |
| **以幾何鄰近偵測迴路** | DPV-SLAM（MIT） | 不用詞袋：以目前估計的位置找出「應該看過」的舊關鍵幀，再用特徵確認。Anchora 已有 ORB 地標與關鍵幀位姿，可直接沿用 |
| **Sim(3) 位姿圖最佳化** | LDSO、DPV-SLAM、ORB-SLAM | 偵測到迴路後，以 Sim(3) 位姿圖修正**整段**的尺度與位置；Ceres 即可實作 |
| 視覺慣性 | Basalt、OKVIS2 | 加速度計讓尺度可觀測；同樣需要 IMU |

### 缺口 3、4：重新辨識、重新定位、分段

| 做法 | 來源 | 評估 |
| --- | --- | --- |
| **XFeat**（取代或補充 ORB） | Potje et al. CVPR 2024（Apache-2.0） | 為 CPU 設計的學習式特徵，對模糊與視角變化比 ORB 穩定。用 ONNX 由 OpenCV DNN 執行，不需新增大型相依。可先用 `anchora_features` 量測重複率，與 ORB 比較 |
| LightGlue | Apache-2.0 | 匹配品質好，但 CPU 上每對影像需數十毫秒以上，只適合在追丟後的重新定位使用 |
| 開新段後持續重新定位，找到後合併 | ORB-SLAM3 Atlas（論文）、DPV-SLAM | 對應缺口 3：先以深度開新段，背景持續嘗試；找到舊地圖時把新段以剛體（RGB-D）或 Sim(3)（單目）轉回原座標系 |

### 不建議採用

- **DROID-SLAM、DPVO、MASt3R-SLAM**：精度高，但需要 GPU，不符合 CPU 低延遲的目標；MASt3R-SLAM 又是非商用授權。DROID-SLAM 與 DPVO 授權寬鬆，可在 GPU 機器上當**離線精度上限的對照組**。
- **直接法（DSO）**整體移植：TUM fr1 是捲簾快門、自動曝光，直接法在這類資料上表現不佳；而且 DSO 是 GPL。

## 3. 建議路線

| 順序 | 項目 | 參考 | 預期效果 | 工作量 |
| --- | --- | --- | --- | --- |
| 1 | **純旋轉模式 + 延遲三角化**：一般運動 / 純旋轉模型選擇；純旋轉時只估旋轉、位置保持；沒有深度的軌跡以對極 / 旋轉殘差參與 BA；有視差後再三角化 | Pirchheim 2013、DT-SLAM 2014（論文） | rpy 覆蓋率 70–80% → 目標 90% 以上；追丟後可立即接續，不必等兩視圖初始化 | 中到大 |
| 2 | **XFeat 重複率實驗**：先用 `anchora_features` 比較 XFeat 與 ORB 在 TUM 的重複率與耗時，有效再取代關鍵幀 ORB | XFeat（Apache-2.0） | 地標找回率、重新定位成功率上升 | 小（實驗）→ 中（整合） |
| 3 | **幾何鄰近迴路 + Sim(3) 位姿圖** | DPV-SLAM（MIT）、LDSO（論文） | 單目尺度漂移、RGB-D 長序列漂移 | 中到大 |
| 4 | **開新段後持續重新定位並合併段落** | ORB-SLAM3 Atlas（論文） | RGB-D desk 不分段 | 中 |
| 5 | 視覺慣性（若目標硬體有 IMU） | Basalt、OKVIS2（BSD） | 純旋轉與尺度的根本解法 | 大；需要有 IMU 的資料集（例如 EuRoC、TUM-VI） |

建議先做 1：它對應目前最大的缺口，且方案 A、B 的結果已經指出暫定點這條路走不下去。2 可以平行進行（只是量測）。

## 參考文獻

- Gauglitz, Sweeney, Ventura, Turk & Höllerer, "Live Tracking and Mapping from Both General and Rotation-Only Camera Motion", ISMAR 2012。
- Pirchheim, Schmalstieg & Reitmayr, "Handling Pure Camera Rotation in Keyframe-Based SLAM", ISMAR 2013（[PDF](https://arbook.icg.tugraz.at/schmalstieg/Schmalstieg_258.pdf)）。
- Herrera, Kim, Kannala, Pulli & Heikkilä, "DT-SLAM: Deferred Triangulation for Robust SLAM", 3DV 2014（[NVIDIA Research](https://research.nvidia.com/publication/2014-12_dt-slam-deferred-triangulation-robust-slam)）。
- Forster, Pizzoli & Scaramuzza, "SVO: Fast Semi-Direct Monocular Visual Odometry", ICRA 2014。
- Engel, Koltun & Cremers, "Direct Sparse Odometry", TPAMI 2018；Gao et al., "LDSO", IROS 2018。
- Usenko et al., "Visual-Inertial Mapping with Non-Linear Factor Recovery"（Basalt）, RA-L 2020。
- Teed & Deng, "DROID-SLAM", NeurIPS 2021；Teed, Lipson & Deng, "Deep Patch Visual Odometry", NeurIPS 2023；
  Lipson, Teed & Deng, "Deep Patch Visual SLAM", ECCV 2024（[arXiv](https://arxiv.org/pdf/2408.01654)）。
- Murai, Dexheimer & Davison, "MASt3R-SLAM", CVPR 2025（[CVF](https://openaccess.thecvf.com/content/CVPR2025/html/Murai_MASt3R-SLAM_Real-Time_Dense_SLAM_with_3D_Reconstruction_Priors_CVPR_2025_paper.html)）。
- Potje et al., "XFeat: Accelerated Features for Lightweight Image Matching", CVPR 2024；Lindenberger, Sarlin & Pollefeys, "LightGlue", ICCV 2023（[GitHub](https://github.com/cvg/LightGlue)）。
- Rosinol et al., "Kimera"（[Kimera2, arXiv](https://arxiv.org/abs/2401.06323)）。
