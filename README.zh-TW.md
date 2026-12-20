# deep-videocore

[English](README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | 繁體中文 | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Português](README.pt-BR.md) | [Русский](README.ru.md)

deep-videocore 在 Raspberry Pi 的 VideoCore IV QPU 上執行深度學習推論，
提供 C 執行階段與針對固定張量形狀最佳化的 QPU 核心程式。

執行 MobileNetV2 時，相較於使用 4 個 CPU 執行緒的 ncnn，deep-videocore 的推論速度在
**Pi 3 Model B+ 上為 1.6 倍**，在 **Pi Zero 2 W 上為 1.7 倍**。實測結果見[效能測試](#效能測試)。

## 支援的模型

| 模型 | 權重 | 輸入 | 輸出 |
| --- | --- | --- | --- |
| MobileNetV2 | torchvision `IMAGENET1K_V1` | 1 × 3 × 224 × 224（FP32、NCHW） | 1,000 個類別的機率 |

MobileNetV2 從第一層卷積到 softmax 都在 QPU 上執行。影像前處理和 top-k 類別篩選由 CPU 完成。

## 系統需求

- **開發板** — Raspberry Pi Zero、1、2 或 3（VideoCore IV）。已在執行 64 位元
  Raspberry Pi OS Trixie 的 Raspberry Pi 3 Model B+ 和 Raspberry Pi Zero 2 W 上測試。
- **主機電腦** — Python 3（含 venv 和 pip）、Git 和 rsync。
- **Pi** — GCC、Make、Python 3、NumPy 和 rsync。分類影像檔案另需 Pillow。

一次請只執行一個推論行程。

## 設定 Pi

執行階段使用韌體信箱（`/dev/vcio`）和 VCSM-CMA（`/dev/vcsm-cma`）。
較新版本的 Raspberry Pi OS 預設會將 `/dev/vcio` 設為 `crw------- root root`。
請授予 `video` 群組存取權限，並將執行推論的使用者加入群組。

```sh
echo 'KERNEL=="vcio", GROUP="video", MODE="0660"' | \
  sudo tee /etc/udev/rules.d/99-vcio.rules
sudo usermod -aG video "$USER"
```

編輯 `/boot/firmware/config.txt`（Bookworm 之前為 `/boot/config.txt`），將
`dtoverlay=vc4-kms-v3d` 和 `dtoverlay=vc4-fkms-v3d` 所在行註解掉，再加入下列設定。
編輯完成後重新啟動 Pi。

```ini
gpu_mem=128
dtoverlay=cma,cma-128
```

## 快速入門

### 1. 在主機電腦上準備 MobileNetV2

以下指令會組譯 QPU 核心程式、轉換預先訓練的權重，並產生用於在 Pi 上驗證輸出的參考資料。
torchvision 會在首次執行時下載權重。

```sh
git clone https://github.com/tamiiwaa/deep-videocore.git
cd deep-videocore
python3 -m venv .venv
. .venv/bin/activate
python -m pip install numpy torch torchvision \
  git+https://github.com/Idein/py-videocore@43fbb6b6b447b91c200aaf84e6d0cd2a765964e4
python tools/build_kernels.py --write
python tools/make_weights.py
python tools/make_reference.py
```

### 2. 將檔案傳到 Pi

請將 `user@raspberrypi.local` 換成你的 Pi 的 SSH 登入位址。

```sh
rsync -av --exclude='*.o' --exclude='*.so' --exclude='qrt_cli' \
  runtime pack run_mnv2.py weights*.bin fc.npz labels.txt ref_*.bin \
  user@raspberrypi.local:deep-videocore/
```

### 3. 在 Pi 上建置並執行

```sh
cd deep-videocore
make -C runtime qrt_cli
python3 run_mnv2.py --check ref_in.bin ref_out.bin
python3 run_mnv2.py /path/to/photo.jpg
```

`--check` 會比對 QPU 的輸出和 PyTorch 的參考輸出，通過時顯示 `PASS`。
將 `/path/to/photo.jpg` 換成 Pi 上的影像檔，即可顯示機率最高的五個類別。

使用 `--repeat 20` 可測量重複執行的時間，使用 `--help` 可查看所有選項。

## 效能測試

在 64 位元 Raspberry Pi OS Trixie 上測得的 MobileNetV2（224 × 224）推論延遲中位數。

| 實作 | Pi 3 Model B+ | Pi Zero 2 W |
| --- | ---: | ---: |
| **deep-videocore（VideoCore IV、FP32）** | **70.2 ms** | **71.2 ms** |
| ncnn（CPU、4 個執行緒） | 113.8 ms | 121.7 ms |
| ncnn（CPU、1 個執行緒） | 163.8 ms | 201.8 ms |

## 儲存庫結構

- [runtime/](runtime) — 負責配置記憶體和派送 QPU 工作的 C 執行階段。
- [kernels/](kernels) — 以 [py-videocore](https://github.com/Idein/py-videocore) DSL 撰寫的 QPU 組合語言原始碼。
- [pack/](pack) — 核心程式的中繼資料及模型執行計畫。
- [tools/](tools) — 組譯核心程式、轉換權重及產生參考資料的工具。

## 授權

[MIT 授權](LICENSE)。py-videocore 的署名與授權資訊見
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
