# deep-videocore

[English](README.md) | 日本語 | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Português](README.pt-BR.md) | [Русский](README.ru.md)

deep-videocore は、Raspberry Pi の VideoCore IV QPU で深層学習モデルの推論を実行します。
C ランタイムと、固定のテンソル形状に特化した QPU カーネルを備えています。

MobileNetV2 の推論は、CPU 4 スレッドの ncnn と比べて **Pi 3 Model B+ で 1.6 倍**、
**Pi Zero 2 W で 1.7 倍**高速です。実測値は[ベンチマーク](#ベンチマーク)を参照してください。

## 対応モデル

| モデル | 重み | 入力 | 出力 |
| --- | --- | --- | --- |
| MobileNetV2 | torchvision の `IMAGENET1K_V1` | 1 × 3 × 224 × 224（FP32、NCHW） | 1,000 クラスの確率 |

MobileNetV2 は最初の畳み込みから softmax までを QPU で実行します。画像の前処理と
上位クラスの選出は CPU で行います。

## 動作環境

- **対応ボード** — Raspberry Pi Zero, 1, 2, or 3（VideoCore IV）。64 ビット版
  Raspberry Pi OS Trixie を搭載した Raspberry Pi 3 Model B+ と Raspberry Pi Zero 2 W で動作確認済み。
- **ホスト PC** — Python 3（venv、pip）、Git、rsync。
- **Pi** — GCC、Make、Python 3、NumPy、rsync。画像ファイルを分類する場合は Pillow も必要です。

推論プロセスは一度に一つ実行してください。

## Pi の設定

ランタイムはファームウェアのメールボックス（`/dev/vcio`）と VCSM-CMA（`/dev/vcsm-cma`）を使います。
最近の Raspberry Pi OS では `/dev/vcio` が既定で `crw------- root root` になります。
`video` グループにアクセス権を付与し、実行するユーザーをこのグループに追加します。

```sh
echo 'KERNEL=="vcio", GROUP="video", MODE="0660"' | \
  sudo tee /etc/udev/rules.d/99-vcio.rules
sudo usermod -aG video "$USER"
```

`/boot/firmware/config.txt`（Bookworm より前は `/boot/config.txt`）を開き、
`dtoverlay=vc4-kms-v3d` と `dtoverlay=vc4-fkms-v3d` の行をコメントアウトして、
以下の設定を追加します。編集後に Pi を再起動してください。

```ini
gpu_mem=128
dtoverlay=cma,cma-128
```

## クイックスタート

### 1. ホスト PC で MobileNetV2 を準備する

QPU カーネルをアセンブルし、学習済みの重みを変換して、Pi での動作確認に使う参照データを生成します。
重みは `tools/make_weights.py` の初回実行時に torchvision がダウンロードします。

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

### 2. Pi にファイルを転送する

`user@raspberrypi.local` は手元の Pi の SSH 接続先に置き換えてください。

```sh
rsync -av --exclude='*.o' --exclude='*.so' --exclude='qrt_cli' \
  runtime pack run_mnv2.py weights*.bin fc.npz labels.txt ref_*.bin \
  user@raspberrypi.local:deep-videocore/
```

### 3. Pi でビルドして実行する

```sh
cd deep-videocore
make -C runtime qrt_cli
python3 run_mnv2.py --check ref_in.bin ref_out.bin
python3 run_mnv2.py /path/to/photo.jpg
```

`--check` は QPU の出力を PyTorch の参照出力と照合し、成功すると `PASS` を表示します。
`/path/to/photo.jpg` を Pi 上の画像ファイルに置き換えると、予測の上位 5 クラスが表示されます。

`--repeat 20` で繰り返し実行時の時間を計測できます。オプション一覧は `--help` で確認できます。

## ベンチマーク

64 ビット版 Raspberry Pi OS Trixie で測定した MobileNetV2（224 × 224）の推論時間の中央値です。

| 実装 | Pi 3 Model B+ | Pi Zero 2 W |
| --- | ---: | ---: |
| **deep-videocore（VideoCore IV、FP32）** | **70.2 ms** | **71.2 ms** |
| ncnn（CPU、4 スレッド） | 113.8 ms | 121.7 ms |
| ncnn（CPU、1 スレッド） | 163.8 ms | 201.8 ms |

## リポジトリ構成

- [runtime/](runtime) — メモリ確保と QPU の起動を担う C ランタイム。
- [kernels/](kernels) — [py-videocore](https://github.com/Idein/py-videocore) の DSL で書いた QPU アセンブリ。
- [pack/](pack) — カーネルのメタデータとモデルの実行定義。
- [tools/](tools) — カーネルのアセンブル、重みの変換、参照データの生成。

## ライセンス

[MIT ライセンス](LICENSE)。py-videocore のクレジットは [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を参照してください。
