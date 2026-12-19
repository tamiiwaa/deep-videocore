# deep-videocore: Raspberry Pi 3 の GPU（VideoCore IV の QPU）で MobileNetV2 を動かす

[English](README.md)

torchvision の `mobilenet_v2`（ImageNet・224x224・1000 クラス）を、**Raspberry Pi 3 の VideoCore IV GPU の 12 個の QPU** で動かすリポジトリです。
GPU のドライバ類は使わず、ファームウェアの mailbox と連続メモリのデバイスだけを使います。計算はすべて float32 で、BatchNorm は畳み込みの重みに折り込み済み、ReLU6 はカーネルに融合しています。

何がどこで動くか:

| 部分 | 動く場所 |
|---|---|
| conv1・17 個の inverted residual ブロック・最後の 1x1 畳み込み・グローバル平均 pool（入力 3x224x224、出力 **1280 個**） | QPU（39 回の起動を順に実行） |
| 分類器（Linear 1280 -> 1000）・softmax・画像の読み込みと正規化 | CPU（`run_mnv2.py` の numpy） |

Pi 3 Model B+ での実測は QPU の部分で 1 枚あたり約 **67 ms**（[計測の目安](#計測の目安)）。

## 必要なもの

* **Raspberry Pi 3** と Linux。開発と、このリポジトリの値の計測はすべて **Raspberry Pi 3 Model B+（Rev 1.3、BCM2837）**・32 ビット ARM（armv7l、armhf）のユーザランドで行いました。
  ほかの VideoCore IV のボードや他の OS のリリースは試していません。計測に使った OS のリリースは記録していません。
  この README の手順（ビルド・`--check`・`--repeat`・画像の分類。普通のログインユーザで sudo なし）は、2026-12-17 に同じ種類のボード上の
  Raspberry Pi OS 12「bookworm」（32 ビット。カーネル 6.6.74+rpt-rpi-v7・gcc 12.2.0・Python 3.11.2・numpy 1.24.2・Pillow 9.4.0）で
  最初からやり直し、書いてあるとおりに動くことを確かめました。
* デバイスノード `/dev/vcio` と `/dev/vcsm-cma` があること（Raspberry Pi のカーネルが提供します）。ランタイムはこの上に 32 MiB の連続バッファを取ります（`qrt_cli --data-mib N` で変えられます）。
* Pi 側: `gcc`・`make`・Python 3・`numpy`。画像ファイルを分類するときだけ `Pillow`。
* PC 側（重みを作る）: Python 3・`numpy`・`torch`・`torchvision`。学習済みの重みは torchvision が初回に download.pytorch.org から取得します（キャッシュがあればそれを使います）。

### root は要りますか

`qrt_cli net-run`（`run_mnv2.py` が呼ぶもの）が開くのは `/dev/vcio`（ファームウェアの mailbox）と `/dev/vcsm-cma`（連続メモリ）だけです。
開発に使ったボードでは、**通常のログインユーザで sudo なし**で動かしました。これらのノードが root だけに許されている環境では `cannot open /dev/vcio: Permission denied`
（`/dev/vcsm-cma` でも同様）と出ます。そのときはノードの所有グループ（たいてい `video`）にユーザを加えるか、`sudo` で実行してください。
`/dev/mem`（root のみ）を使うのは `qrt_cli run --pctr` という性能カウンタの任意の機能だけで、`run_mnv2.py` は使いません。

## 手順

**PC** で（1 回だけ）:

```sh
pip install numpy torch torchvision git+https://github.com/nineties/py-videocore@43fbb6b6b447b91c200aaf84e6d0cd2a765964e4
python3 tools/build_kernels.py --write   # -> pack/*.code.bin（kernels/ からアセンブルし、pack/pack.meta と照合）
python3 tools/make_weights.py        # -> weights.bin (8.9 MB)・fc.npz (5.1 MB)・labels.txt
python3 tools/make_reference.py      # -> ref_in.bin・ref_out.bin（固定入力に対する torch の答え）
```

生成したファイルごとリポジトリを Pi に写します。PC で作った `*.o` や `runtime/qrt_cli` は写さないでください:

```sh
rsync -av --exclude '*.o' --exclude '*.so' --exclude runtime/qrt_cli ./ pi@raspberrypi.local:deep-videocore/
```

**Pi** で:

```sh
cd deep-videocore
make -C runtime qrt_cli                                  # runtime/qrt_cli を作る
python3 run_mnv2.py --check ref_in.bin ref_out.bin       # QPU の結果を torch と照合する（PASS になるはず）
python3 run_mnv2.py photo.jpg                            # 画像の上位 5 クラス
python3 run_mnv2.py photo.jpg --repeat 20                # + QPU の部分 20 回の best・median の時間
```

`--check` は `max|q - y| / max|y| <= 1e-3`（`q` は QPU の出力 1280 個、`y` は torch の値）で合格にします。
`make_weights.py` と `make_reference.py` には同じモデルを使ってください（どちらも既定は学習済みの重みで、どちらも `--random` で乱数のテスト用モデルになります）。

`run_mnv2.py` の主なオプション: `--in FILE`（正規化済みの float32 3x224x224 CHW の生の入力）・`--per-step`（39 個のステップごとの時間）・
`--dry`（ファイルと pack の検査だけ。QPU は開かない）・`--squash`（256 に縮めて中央を切り出す代わりに画像全体を 224x224 にする）・`--top N`。

### PC でファイルを確かめる（Pi なしで）

```sh
make -C runtime qrt_cli
python3 run_mnv2.py --in ref_in.bin --dry
# QRT net dry ok steps=39 call=39 ... arena=12254912 weights=8891456
```

`pack/`・`net.meta`・`weights.bin`・入力を読んで検査します。QPU には触れません。

## しくみ

`pack/net.meta` が畳み込み部分全体を **39 ステップ**（1 ステップ = 12 QPU での 1 回の起動）・ステップ間のメモリ領域（blob）・重みの並び（`const` 行）として記述します。
`weights.bin` はその重みの並びに、ネットワークの重みを入れたものです。`runtime/qrt_cli net-run` はカーネルと重みを GPU から見えるメモリに 1 回だけ置き、入力を写し、
39 ステップを順に流し（各ステップの完了はカーネルが書くフラグで待ちます）、出力の 1280 個を写し出して時間を表示します。`run_mnv2.py` はその外側のラッパ（前処理・分類器・照合・時間の表示）です。

`pack/net.meta` の層名（`convclip_N` = 畳み込み + ReLU6、`convdwclip_N` = 3x3 depthwise + ReLU6、`conv_N` = 活性化なしの 1x1 の projection）は、
`tools/make_weights.py` の表 `LAYERS` で torchvision のモジュールに対応づけています。スクリプトは各モジュールの形・カーネル・ストライドを表と照合します。
隣り合う層をまとめて 1 回の起動にしている箇所がある（例: expand の 1x1 + depthwise 3x3）ので、52 層が 39 ステップになります。

## ディレクトリ

```
README.md, README.ja.md
run_mnv2.py            Pi で実行: 画像 -> QPU -> 上位 5 クラス。--check・--repeat・--dry
runtime/               C ランタイム（qrt_cli・libqrt.so）: カーネルの読み込み・GPU メモリ・mailbox・39 ステップの実行器
  Makefile
pack/                  コンパイル済みのカーネル
  pack.meta            カーネルと call の記述
  *.code.bin           QPU の機械語（機械語ごとに 1 ファイル。同じ機械語の 2 つのカーネルは 1 ファイルを共有する。tools/build_kernels.py --write で作る。コミットしない）
  net.meta             39 ステップ・メモリ領域・重みの並び
kernels/               カーネルのソース（Python。py-videocore のアセンブラ DSL）
tools/
  make_weights.py      PC: torchvision -> weights.bin・fc.npz・labels.txt（BatchNorm を畳み込み済み）
  make_reference.py    PC: 固定入力と torch の答え -> ref_in.bin・ref_out.bin
  build_kernels.py     PC: kernels/ をアセンブルして pack/*.code.bin を作り、pack/pack.meta と照合する
```

生成物でコミットしないもの: `pack/*.code.bin`・`weights.bin`・`fc.npz`・`labels.txt`・`ref_in.bin`・`ref_out.bin`・`runtime/qrt_cli`・`runtime/libqrt.so`。

## カーネルのソースと検証

`pack/*.code.bin` は QPU の機械語です。コミットはしません。`kernels/` の Python のソースからアセンブルして作ります。ソースは [py-videocore](https://github.com/nineties/py-videocore) の
`@qpu` 内部 DSL のアセンブラで書いてあります（このリポジトリはコミット `43fbb6b6b447b91c200aaf84e6d0cd2a765964e4` で作りました）。`tools/build_kernels.py` が全ソースを
アセンブルし、語数と SHA-256 を `pack/pack.meta` に記録したものと比べて、カーネルごとに OK か NG を表示します。
`--write` を付けると `pack/*.code.bin` を書き出します（照合が合ったカーネルだけを書くので、違う版の py-videocore で壊れた pack ができることはありません）。
`pack/*.code.bin` がすでにあるときは、アセンブルした結果とも比べます。

```sh
pip install numpy git+https://github.com/nineties/py-videocore@43fbb6b6b447b91c200aaf84e6d0cd2a765964e4
python3 tools/build_kernels.py --write    # pack/*.code.bin を作る。--write を外すと照合だけ
# pip を使わず、チェックアウトから使うなら:
#   git clone https://github.com/nineties/py-videocore && git -C py-videocore checkout 43fbb6b6b447b91c200aaf84e6d0cd2a765964e4
#   PYTHONPATH=$PWD/py-videocore python3 tools/build_kernels.py --write
```

要るのは py-videocore のアセンブラだけです（Pi も GPU も要りません。その requirements の `rpi-vcsm`・`ioctl-opt` も要りません）。`build_kernels.py` は Python 3.9 以上が要ります。
`runtime/` は py-videocore を使いません。オプション（`--root`・`--py-videocore`・`--write`）は `tools/build_kernels.py` の冒頭を見てください。

## 計測の目安

`qrt_cli net-run` で測った QPU の部分の時間です（入力を写す・39 ステップ・1280 個を写し出す。**画像の前処理・分類器・プロセスの起動時の 1 回きりの処理は含みません**）:

| 日付 | 何 | 値 | 条件 |
|---|---|---|---|
| 2026-12-15 | QPU の部分（39 ステップのネットワーク全体） | **best 66.9 ms・median 67.6 ms**（3 回の計測: 67.6・66.9・68.1） | Pi 3 Model B+・12 QPU・CPU の governor は `performance`・温度 47〜52 ℃・実行中のスロットリングなし（起動後にいちど制限が掛かったことを示す履歴ビットだけが立っていた） |
| 2026-12-13 | 目安: ncnn（CPU・float32・4 スレッド）、分類器を含むネットワーク全体 | min 119.8 ms（1 スレッドは min 201.6 ms） | 同じボード・同じ governor |

* 時間は governor が `performance` で、ボードがスロットリングしていないときだけ意味があります（`vcgencmd get_throttled` で確認）。熱くなった Pi は自分で遅くなります。
* `run_mnv2.py` は起動のたびに QPU を開き、カーネルと 8.9 MB の重みを置きます（`open ...` として ms で表示）。長く動かすプロセスの 1 枚あたりの時間は `--repeat` で見られます。
* 数値の一致: 作者の乱数の重みのテスト用モデルで、ネットワーク全体の QPU の結果は ncnn の CPU の結果と相対誤差 1.2e-5 で一致しました（最大の絶対差 ÷ 出力の最大値。2026-12-15）。
  ImageNet の精度評価はしていません。`run_mnv2.py --check` は固定の入力 1 つについて torch と比べるだけです。
  学習済みの重みと `tools/make_reference.py` が作る `ref_in.bin`（乱数の画素）では、`--check` は `max|q-y|/max|y| = 1.1e-4`（上限 1e-3。2026-12-17）、
  2 枚の写真（猫・コーヒー）の top-5 は torch と同じクラス・同じ順位・同じ確率（小数 2 桁）でした。

## 制限

* 入力は **224x224 RGB・batch 1** でカーネルに固定されています。ほかの大きさは使えません。
* QPU で動くのは畳み込み部分だけです。分類器（と softmax）は CPU です（分類器を QPU に置く版は、作者の計測では CPU より遅くなりました）。
* float32 のみで、量子化はありません。
* QPU を使えるのは同時に 1 プロセスだけです（ランタイムはスレッドセーフでなく、GPU の mailbox を使います）。
  終わらない起動があると、ランタイムは 900 ms で諦めて以後の call を拒否します。不正な QPU プログラム（例: デッドロックするもの）で Pi のファームウェアが止まり、再起動まで戻らなかったことがあるので、自作のカーネルを流すときは注意してください。
* 動作確認は 1 種類のボードだけです（必要なものを参照）。

## トラブルシューティング

* `qrt_cli not found`: 実行するマシンで `make -C runtime qrt_cli` を実行してください。
* `.code.bin not found: ...`: `pack/*.code.bin` はコミットしていません。PC で `python3 tools/build_kernels.py --write` を実行し
  （「カーネルのソースと検証」を参照）、`pack/` を Pi に写してください。
* 警告でコンパイルが止まる（フラグに `-Werror` が入っています）: `make -C runtime WERROR=`。
* `cannot open /dev/vcio` / `cannot open /dev/vcsm-cma`: デバイスが無いか、権限がありません（「root は要りますか」を参照）。ノード自体が無ければ、そのカーネルは提供していません。
* `weights FILE are N bytes, but net.meta says M bytes`: `weights.bin` がこの `pack/net.meta` で作ったものではありません。`tools/make_weights.py` をやり直してください。
* `--check` が最初から失敗する: `weights.bin` と `ref_*.bin` が同じモデルから作られているか確かめてください（どちらも学習済み、またはどちらも `--random`）。

## ライセンス

MIT ライセンスです。[LICENSE](LICENSE) を参照してください。
