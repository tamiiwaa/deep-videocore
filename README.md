# deep-videocore

English | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Português](README.pt-BR.md) | [Русский](README.ru.md)

deep-videocore runs deep learning inference on the VideoCore IV QPUs in
Raspberry Pi boards. It provides a C runtime and QPU kernels specialized for
fixed tensor shapes.

For MobileNetV2, deep-videocore is **1.6× faster on the Pi 3 Model B+** and
**1.7× faster on the Pi Zero 2 W** than ncnn with four CPU threads. See the
[benchmark](#benchmark).

## Supported models

| Model | Weights | Input | Output |
| --- | --- | --- | --- |
| MobileNetV2 | torchvision `IMAGENET1K_V1` | 1 × 3 × 224 × 224 (FP32, NCHW) | 1,000 class probabilities |

The QPUs run MobileNetV2 from the first convolution through softmax. Image
preprocessing and top-k selection run on the CPU.

## Requirements

- **Board** — Raspberry Pi Zero, 1, 2, or 3 (VideoCore IV). Tested on the
  Raspberry Pi 3 Model B+ and Raspberry Pi Zero 2 W with 64-bit Raspberry Pi OS Trixie.
- **Host PC** — Python 3 with venv and pip, Git, and rsync.
- **Pi** — GCC, Make, Python 3, NumPy, and rsync. Classifying image files
  also requires Pillow.

Run one inference process at a time.

## Pi setup

The runtime uses the firmware mailbox (`/dev/vcio`) and VCSM-CMA (`/dev/vcsm-cma`).
On recent Raspberry Pi OS images, `/dev/vcio` defaults to `crw------- root root`.
Grant access to the `video` group and add your user to it.

```sh
echo 'KERNEL=="vcio", GROUP="video", MODE="0660"' | \
  sudo tee /etc/udev/rules.d/99-vcio.rules
sudo usermod -aG video "$USER"
```

In `/boot/firmware/config.txt` (`/boot/config.txt` before Bookworm), comment out
the `dtoverlay=vc4-kms-v3d` and `dtoverlay=vc4-fkms-v3d` lines and add the
following settings. Reboot the Pi to apply the changes.

```ini
gpu_mem=128
dtoverlay=cma,cma-128
```

## Quick start

### 1. Prepare MobileNetV2 on the host PC

The scripts assemble the QPU kernels, convert the pretrained weights, and
generate reference data for the check on the Pi. torchvision downloads the
weights the first time you run `tools/make_weights.py`.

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

### 2. Copy the files to the Pi

Replace `user@raspberrypi.local` with your Pi's SSH login.

```sh
rsync -av --exclude='*.o' --exclude='*.so' --exclude='qrt_cli' \
  runtime pack run_mnv2.py weights*.bin fc.npz labels.txt ref_*.bin \
  user@raspberrypi.local:deep-videocore/
```

### 3. Build and run on the Pi

```sh
cd deep-videocore
make -C runtime qrt_cli
python3 run_mnv2.py --check ref_in.bin ref_out.bin
python3 run_mnv2.py /path/to/photo.jpg
```

`--check` compares the QPU output with the PyTorch reference and prints `PASS`
on success. Replace `/path/to/photo.jpg` with an image on the Pi to print its
top five predicted classes.

Use `--repeat 20` to time repeated runs or `--help` to list all options.

## Benchmark

Median MobileNetV2 inference latency (224 × 224) on 64-bit Raspberry Pi OS Trixie.

| Implementation | Pi 3 Model B+ | Pi Zero 2 W |
| --- | ---: | ---: |
| **deep-videocore (VideoCore IV, FP32)** | **70.2 ms** | **71.2 ms** |
| ncnn (CPU, 4 threads) | 113.8 ms | 121.7 ms |
| ncnn (CPU, 1 thread) | 163.8 ms | 201.8 ms |

## Repository layout

- [runtime/](runtime) — C runtime for memory allocation and QPU dispatch.
- [kernels/](kernels) — QPU assembly written in the [py-videocore](https://github.com/Idein/py-videocore) DSL.
- [pack/](pack) — Kernel metadata and model execution plans.
- [tools/](tools) — Kernel assembly, weight conversion, and reference data generation.

## License

[MIT License](LICENSE). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
for py-videocore attribution.
