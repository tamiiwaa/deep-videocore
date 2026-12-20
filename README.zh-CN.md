# deep-videocore

[English](README.md) | [日本語](README.ja.md) | 简体中文 | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Português](README.pt-BR.md) | [Русский](README.ru.md)

deep-videocore 在 Raspberry Pi 的 VideoCore IV QPU 上运行深度学习推理。
项目提供 C 运行时和针对固定张量形状优化的 QPU 内核。

运行 MobileNetV2 时，与使用 4 个 CPU 线程的 ncnn 相比，deep-videocore 的推理速度在
**Pi 3 Model B+ 上为 1.6 倍**，在 **Pi Zero 2 W 上为 1.7 倍**。详见[性能测试](#性能测试)。

## 支持的模型

| 模型 | 权重 | 输入 | 输出 |
| --- | --- | --- | --- |
| MobileNetV2 | torchvision `IMAGENET1K_V1` | 1 × 3 × 224 × 224（FP32，NCHW） | 1,000 个类别的概率 |

MobileNetV2 从第一层卷积到 softmax 都在 QPU 上运行。图像预处理和 top-k 类别筛选由 CPU 完成。

## 环境要求

- **开发板** — Raspberry Pi Zero、1、2 或 3（VideoCore IV）。已在运行 64 位
  Raspberry Pi OS Trixie 的 Raspberry Pi 3 Model B+ 和 Raspberry Pi Zero 2 W 上通过测试。
- **主机电脑** — Python 3（含 venv 和 pip）、Git 和 rsync。
- **Pi** — GCC、Make、Python 3、NumPy 和 rsync。对图像文件进行分类还需要 Pillow。

请一次只运行一个推理进程。

## 配置 Pi

运行时使用固件邮箱（`/dev/vcio`）和 VCSM-CMA（`/dev/vcsm-cma`）。较新版本的
Raspberry Pi OS 默认将 `/dev/vcio` 设为 `crw------- root root`。
请为 `video` 组授予访问权限，并将运行推理的用户加入该组。

```sh
echo 'KERNEL=="vcio", GROUP="video", MODE="0660"' | \
  sudo tee /etc/udev/rules.d/99-vcio.rules
sudo usermod -aG video "$USER"
```

编辑 `/boot/firmware/config.txt`（Bookworm 之前为 `/boot/config.txt`），注释掉
`dtoverlay=vc4-kms-v3d` 和 `dtoverlay=vc4-fkms-v3d` 所在行，再添加以下设置。
编辑完成后重启 Pi。

```ini
gpu_mem=128
dtoverlay=cma,cma-128
```

## 快速开始

### 1. 在主机电脑上准备 MobileNetV2

以下脚本会汇编 QPU 内核、转换预训练权重，并生成用于在 Pi 上验证输出的参考数据。
torchvision 会在首次运行时下载权重。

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

### 2. 将文件传到 Pi

将 `user@raspberrypi.local` 替换为你的 Pi 的 SSH 登录地址。

```sh
rsync -av --exclude='*.o' --exclude='*.so' --exclude='qrt_cli' \
  runtime pack run_mnv2.py weights*.bin fc.npz labels.txt ref_*.bin \
  user@raspberrypi.local:deep-videocore/
```

### 3. 在 Pi 上编译并运行

```sh
cd deep-videocore
make -C runtime qrt_cli
python3 run_mnv2.py --check ref_in.bin ref_out.bin
python3 run_mnv2.py /path/to/photo.jpg
```

`--check` 会将 QPU 的输出与 PyTorch 的参考输出进行比对，通过时显示 `PASS`。
将 `/path/to/photo.jpg` 替换为 Pi 上的图像文件，即可查看概率最高的五个类别。

使用 `--repeat 20` 可以测量重复运行的耗时，使用 `--help` 可以查看全部选项。

## 性能测试

在 64 位 Raspberry Pi OS Trixie 上测得的 MobileNetV2（224 × 224）推理延迟中位数。

| 实现 | Pi 3 Model B+ | Pi Zero 2 W |
| --- | ---: | ---: |
| **deep-videocore（VideoCore IV，FP32）** | **70.2 ms** | **71.2 ms** |
| ncnn（CPU，4 线程） | 113.8 ms | 121.7 ms |
| ncnn（CPU，1 线程） | 163.8 ms | 201.8 ms |

## 仓库结构

- [runtime/](runtime) — 负责内存分配和 QPU 调度的 C 运行时。
- [kernels/](kernels) — 使用 [py-videocore](https://github.com/Idein/py-videocore) DSL 编写的 QPU 汇编源码。
- [pack/](pack) — 内核元数据和模型执行计划。
- [tools/](tools) — 汇编内核、转换权重和生成参考数据的工具。

## 许可证

[MIT 许可证](LICENSE)。有关 py-videocore 的署名和许可信息，请参阅
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
