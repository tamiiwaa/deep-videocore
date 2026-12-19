# deep-videocore: MobileNetV2 on the Raspberry Pi 3 GPU (VideoCore IV QPU)

[Japanese version](README.ja.md)

This repository runs torchvision's `mobilenet_v2` (ImageNet, 224x224, 1000 classes) on the **12 QPUs of the
Raspberry Pi 3's VideoCore IV GPU**, with no GPU driver stack besides the firmware mailbox and the contiguous-memory
device. Everything is float32; BatchNorm is folded into the convolutions and ReLU6 is fused into the kernels.

What runs where:

| Part | Where |
|---|---|
| conv1, the 17 inverted-residual blocks, the last 1x1 convolution, global average pool (3x224x224 in, **1280 values** out) | QPU (39 launches, one after another) |
| Classifier (Linear 1280 -> 1000), softmax, image decoding and normalisation | CPU (numpy, in `run_mnv2.py`) |

Measured on a Pi 3 Model B+ (see [Performance](#performance)): about **67 ms** per image for the QPU part.

## Requirements

* A **Raspberry Pi 3** with Linux. Development and every measurement in this repository used a **Raspberry Pi 3
  Model B+ (Rev 1.3, BCM2837)** with a 32-bit ARM (armv7l, armhf) userland. Other VideoCore IV boards and other
  OS releases were not tried; the exact OS release used for the measurements was not recorded.
  The steps of this README (build, `--check`, `--repeat`, classifying images; as the ordinary login user, no sudo) were
  re-run from scratch on 2026-12-17 on such a board under Raspberry Pi OS 12 "bookworm" (32-bit; kernel
  6.6.74+rpt-rpi-v7, gcc 12.2.0, Python 3.11.2, numpy 1.24.2, Pillow 9.4.0) and worked as written.
* The device nodes `/dev/vcio` and `/dev/vcsm-cma` must exist (they are provided by the Raspberry Pi kernel).
  The runtime reserves a 32 MiB contiguous buffer on them (`qrt_cli --data-mib N` changes it).
* On the Pi: `gcc`, `make`, Python 3 and `numpy`. `Pillow` only if you want to classify image files.
* On a PC (to make the weights): Python 3, `numpy`, `torch`, `torchvision`. The pretrained checkpoint is downloaded
  by torchvision on first use (download.pytorch.org), or taken from torchvision's cache if it is there.

### Do I need root?

`qrt_cli net-run` (what `run_mnv2.py` calls) opens only `/dev/vcio` (firmware mailbox) and `/dev/vcsm-cma`
(contiguous memory). On the development board it was run **as the ordinary login user, without sudo**. If your
system gives only root access to those nodes you will see `cannot open /dev/vcio: Permission denied` (or the same for
`/dev/vcsm-cma`): add your user to the group that owns them (usually `video`) or run with `sudo`.
`/dev/mem` (root only) is used only by the optional performance-counter mode of `qrt_cli run --pctr`, which
`run_mnv2.py` does not use.

## Quick start

On a **PC** (once):

```sh
pip install numpy torch torchvision git+https://github.com/nineties/py-videocore@43fbb6b6b447b91c200aaf84e6d0cd2a765964e4
python3 tools/build_kernels.py --write   # -> pack/*.code.bin (assembled from kernels/, checked against pack/pack.meta)
python3 tools/make_weights.py        # -> weights.bin (8.9 MB), fc.npz (5.1 MB), labels.txt
python3 tools/make_reference.py      # -> ref_in.bin, ref_out.bin (torch's answer for a fixed input)
```

Copy the repository (including those generated files) to the Pi, without any `*.o` or `runtime/qrt_cli` built on the PC:

```sh
rsync -av --exclude '*.o' --exclude '*.so' --exclude runtime/qrt_cli ./ pi@raspberrypi.local:deep-videocore/
```

On the **Pi**:

```sh
cd deep-videocore
make -C runtime qrt_cli                                  # builds runtime/qrt_cli
python3 run_mnv2.py --check ref_in.bin ref_out.bin       # verify the QPU result against torch: expect PASS
python3 run_mnv2.py photo.jpg                            # top-5 classes of an image
python3 run_mnv2.py photo.jpg --repeat 20                # + best / median time of 20 runs of the QPU part
```

`--check` passes when `max|q - y| / max|y| <= 1e-3`, where `q` is the 1280-value QPU output and `y` is torch's.
Use the same model for `make_weights.py` and `make_reference.py` (both default to the pretrained weights; both take
`--random` for the random test model).

Useful options of `run_mnv2.py`: `--in FILE` (raw float32 3x224x224 CHW input that is already normalised),
`--per-step` (time of each of the 39 steps), `--dry` (check the files and the pack but do not open the QPU),
`--squash` (resize the image to 224x224 instead of resize-256-and-center-crop), `--top N`.

### Checking the files on a PC (no Pi needed)

```sh
make -C runtime qrt_cli
python3 run_mnv2.py --in ref_in.bin --dry
# QRT net dry ok steps=39 call=39 ... arena=12254912 weights=8891456
```

This reads `pack/`, `net.meta`, `weights.bin` and the input and validates them; it does not touch a QPU.

## How it works

`pack/net.meta` describes the whole convolution part as **39 steps** (one QPU launch each, all 12 QPUs), the memory
blobs between them, and the weight layout (`const` lines). `weights.bin` is that weight layout filled with the
network's weights. `runtime/qrt_cli net-run` loads the kernels and the weights into GPU-visible memory once, copies
the input in, runs the 39 steps one after another (waiting for each to finish through a flag the kernel writes),
copies the 1280 values out and prints the time. `run_mnv2.py` is the wrapper around it (preprocessing, classifier,
check, timing).

Layer names in `pack/net.meta` (`convclip_N`: convolution + ReLU6, `convdwclip_N`: 3x3 depthwise + ReLU6,
`conv_N`: 1x1 projection without activation) are mapped to torchvision modules by the table `LAYERS` in
`tools/make_weights.py`; the script checks every module's shape, kernel and stride against that table. Consecutive
layers are fused into single launches in several places (for example expand 1x1 + depthwise 3x3), which is why there
are 39 steps for 52 layers.

## Directory layout

```
README.md, README.ja.md
run_mnv2.py            run on the Pi: image -> QPU -> top-5; --check, --repeat, --dry
runtime/               C runtime (qrt_cli, libqrt.so): kernel loading, GPU memory, mailbox, the 39-step runner
  Makefile
pack/                  the compiled kernels
  pack.meta            kernel and call descriptions
  *.code.bin           QPU machine code, one file per distinct code (two kernels share one) (made by tools/build_kernels.py --write; not committed)
  net.meta             the 39 steps, memory blobs and weight layout
kernels/               the kernel sources (Python, py-videocore assembler DSL)
tools/
  make_weights.py      PC: torchvision -> weights.bin, fc.npz, labels.txt   (BatchNorm folded)
  make_reference.py    PC: fixed input and torch's answer -> ref_in.bin, ref_out.bin
  build_kernels.py     PC: assemble kernels/ into pack/*.code.bin and check them against pack/pack.meta
```

Generated and not committed: `pack/*.code.bin`, `weights.bin`, `fc.npz`, `labels.txt`, `ref_in.bin`, `ref_out.bin`, `runtime/qrt_cli`, `runtime/libqrt.so`.

## Kernels: sources and verification

`pack/*.code.bin` is QPU machine code. It is not committed: it is assembled from the Python sources in `kernels/`, which
are written with the `@qpu` internal-DSL assembler of [py-videocore](https://github.com/nineties/py-videocore) (this
repository was made against commit `43fbb6b6b447b91c200aaf84e6d0cd2a765964e4`). `tools/build_kernels.py` assembles every
source and compares the word count and SHA-256 with the ones recorded in `pack/pack.meta`, printing OK or NG per
kernel; with `--write` it writes `pack/*.code.bin` (only for kernels that match, so a wrong py-videocore cannot produce a
bad pack). If `pack/*.code.bin` files already exist, they are compared with the assembled code as well.

```sh
pip install numpy git+https://github.com/nineties/py-videocore@43fbb6b6b447b91c200aaf84e6d0cd2a765964e4
python3 tools/build_kernels.py --write    # make pack/*.code.bin; omit --write to only check
# or, from a checkout instead of pip:
#   git clone https://github.com/nineties/py-videocore && git -C py-videocore checkout 43fbb6b6b447b91c200aaf84e6d0cd2a765964e4
#   PYTHONPATH=$PWD/py-videocore python3 tools/build_kernels.py --write
```

Only the assembler of py-videocore is needed (no Pi, no GPU; `rpi-vcsm` and `ioctl-opt` from its requirements are not
needed). `build_kernels.py` needs Python 3.9 or newer. The runtime in `runtime/` does not use py-videocore. See the
header of `tools/build_kernels.py` for the options (`--root`, `--py-videocore`, `--write`).

## Performance

Measured with `qrt_cli net-run` (the QPU part only: copying the input in, the 39 steps, copying the 1280 values out;
**not** the image preprocessing, the classifier or the one-time start-up of the process):

| Date | What | Value | Conditions |
|---|---|---|---|
| 2026-12-15 | QPU part, whole 39-step network | **best 66.9 ms, median 67.6 ms** (3 measurements: 67.6, 66.9, 68.1) | Pi 3 Model B+, 12 QPUs, CPU governor `performance`, temperature 47-52 degC, no throttling during the runs (only the "throttled at some time since boot" history bit was set) |
| 2026-12-13 | For scale: ncnn (CPU, float32, 4 threads), whole network incl. classifier | min 119.8 ms (1 thread: min 201.6 ms) | same board and governor |

* Timing is only meaningful with the governor set to `performance` and the board not throttling (check
  `vcgencmd get_throttled`); a hot Pi slows down by itself.
* Each `run_mnv2.py` process opens the QPU and uploads the kernels and the 8.9 MB of weights first (printed as
  `open ...` in ms). Use `--repeat` to see the per-image time of a long-running process.
* Numerical agreement: on the authors' random-weights test model the QPU result of the whole network agreed with
  ncnn's CPU result to a relative error of 1.2e-5 (largest absolute difference divided by the largest output value,
  2026-12-15). No ImageNet accuracy evaluation has been done; `run_mnv2.py --check` compares against torch for a
  fixed input only. With the pretrained weights and the `ref_in.bin` made by `tools/make_reference.py` (random
  pixels) `--check` printed `max|q-y|/max|y| = 1.1e-4` (limit 1e-3; 2026-12-17), and the top-5 of two photographs
  (a cat, a cup of coffee) had the same classes, order and percentages (two decimals) as torch's.

## Limitations

* Input is **224x224 RGB, batch 1**, fixed in the kernels. Other sizes are not supported.
* Only the convolution part runs on the QPU. The classifier (and the softmax) run on the CPU. (The classifier on the QPU
  was slower than the CPU in the authors' measurements.)
* Float32 only; no quantization.
* One process at a time may use the QPUs (the runtime is not thread-safe and uses the GPU's mailbox).
  A launch that does not finish makes the runtime give up after 900 ms and refuse further calls. An invalid QPU
  program (for example one that deadlocks) has been seen to hang the Pi's firmware until a reboot, so be careful
  when running your own kernels.
* Tested on one board type only (see Requirements).

## Troubleshooting

* `qrt_cli not found`: run `make -C runtime qrt_cli` on the machine you run on.
* `.code.bin not found: ...`: `pack/*.code.bin` is not committed. Run `python3 tools/build_kernels.py --write` on a PC (see
  "Kernels: sources and verification") and copy `pack/` to the Pi.
* The compiler stops on a warning (the flags include `-Werror`): `make -C runtime WERROR=`.
* `cannot open /dev/vcio` / `cannot open /dev/vcsm-cma`: the device is missing or not accessible (see "Do I need root?").
  If a node does not exist at all, your kernel does not provide it.
* `weights FILE are N bytes, but net.meta says M bytes` (the weights file size differs from net.meta): `weights.bin` was not made
  with this `pack/net.meta`; run `tools/make_weights.py` again.
* A first `--check` that fails: make sure `weights.bin` and `ref_*.bin` come from the same model (both pretrained or
  both `--random`).

## License

MIT License. See [LICENSE](LICENSE).
