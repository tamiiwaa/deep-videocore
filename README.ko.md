# deep-videocore

[English](README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | 한국어 | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Português](README.pt-BR.md) | [Русский](README.ru.md)

deep-videocore는 Raspberry Pi의 VideoCore IV QPU에서 딥러닝 추론을 실행합니다.
C 런타임과 고정된 텐서 형상에 특화된 QPU 커널을 제공합니다.

MobileNetV2의 추론 속도는 CPU 스레드 4개를 사용하는 ncnn 대비 **Pi 3 Model B+에서 1.6배**,
**Pi Zero 2 W에서 1.7배**입니다. 실측값은 [벤치마크](#벤치마크)를 참고하세요.

## 지원 모델

| 모델 | 가중치 | 입력 | 출력 |
| --- | --- | --- | --- |
| MobileNetV2 | torchvision `IMAGENET1K_V1` | 1 × 3 × 224 × 224 (FP32, NCHW) | 1,000개 클래스의 확률 |

MobileNetV2의 첫 합성곱부터 softmax까지는 QPU에서 실행합니다.
이미지 전처리와 상위 k개 클래스 선택은 CPU에서 수행합니다.

## 요구 사항

- **보드** — Raspberry Pi Zero, 1, 2 또는 3 (VideoCore IV). 64비트 Raspberry Pi OS Trixie가
  설치된 Raspberry Pi 3 Model B+와 Raspberry Pi Zero 2 W에서 동작을 확인했습니다.
- **호스트 PC** — Python 3(venv 및 pip), Git, rsync.
- **Pi** — GCC, Make, Python 3, NumPy, rsync. 이미지 파일을 분류하려면 Pillow도 필요합니다.

추론 프로세스는 한 번에 하나만 실행하세요.

## Pi 설정

런타임은 펌웨어 메일박스(`/dev/vcio`)와 VCSM-CMA(`/dev/vcsm-cma`)를 사용합니다.
최근 Raspberry Pi OS에서는 `/dev/vcio`의 기본 권한이 `crw------- root root`입니다.
`video` 그룹에 접근 권한을 부여하고 실행할 사용자를 이 그룹에 추가합니다.

```sh
echo 'KERNEL=="vcio", GROUP="video", MODE="0660"' | \
  sudo tee /etc/udev/rules.d/99-vcio.rules
sudo usermod -aG video "$USER"
```

`/boot/firmware/config.txt`(Bookworm 이전에는 `/boot/config.txt`)에서
`dtoverlay=vc4-kms-v3d`와 `dtoverlay=vc4-fkms-v3d`가 있는 줄을 주석 처리한 다음
아래 설정을 추가합니다. 변경 사항을 적용하려면 Pi를 재부팅하세요.

```ini
gpu_mem=128
dtoverlay=cma,cma-128
```

## 빠른 시작

### 1. 호스트 PC에서 MobileNetV2 준비

아래 스크립트는 QPU 커널을 어셈블하고, 사전 학습된 가중치를 변환하며, Pi에서 출력을
검증할 때 쓸 참조 데이터를 생성합니다. torchvision은 처음 실행할 때 가중치를 내려받습니다.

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

### 2. Pi로 파일 전송

`user@raspberrypi.local`을 Pi의 SSH 로그인 주소로 바꿉니다.

```sh
rsync -av --exclude='*.o' --exclude='*.so' --exclude='qrt_cli' \
  runtime pack run_mnv2.py weights*.bin fc.npz labels.txt ref_*.bin \
  user@raspberrypi.local:deep-videocore/
```

### 3. Pi에서 빌드 및 실행

```sh
cd deep-videocore
make -C runtime qrt_cli
python3 run_mnv2.py --check ref_in.bin ref_out.bin
python3 run_mnv2.py /path/to/photo.jpg
```

`--check`는 QPU 출력을 PyTorch의 참조 출력과 비교하고 검증에 성공하면 `PASS`를 표시합니다.
`/path/to/photo.jpg`를 Pi에 있는 이미지 파일 경로로 바꾸면 확률이 가장 높은 클래스 5개가 표시됩니다.

`--repeat 20`으로 반복 실행 시간을 측정하고, `--help`로 전체 옵션을 확인할 수 있습니다.

## 벤치마크

64비트 Raspberry Pi OS Trixie에서 측정한 MobileNetV2(224 × 224) 추론 시간의 중앙값입니다.

| 구현 | Pi 3 Model B+ | Pi Zero 2 W |
| --- | ---: | ---: |
| **deep-videocore (VideoCore IV, FP32)** | **70.2 ms** | **71.2 ms** |
| ncnn (CPU, 스레드 4개) | 113.8 ms | 121.7 ms |
| ncnn (CPU, 스레드 1개) | 163.8 ms | 201.8 ms |

## 저장소 구조

- [runtime/](runtime) — 메모리 할당과 QPU 실행을 담당하는 C 런타임.
- [kernels/](kernels) — [py-videocore](https://github.com/Idein/py-videocore) DSL로 작성한 QPU 어셈블리 코드.
- [pack/](pack) — 커널 메타데이터와 모델 실행 계획.
- [tools/](tools) — 커널 어셈블, 가중치 변환, 참조 데이터 생성 도구.

## 라이선스

[MIT 라이선스](LICENSE). py-videocore의 저작권 및 라이선스 정보는
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)를 참고하세요.
