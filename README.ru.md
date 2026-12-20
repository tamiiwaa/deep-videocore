# deep-videocore

[English](README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Português](README.pt-BR.md) | Русский

deep-videocore выполняет инференс моделей глубокого обучения на QPU VideoCore IV
в Raspberry Pi. Проект включает среду выполнения на C и ядра QPU, рассчитанные
на тензоры фиксированной формы.

В тесте MobileNetV2 deep-videocore работает **в 1,6 раза быстрее на Pi 3 Model B+**
и **в 1,7 раза быстрее на Pi Zero 2 W**, чем ncnn на CPU с четырьмя потоками.
См. [результаты измерений](#производительность).

## Поддерживаемые модели

| Модель | Веса | Вход | Выход |
| --- | --- | --- | --- |
| MobileNetV2 | `IMAGENET1K_V1` из torchvision | 1 × 3 × 224 × 224 (FP32, NCHW) | Вероятности 1 000 классов |

QPU выполняют MobileNetV2 от первой свёртки до softmax включительно. CPU
выполняет предобработку изображения и выбирает наиболее вероятные классы.

## Требования

- **Плата** — Raspberry Pi Zero, 1, 2 или 3 (VideoCore IV). Проверено на
  Raspberry Pi 3 Model B+ и Raspberry Pi Zero 2 W с 64-разрядной Raspberry Pi OS Trixie.
- **ПК** — Python 3 с venv и pip, Git и rsync.
- **Pi** — GCC, Make, Python 3, NumPy и rsync. Для классификации файлов
  изображений также нужен Pillow.

Запускайте по одному процессу инференса за раз.

## Настройка Pi

Среда выполнения использует интерфейс firmware mailbox (`/dev/vcio`) и
VCSM-CMA (`/dev/vcsm-cma`). В новых версиях Raspberry Pi OS устройство
`/dev/vcio` по умолчанию имеет права `crw------- root root`. Предоставьте
доступ группе `video` и добавьте в неё своего пользователя.

```sh
echo 'KERNEL=="vcio", GROUP="video", MODE="0660"' | \
  sudo tee /etc/udev/rules.d/99-vcio.rules
sudo usermod -aG video "$USER"
```

В `/boot/firmware/config.txt` (`/boot/config.txt` в версиях до Bookworm)
закомментируйте строки `dtoverlay=vc4-kms-v3d` и `dtoverlay=vc4-fkms-v3d`
и добавьте следующие настройки. Перезагрузите Pi, чтобы применить изменения.

```ini
gpu_mem=128
dtoverlay=cma,cma-128
```

## Быстрый старт

### 1. Подготовка MobileNetV2 на ПК

Скрипты собирают ядра QPU, преобразуют предобученные веса и формируют
эталонные данные для проверки на Pi. torchvision скачивает веса при
первом запуске скрипта преобразования.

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

### 2. Копирование файлов на Pi

Замените `user@raspberrypi.local` на адрес и имя пользователя для входа на Pi по SSH.

```sh
rsync -av --exclude='*.o' --exclude='*.so' --exclude='qrt_cli' \
  runtime pack run_mnv2.py weights*.bin fc.npz labels.txt ref_*.bin \
  user@raspberrypi.local:deep-videocore/
```

### 3. Сборка и запуск на Pi

```sh
cd deep-videocore
make -C runtime qrt_cli
python3 run_mnv2.py --check ref_in.bin ref_out.bin
python3 run_mnv2.py /path/to/photo.jpg
```

`--check` сравнивает результат QPU с эталоном PyTorch и выводит `PASS`, если
проверка пройдена. Укажите путь к изображению на Pi вместо `/path/to/photo.jpg`,
чтобы вывести пять наиболее вероятных классов.

Параметр `--repeat 20` измеряет время повторных запусков. Полный список
параметров доступен через `--help`.

## Производительность

Медианное время инференса MobileNetV2 (224 × 224) в 64-разрядной Raspberry Pi OS Trixie.

| Реализация | Pi 3 Model B+ | Pi Zero 2 W |
| --- | ---: | ---: |
| **deep-videocore (VideoCore IV, FP32)** | **70,2 мс** | **71,2 мс** |
| ncnn (CPU, 4 потока) | 113,8 мс | 121,7 мс |
| ncnn (CPU, 1 поток) | 163,8 мс | 201,8 мс |

## Структура репозитория

- [runtime/](runtime) — Среда выполнения на C для выделения памяти и запуска ядер на QPU.
- [kernels/](kernels) — Исходный код ядер QPU на ассемблерном DSL [py-videocore](https://github.com/Idein/py-videocore).
- [pack/](pack) — Метаданные ядер и планы выполнения моделей.
- [tools/](tools) — Сборка ядер, преобразование весов и подготовка эталонных данных.

## Лицензия

[Лицензия MIT](LICENSE). Сведения об авторах и лицензии py-videocore приведены в
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
