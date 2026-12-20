# deep-videocore

[English](README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | Español | [Français](README.fr.md) | [Deutsch](README.de.md) | [Português](README.pt-BR.md) | [Русский](README.ru.md)

deep-videocore ejecuta inferencia de aprendizaje profundo en las QPU VideoCore IV
de Raspberry Pi. Incluye un entorno de ejecución en C y kernels especializados
para tensores de dimensiones fijas.

Con MobileNetV2, deep-videocore es **1,6 veces más rápido en la Pi 3 Model B+**
y **1,7 veces más rápido en la Pi Zero 2 W** que ncnn con cuatro hilos de CPU.
Consulta los [resultados de rendimiento](#rendimiento).

## Modelos compatibles

| Modelo | Pesos | Entrada | Salida |
| --- | --- | --- | --- |
| MobileNetV2 | `IMAGENET1K_V1` de torchvision | 1 × 3 × 224 × 224 (FP32, NCHW) | Probabilidades de 1.000 clases |

Las QPU ejecutan MobileNetV2 desde la primera convolución hasta softmax.
La CPU se encarga del preprocesamiento de imágenes y de seleccionar las clases
más probables.

## Requisitos

- **Placa** — Raspberry Pi Zero, 1, 2 o 3 (VideoCore IV). Probado en Raspberry Pi
  3 Model B+ y Raspberry Pi Zero 2 W con Raspberry Pi OS Trixie de 64 bits.
- **PC** — Python 3 con venv y pip, Git y rsync.
- **Pi** — GCC, Make, Python 3, NumPy y rsync. Para clasificar archivos de imagen
  también se necesita Pillow.

Ejecuta un solo proceso de inferencia a la vez.

## Configuración de la Pi

El entorno de ejecución usa el buzón del firmware (`/dev/vcio`) y VCSM-CMA
(`/dev/vcsm-cma`). En las versiones recientes de Raspberry Pi OS, `/dev/vcio` tiene
los permisos `crw------- root root` por defecto. Concede acceso al grupo `video`
y añade tu usuario a ese grupo.

```sh
echo 'KERNEL=="vcio", GROUP="video", MODE="0660"' | \
  sudo tee /etc/udev/rules.d/99-vcio.rules
sudo usermod -aG video "$USER"
```

En `/boot/firmware/config.txt` (`/boot/config.txt` antes de Bookworm), comenta las
líneas `dtoverlay=vc4-kms-v3d` y `dtoverlay=vc4-fkms-v3d` y añade los siguientes
ajustes. Reinicia la Pi para aplicarlos.

```ini
gpu_mem=128
dtoverlay=cma,cma-128
```

## Inicio rápido

### 1. Prepara MobileNetV2 en el PC

Los scripts ensamblan los kernels para las QPU, convierten los pesos preentrenados
y generan datos de referencia para comprobar el resultado en la Pi. torchvision
descarga los pesos la primera vez que se ejecuta el script de conversión.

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

### 2. Copia los archivos a la Pi

Sustituye `user@raspberrypi.local` por los datos de conexión SSH de tu Pi.

```sh
rsync -av --exclude='*.o' --exclude='*.so' --exclude='qrt_cli' \
  runtime pack run_mnv2.py weights*.bin fc.npz labels.txt ref_*.bin \
  user@raspberrypi.local:deep-videocore/
```

### 3. Compila y ejecuta en la Pi

```sh
cd deep-videocore
make -C runtime qrt_cli
python3 run_mnv2.py --check ref_in.bin ref_out.bin
python3 run_mnv2.py /path/to/photo.jpg
```

`--check` compara el resultado de las QPU con la referencia de PyTorch y muestra
`PASS` si la comprobación se supera. Sustituye `/path/to/photo.jpg` por la ruta
de una imagen en la Pi para ver las cinco clases más probables.

Usa `--repeat 20` para medir el tiempo de varias ejecuciones o `--help` para ver
todas las opciones.

## Rendimiento

Mediana de la latencia de inferencia de MobileNetV2 (224 × 224) en Raspberry Pi OS Trixie de 64 bits.

| Implementación | Pi 3 Model B+ | Pi Zero 2 W |
| --- | ---: | ---: |
| **deep-videocore (VideoCore IV, FP32)** | **70,2 ms** | **71,2 ms** |
| ncnn (CPU, 4 hilos) | 113,8 ms | 121,7 ms |
| ncnn (CPU, 1 hilo) | 163,8 ms | 201,8 ms |

## Estructura del repositorio

- [runtime/](runtime) — Código C para asignar memoria y ejecutar kernels en las QPU.
- [kernels/](kernels) — Ensamblador para las QPU escrito en el DSL de [py-videocore](https://github.com/Idein/py-videocore).
- [pack/](pack) — Metadatos de los kernels y planes de ejecución de los modelos.
- [tools/](tools) — Herramientas para ensamblar kernels, convertir pesos y generar datos de referencia.

## Licencia

[Licencia MIT](LICENSE). Consulta [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
para ver los créditos de py-videocore.
