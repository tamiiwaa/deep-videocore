# deep-videocore

[English](README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | Deutsch | [Português](README.pt-BR.md) | [Русский](README.ru.md)

deep-videocore führt Deep-Learning-Modelle auf den VideoCore-IV-QPUs von
Raspberry-Pi-Boards aus. Das Projekt enthält eine C-Laufzeit und QPU-Kernel
für feste Tensorformen.

Bei MobileNetV2 ist deep-videocore **auf dem Pi 3 Model B+ um den Faktor 1,6**
und **auf dem Pi Zero 2 W um den Faktor 1,7** schneller als ncnn mit vier
CPU-Threads. Die Messwerte stehen im [Benchmark](#benchmark).

## Unterstützte Modelle

| Modell | Gewichte | Eingabe | Ausgabe |
| --- | --- | --- | --- |
| MobileNetV2 | `IMAGENET1K_V1` aus torchvision | 1 × 3 × 224 × 224 (FP32, NCHW) | Wahrscheinlichkeiten für 1.000 Klassen |

Die QPUs führen MobileNetV2 von der ersten Faltung bis zur Softmax aus. Die CPU
übernimmt die Bildvorverarbeitung und wählt die wahrscheinlichsten Klassen aus.

## Voraussetzungen

- **Board** — Raspberry Pi Zero, 1, 2 oder 3 (VideoCore IV). Getestet auf
  Raspberry Pi 3 Model B+ und Raspberry Pi Zero 2 W mit Raspberry Pi OS Trixie (64 Bit).
- **Host-PC** — Python 3 mit venv und pip, Git und rsync.
- **Pi** — GCC, Make, Python 3, NumPy und rsync. Zur Klassifizierung von
  Bilddateien ist zusätzlich Pillow erforderlich.

Führe jeweils nur einen Inferenzprozess aus.

## Pi einrichten

Die Laufzeit verwendet die Firmware-Mailbox (`/dev/vcio`) und VCSM-CMA
(`/dev/vcsm-cma`). In neueren Versionen von Raspberry Pi OS hat `/dev/vcio`
standardmäßig die Rechte `crw------- root root`. Erlaube der Gruppe `video`
den Zugriff und nimm dein Benutzerkonto in diese Gruppe auf.

```sh
echo 'KERNEL=="vcio", GROUP="video", MODE="0660"' | \
  sudo tee /etc/udev/rules.d/99-vcio.rules
sudo usermod -aG video "$USER"
```

Kommentiere in `/boot/firmware/config.txt` (vor Bookworm `/boot/config.txt`) die
Zeilen `dtoverlay=vc4-kms-v3d` und `dtoverlay=vc4-fkms-v3d` aus und ergänze die
folgenden Einstellungen. Starte den Pi neu, um die Änderungen zu übernehmen.

```ini
gpu_mem=128
dtoverlay=cma,cma-128
```

## Schnellstart

### 1. MobileNetV2 auf dem Host-PC vorbereiten

Die Skripte assemblieren die QPU-Kernel, konvertieren die vortrainierten Gewichte
und erzeugen Referenzdaten für die Überprüfung auf dem Pi. torchvision lädt die
Gewichte beim ersten Aufruf des Konvertierungsskripts herunter.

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

### 2. Dateien auf den Pi kopieren

Ersetze `user@raspberrypi.local` durch den SSH-Zugang deines Pi.

```sh
rsync -av --exclude='*.o' --exclude='*.so' --exclude='qrt_cli' \
  runtime pack run_mnv2.py weights*.bin fc.npz labels.txt ref_*.bin \
  user@raspberrypi.local:deep-videocore/
```

### 3. Auf dem Pi kompilieren und ausführen

```sh
cd deep-videocore
make -C runtime qrt_cli
python3 run_mnv2.py --check ref_in.bin ref_out.bin
python3 run_mnv2.py /path/to/photo.jpg
```

`--check` vergleicht die QPU-Ausgabe mit der PyTorch-Referenz und gibt bei
erfolgreicher Prüfung `PASS` aus. Ersetze `/path/to/photo.jpg` durch den Pfad einer
Bilddatei auf dem Pi, um die fünf wahrscheinlichsten Klassen anzuzeigen.

Mit `--repeat 20` kannst du die Laufzeit mehrerer Durchläufe messen. `--help`
zeigt alle Optionen an.

## Benchmark

Median der Inferenzzeit von MobileNetV2 (224 × 224) unter Raspberry Pi OS Trixie (64 Bit).

| Implementierung | Pi 3 Model B+ | Pi Zero 2 W |
| --- | ---: | ---: |
| **deep-videocore (VideoCore IV, FP32)** | **70,2 ms** | **71,2 ms** |
| ncnn (CPU, 4 Threads) | 113,8 ms | 121,7 ms |
| ncnn (CPU, 1 Thread) | 163,8 ms | 201,8 ms |

## Repository-Struktur

- [runtime/](runtime) — C-Laufzeit für Speicherverwaltung und QPU-Aufrufe.
- [kernels/](kernels) — QPU-Assemblercode in der DSL von [py-videocore](https://github.com/Idein/py-videocore).
- [pack/](pack) — Kernel-Metadaten und Ausführungspläne für die Modelle.
- [tools/](tools) — Werkzeuge zum Assemblieren der Kernel, Konvertieren der Gewichte und Erzeugen der Referenzdaten.

## Lizenz

[MIT-Lizenz](LICENSE). Hinweise zu py-videocore stehen in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
