# deep-videocore

[English](README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | Français | [Deutsch](README.de.md) | [Português](README.pt-BR.md) | [Русский](README.ru.md)

deep-videocore exécute des modèles de deep learning sur les QPU VideoCore IV
des Raspberry Pi. Le projet fournit un moteur d’inférence en C et des kernels
spécialisés pour des tenseurs de dimensions fixes.

Avec MobileNetV2, deep-videocore est **1,6 fois plus rapide sur le Pi 3 Model B+**
et **1,7 fois plus rapide sur le Pi Zero 2 W** que ncnn sur CPU avec quatre threads.
Voir les [résultats de performance](#performances).

## Modèles pris en charge

| Modèle | Poids | Entrée | Sortie |
| --- | --- | --- | --- |
| MobileNetV2 | `IMAGENET1K_V1` de torchvision | 1 × 3 × 224 × 224 (FP32, NCHW) | Probabilités pour 1 000 classes |

Les QPU exécutent MobileNetV2 de la première convolution jusqu’au softmax.
Le CPU assure le prétraitement de l’image et sélectionne les classes les plus probables.

## Prérequis

- **Carte** — Raspberry Pi Zero, 1, 2 ou 3 (VideoCore IV). Testé sur Raspberry Pi
  3 Model B+ et Raspberry Pi Zero 2 W avec Raspberry Pi OS Trixie 64 bits.
- **Ordinateur hôte** — Python 3 avec venv et pip, Git et rsync.
- **Pi** — GCC, Make, Python 3, NumPy et rsync. Pillow est également nécessaire
  pour classer des fichiers image.

Exécutez un seul processus d’inférence à la fois.

## Configuration du Pi

Le moteur utilise la boîte aux lettres du microprogramme (`/dev/vcio`)
et VCSM-CMA (`/dev/vcsm-cma`). Sur les versions récentes de Raspberry Pi OS,
`/dev/vcio` a par défaut les permissions `crw------- root root`. Accordez l’accès
au groupe `video` et ajoutez-y votre compte.

```sh
echo 'KERNEL=="vcio", GROUP="video", MODE="0660"' | \
  sudo tee /etc/udev/rules.d/99-vcio.rules
sudo usermod -aG video "$USER"
```

Dans `/boot/firmware/config.txt` (`/boot/config.txt` avant Bookworm), commentez les
lignes `dtoverlay=vc4-kms-v3d` et `dtoverlay=vc4-fkms-v3d` et ajoutez les réglages
suivants. Redémarrez le Pi pour les appliquer.

```ini
gpu_mem=128
dtoverlay=cma,cma-128
```

## Démarrage rapide

### 1. Préparer MobileNetV2 sur l’ordinateur hôte

Les scripts assemblent les kernels QPU, convertissent les poids préentraînés et
génèrent les données de référence utilisées pour la vérification sur le Pi.
torchvision télécharge les poids à la première exécution du script de conversion.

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

### 2. Copier les fichiers sur le Pi

Remplacez `user@raspberrypi.local` par l’adresse de connexion SSH de votre Pi.

```sh
rsync -av --exclude='*.o' --exclude='*.so' --exclude='qrt_cli' \
  runtime pack run_mnv2.py weights*.bin fc.npz labels.txt ref_*.bin \
  user@raspberrypi.local:deep-videocore/
```

### 3. Compiler et exécuter sur le Pi

```sh
cd deep-videocore
make -C runtime qrt_cli
python3 run_mnv2.py --check ref_in.bin ref_out.bin
python3 run_mnv2.py /path/to/photo.jpg
```

`--check` compare la sortie des QPU à la référence PyTorch et affiche `PASS`
si la vérification réussit. Remplacez `/path/to/photo.jpg` par le chemin d’une
image sur le Pi pour afficher les cinq classes les plus probables.

Utilisez `--repeat 20` pour chronométrer plusieurs exécutions ou `--help` pour
afficher toutes les options.

## Performances

Latence médiane d’inférence de MobileNetV2 (224 × 224) sous Raspberry Pi OS Trixie 64 bits.

| Implémentation | Pi 3 Model B+ | Pi Zero 2 W |
| --- | ---: | ---: |
| **deep-videocore (VideoCore IV, FP32)** | **70,2 ms** | **71,2 ms** |
| ncnn (CPU, 4 threads) | 113,8 ms | 121,7 ms |
| ncnn (CPU, 1 thread) | 163,8 ms | 201,8 ms |

## Structure du dépôt

- [runtime/](runtime) — Moteur en C pour l’allocation mémoire et le lancement des kernels sur les QPU.
- [kernels/](kernels) — Code assembleur QPU écrit avec le DSL de [py-videocore](https://github.com/Idein/py-videocore).
- [pack/](pack) — Métadonnées des kernels et plans d’exécution des modèles.
- [tools/](tools) — Outils pour assembler les kernels, convertir les poids et générer les données de référence.

## Licence

[Licence MIT](LICENSE). Les mentions relatives à py-videocore figurent dans
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
