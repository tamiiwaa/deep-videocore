# deep-videocore

[English](README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | Português | [Русский](README.ru.md)

deep-videocore executa inferência de deep learning nas QPUs VideoCore IV do
Raspberry Pi. O projeto inclui um runtime em C e kernels para QPU especializados
para tensores de dimensões fixas.

Com o MobileNetV2, deep-videocore é **1,6 vez mais rápido no Pi 3 Model B+** e
**1,7 vez mais rápido no Pi Zero 2 W** que o ncnn com quatro threads de CPU.
Confira os [resultados do benchmark](#benchmark).

## Modelos compatíveis

| Modelo | Pesos | Entrada | Saída |
| --- | --- | --- | --- |
| MobileNetV2 | `IMAGENET1K_V1` do torchvision | 1 × 3 × 224 × 224 (FP32, NCHW) | Probabilidades de 1.000 classes |

As QPUs executam o MobileNetV2 da primeira convolução até a softmax.
A CPU faz o pré-processamento de imagens e seleciona as classes mais prováveis.

## Requisitos

- **Placa** — Raspberry Pi Zero, 1, 2 ou 3 (VideoCore IV). Testado no Raspberry Pi
  3 Model B+ e no Raspberry Pi Zero 2 W com Raspberry Pi OS Trixie de 64 bits.
- **PC host** — Python 3 com venv e pip, Git e rsync.
- **Pi** — GCC, Make, Python 3, NumPy e rsync. Para classificar arquivos de
  imagem, também é necessário o Pillow.

Execute um processo de inferência por vez.

## Configuração do Pi

O runtime usa a mailbox do firmware (`/dev/vcio`) e o VCSM-CMA (`/dev/vcsm-cma`).
Nas versões recentes do Raspberry Pi OS, `/dev/vcio` vem com as permissões
`crw------- root root`. Conceda acesso ao grupo `video` e adicione seu usuário ao grupo.

```sh
echo 'KERNEL=="vcio", GROUP="video", MODE="0660"' | \
  sudo tee /etc/udev/rules.d/99-vcio.rules
sudo usermod -aG video "$USER"
```

Em `/boot/firmware/config.txt` (`/boot/config.txt` antes do Bookworm), comente as
linhas `dtoverlay=vc4-kms-v3d` e `dtoverlay=vc4-fkms-v3d` e inclua as configurações
abaixo. Reinicie o Pi para aplicar as mudanças.

```ini
gpu_mem=128
dtoverlay=cma,cma-128
```

## Início rápido

### 1. Prepare o MobileNetV2 no PC host

Os scripts montam os kernels para QPU, convertem os pesos pré-treinados e geram
os dados de referência usados na verificação no Pi. O torchvision baixa os
pesos na primeira execução do script de conversão.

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

### 2. Copie os arquivos para o Pi

Substitua `user@raspberrypi.local` pelo endereço de acesso SSH do seu Pi.

```sh
rsync -av --exclude='*.o' --exclude='*.so' --exclude='qrt_cli' \
  runtime pack run_mnv2.py weights*.bin fc.npz labels.txt ref_*.bin \
  user@raspberrypi.local:deep-videocore/
```

### 3. Compile e execute no Pi

```sh
cd deep-videocore
make -C runtime qrt_cli
python3 run_mnv2.py --check ref_in.bin ref_out.bin
python3 run_mnv2.py /path/to/photo.jpg
```

`--check` compara a saída das QPUs com a referência do PyTorch e exibe `PASS`
se a verificação for bem-sucedida. Substitua `/path/to/photo.jpg` pelo caminho
de uma imagem no Pi para ver as cinco classes mais prováveis.

Use `--repeat 20` para medir o tempo de várias execuções ou `--help` para
listar todas as opções.

## Benchmark

Mediana da latência de inferência do MobileNetV2 (224 × 224) no Raspberry Pi OS Trixie de 64 bits.

| Implementação | Pi 3 Model B+ | Pi Zero 2 W |
| --- | ---: | ---: |
| **deep-videocore (VideoCore IV, FP32)** | **70,2 ms** | **71,2 ms** |
| ncnn (CPU, 4 threads) | 113,8 ms | 121,7 ms |
| ncnn (CPU, 1 thread) | 163,8 ms | 201,8 ms |

## Estrutura do repositório

- [runtime/](runtime) — Runtime em C para alocar memória e disparar kernels nas QPUs.
- [kernels/](kernels) — Código assembly para QPU escrito na DSL do [py-videocore](https://github.com/Idein/py-videocore).
- [pack/](pack) — Metadados dos kernels e planos de execução dos modelos.
- [tools/](tools) — Ferramentas para montar kernels, converter pesos e gerar dados de referência.

## Licença

[Licença MIT](LICENSE). Veja os créditos do py-videocore em
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
