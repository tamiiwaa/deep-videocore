#!/usr/bin/env python3
"""make_reference.py - make a fixed input and torch's answer for it, to verify a run on the Pi.

Run on a PC with torch and torchvision. Writes three files:

  ref_in.bin            the network input: float32, 3x224x224 (CHW), preprocessed like an ImageNet image
  ref_out.bin           torch's result for it: float32, 1000 values = the softmax probabilities of torchvision
                        mobilenet_v2. This is what the default network (classifier and softmax on the QPUs) outputs.
  ref_out_exit_cpu.bin  the same input after the part that ends at the global average pool: float32, 1280 values =
                        torchvision mobilenet_v2 `features` followed by the global average pool. This is what the
                        network of pack/exit_cpu/net.meta (run_mnv2.py --exit cpu) outputs.

The model is the same one make_weights.py used (use the same --random / pretrained choice for both!).

Copy the files to the Pi and run
  python3 run_mnv2.py --check ref_in.bin ref_out.bin
  python3 run_mnv2.py --exit cpu --check ref_in.bin ref_out_exit_cpu.bin
which pass when max|q-y| / max|y| <= 1e-3.

  python3 tools/make_reference.py                  # a seeded random image (--seed N), pretrained model
  python3 tools/make_reference.py --image cat.jpg  # a real image (same preprocessing as run_mnv2.py)
  python3 tools/make_reference.py --random         # the random model (match make_weights.py --random)
"""
import argparse
import os
import sys

import numpy as np

# directory of this file (tools/)
HERE = os.path.dirname(os.path.abspath(__file__))
# repository root
ROOT = os.path.abspath(os.path.join(HERE, '..'))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import make_weights                                  # noqa: E402  load_model
from run_mnv2 import normalize_hwc_uint8, preprocess_image  # noqa: E402  the same preprocessing as on the Pi


def main(argv=None):
    """Command line entry. Returns the exit status.
    @param argv : argument list (None means sys.argv[1:])"""
    ap = argparse.ArgumentParser(description='Make ref_in.bin / ref_out.bin (torch reference) for run_mnv2.py --check.')
    ap.add_argument('--random', action='store_true', help='use the random model (must match make_weights.py)')
    ap.add_argument('--image', help='use this image instead of a random one')
    ap.add_argument('--seed', type=int, default=0, help='seed of the random image (default 0)')
    ap.add_argument('--out-dir', default=ROOT, help='directory for the output files (default: repository root)')
    args = ap.parse_args(argv)

    import torch

    if args.image:
        x = preprocess_image(args.image)
    else:
        # random 8-bit pixels (noise is a fair test: every layer sees full-range data), then the usual normalisation
        pix = np.random.default_rng(args.seed).integers(0, 256, size=(224, 224, 3), dtype=np.uint8)
        x = normalize_hwc_uint8(pix)

    model = make_weights.load_model(random=args.random)
    with torch.no_grad():
        t = torch.from_numpy(x).unsqueeze(0)
        feat = model.features(t)
        feat = torch.nn.functional.adaptive_avg_pool2d(feat, (1, 1)).flatten(1)
        logits = model.classifier(feat)
    y = feat.numpy().reshape(-1).astype(np.float32)
    prob = torch.softmax(logits, dim=1).numpy().reshape(-1).astype(np.float32)

    os.makedirs(args.out_dir, exist_ok=True)
    p_in = os.path.join(args.out_dir, 'ref_in.bin')
    p_out = os.path.join(args.out_dir, 'ref_out.bin')
    p_feat = os.path.join(args.out_dir, 'ref_out_exit_cpu.bin')
    x.astype('<f4').tofile(p_in)
    prob.astype('<f4').tofile(p_out)
    y.astype('<f4').tofile(p_feat)
    print('wrote {} ({} bytes), {} ({} bytes) and {} ({} bytes)'.format(
        p_in, x.size * 4, p_out, prob.size * 4, p_feat, y.size * 4))
    print('model: {}, input: {}'.format('random (seeds 0 / 1)' if args.random else 'pretrained IMAGENET1K_V1',
                                        args.image if args.image else 'random pixels, seed {}'.format(args.seed)))
    print('features: max|y| {:.6g}, mean {:.6g}'.format(float(np.abs(y).max()), float(y.mean())))
    names = make_weights.labels_of_imagenet()
    print('torch top-5 (should match run_mnv2.py):')
    for i in np.argsort(-prob)[:5]:
        print('  {:6.2f} %  {:4d}  {}'.format(prob[i] * 100.0, int(i), names[i]))
    return 0


if __name__ == '__main__':
    sys.exit(main())
