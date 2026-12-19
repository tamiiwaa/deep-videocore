#!/usr/bin/env python3
"""run_mnv2.py - run MobileNetV2 on the Raspberry Pi 3 QPU and print the top-5 ImageNet classes.

The convolution part of the network (conv1 ... conv6_4 and the global average pool; 3x224x224 in, 1280 values out)
runs on the QPUs through runtime/qrt_cli. The classifier (Linear 1280 -> 1000) and the softmax run here on the CPU
with numpy. Only numpy is needed; Pillow is needed only to read an image file.

  python3 run_mnv2.py photo.jpg                       # classify an image
  python3 run_mnv2.py photo.jpg --repeat 20           # also print the time of 20 runs of the QPU part
  python3 run_mnv2.py --in input.bin                  # input = raw float32 3x224x224 (CHW), already normalised
  python3 run_mnv2.py --check ref_in.bin ref_out.bin  # verify the QPU result against a reference made by
                                                      # tools/make_reference.py (max|q-y|/max|y| <= 1e-3)
  python3 run_mnv2.py --in input.bin --dry            # check the files only; does not touch the QPU

Files it needs (made on a PC by tools/make_weights.py, copied here): weights.bin, fc.npz, labels.txt.
Also pack/ (kernels + net.meta) and runtime/qrt_cli (make -C runtime).
Using the QPU needs access to /dev/vcio and /dev/vcsm-cma (see README). Exit status: 0 ok, 1 check failed or
the QPU run failed, 2 bad input or missing file.
"""
import argparse
import os
import re
import statistics
import subprocess
import sys
import tempfile

import numpy as np

# directory of this file (the repository root)
HERE = os.path.dirname(os.path.abspath(__file__))
# ImageNet normalisation (torchvision's values)
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
# network input (C, H, W) and number of output values (global-average-pooled features)
IN_SHAPE = (3, 224, 224)
OUT_WORDS = 1280
# pass/fail limit of --check: max|q - y| / max|y|
CHECK_TOL = 1e-3


def preprocess_image(path, squash=False):
    """Read an image file and return the network input: float32 (3, 224, 224), RGB, scaled to 0..1 and
    normalised with the ImageNet mean/std. By default the shorter side is resized to 256 (bilinear) and the
    centre 224x224 is cut out (torchvision's usual evaluation preprocessing); with squash the whole image is
    resized to 224x224 instead. Needs Pillow.
    @param path : image file
    @param squash : True to resize the whole image to 224x224 without cropping"""
    try:
        from PIL import Image
    except ImportError:
        sys.exit('error: reading an image needs Pillow (pip install pillow); or pass a raw input with --in')
    img = Image.open(path).convert('RGB')
    w, h = img.size
    if squash:
        img = img.resize((224, 224), Image.BILINEAR)
    else:
        if w <= h:
            nw, nh = 256, int(256 * h / w)
        else:
            nw, nh = int(256 * w / h), 256
        img = img.resize((nw, nh), Image.BILINEAR)
        left = int(round((nw - 224) / 2.0))
        top = int(round((nh - 224) / 2.0))
        img = img.crop((left, top, left + 224, top + 224))
    return normalize_hwc_uint8(np.asarray(img, dtype=np.uint8))


def normalize_hwc_uint8(pix):
    """uint8 (224, 224, 3) RGB pixels -> float32 (3, 224, 224) normalised input.
    @param pix : uint8 array, height x width x RGB"""
    x = pix.astype(np.float32) / np.float32(255.0)
    x = (x - np.array(MEAN, dtype=np.float32)) / np.array(STD, dtype=np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1), dtype=np.float32)


def read_f32(path, count):
    """Read a raw little-endian float32 file that must hold exactly count values.
    @param path : file
    @param count : expected number of float32 values"""
    if not os.path.isfile(path):
        sys.exit('error: file not found: {}'.format(path))
    a = np.fromfile(path, dtype='<f4')
    if a.size != count:
        sys.exit('error: {} holds {} float32 values, expected {}'.format(path, a.size, count))
    return a


def classify(feat, fc_path, labels_path, k):
    """Classifier on the CPU: logits = W @ feat + b, softmax, top-k. Returns [(class index, name, probability)].
    @param feat : float32 (1280,) features from the QPU part
    @param fc_path : fc.npz with W (1000, 1280) and b (1000,)
    @param labels_path : labels.txt, one class name per line (may be missing; names are then empty)
    @param k : number of classes to return"""
    fc = np.load(fc_path)
    logits = fc['W'].astype(np.float32).dot(feat.astype(np.float32)) + fc['b'].astype(np.float32)
    z = logits.astype(np.float64)
    p = np.exp(z - z.max())
    p /= p.sum()
    names = []
    if os.path.isfile(labels_path):
        with open(labels_path, encoding='utf-8') as fp:
            names = [ln.rstrip('\n') for ln in fp]
    top = np.argsort(-p)[:k]
    return [(int(i), names[i] if i < len(names) else '', float(p[i])) for i in top]


def parse_net_lines(stdout):
    """Pick the per-run lines "QRT net <k> key=value ..." out of qrt_cli's output. Returns a list of dicts
    (key -> float, plus 'run' -> int).
    @param stdout : standard output of qrt_cli net-run"""
    rows = []
    for ln in stdout.splitlines():
        m = re.match(r'QRT net (\d+) (.*)$', ln)
        if not m:
            continue
        d = {'run': int(m.group(1))}
        for key, val in re.findall(r'(\w+)=([-0-9.]+)', m.group(2)):
            d[key] = float(val)
        rows.append(d)
    return rows


def main(argv=None):
    """Command line entry. Returns the exit status.
    @param argv : argument list (None means sys.argv[1:])"""
    ap = argparse.ArgumentParser(description='Run MobileNetV2 on the Raspberry Pi 3 QPU.')
    ap.add_argument('image', nargs='?', help='image file (needs Pillow)')
    ap.add_argument('--in', dest='raw_in', metavar='FILE', help='raw float32 input, 3x224x224 CHW, already normalised')
    ap.add_argument('--check', nargs=2, metavar=('REF_IN', 'REF_OUT'), help='run REF_IN and compare the 1280 outputs with REF_OUT')
    ap.add_argument('--tol', type=float, default=CHECK_TOL, help='limit for --check: max|q-y|/max|y| (default 1e-3)')
    ap.add_argument('--repeat', type=int, default=1, help='number of runs of the QPU part (default 1; the last one is used)')
    ap.add_argument('--per-step', action='store_true', help='print the time of every step (qrt_cli --per-step)')
    ap.add_argument('--dry', action='store_true', help='only check the pack, net.meta, weights and input; the QPU is not opened')
    ap.add_argument('--top', type=int, default=5, help='number of classes to print (default 5)')
    ap.add_argument('--squash', action='store_true', help='resize the image to 224x224 without cropping')
    ap.add_argument('--pack', default=os.path.join(HERE, 'pack'), help='directory with pack.meta, *.code.bin and net.meta')
    ap.add_argument('--weights', default=os.path.join(HERE, 'weights.bin'))
    ap.add_argument('--fc', default=os.path.join(HERE, 'fc.npz'))
    ap.add_argument('--labels', default=os.path.join(HERE, 'labels.txt'))
    ap.add_argument('--cli', default=os.path.join(HERE, 'runtime', 'qrt_cli'), help='the qrt_cli binary')
    args = ap.parse_args(argv)

    if sum(x is not None and x is not False for x in (args.image, args.raw_in, args.check)) != 1:
        ap.error('give exactly one of: an image file, --in FILE, --check REF_IN REF_OUT')
    if args.repeat < 1:
        ap.error('--repeat must be 1 or more')
    if not os.path.isfile(args.cli):
        sys.exit('error: {} not found. Build it first: make -C runtime'.format(args.cli))
    for what, p in (('weights', args.weights), ('pack.meta', os.path.join(args.pack, 'pack.meta')), ('net.meta', os.path.join(args.pack, 'net.meta'))):
        if not os.path.isfile(p):
            sys.exit('error: {} not found: {}{}'.format(what, p, ' (make it on a PC with tools/make_weights.py and copy it here)' if what == 'weights' else ''))

    # the input
    if args.check:
        x = read_f32(args.check[0], int(np.prod(IN_SHAPE))).reshape(IN_SHAPE)
        ref = read_f32(args.check[1], OUT_WORDS)
    elif args.raw_in:
        x = read_f32(args.raw_in, int(np.prod(IN_SHAPE))).reshape(IN_SHAPE)
    else:
        if not os.path.isfile(args.image):
            sys.exit('error: image not found: {}'.format(args.image))
        x = preprocess_image(args.image, squash=args.squash)

    with tempfile.TemporaryDirectory() as tmp:
        in_path = os.path.join(tmp, 'in.bin')
        out_path = os.path.join(tmp, 'out.bin')
        x.astype('<f4').tofile(in_path)
        cmd = [args.cli, 'net-run', '--pack', args.pack, '--net', args.pack, '--weights', args.weights, '--in', in_path]
        if args.dry:
            cmd.append('--dry')
        else:
            cmd += ['--out', out_path, '--repeat', str(args.repeat)]
        if args.per_step:
            cmd.append('--per-step')
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        if p.stderr.strip():
            sys.stderr.write(p.stderr)
        if p.returncode != 0:
            print('qrt_cli failed (exit status {}; 2 = bad input, 1 = could not run on the QPU)'.format(p.returncode), file=sys.stderr)
            return p.returncode
        if args.dry:
            sys.stdout.write(p.stdout)
            return 0
        feat = read_f32(out_path, OUT_WORDS)

    # times of the QPU part
    rows = parse_net_lines(p.stdout)
    m = re.search(r'^QRT open_ms=([-0-9.]+)$', p.stdout, re.M)
    if m:
        print('open (QPU power-up, kernels and weights upload; once per process): {:.1f} ms'.format(float(m.group(1))))
    if args.per_step:
        for ln in p.stdout.splitlines():
            if ln.startswith('QRT step'):
                print(ln)
    if rows:
        for r in rows:
            print('run {}: QPU part {:.3f} ms (input copy {:.3f}, output copy {:.3f})'.format(
                r['run'], r.get('total_ms', float('nan')), r.get('in_ms', float('nan')), r.get('out_ms', float('nan'))))
        tot = [r['total_ms'] for r in rows if 'total_ms' in r]
        if len(tot) > 1:
            print('QPU part over {} runs: best {:.3f} ms, median {:.3f} ms (conv1 .. pool6; the classifier and the image preprocessing are not included)'.format(
                len(tot), min(tot), statistics.median(tot)))

    status = 0
    if args.check:
        err = float(np.max(np.abs(feat.astype(np.float64) - ref.astype(np.float64))))
        mx = float(np.max(np.abs(ref)))
        rel = err / mx
        ok = rel <= args.tol and bool(np.isfinite(feat).all())
        print('check: max|q-y| = {:.6g}, max|y| = {:.6g}, max|q-y|/max|y| = {:.3e} (limit {:.0e}): {}'.format(err, mx, rel, args.tol, 'PASS' if ok else 'FAIL'))
        status = 0 if ok else 1

    if os.path.isfile(args.fc):
        print('top-{}:'.format(args.top))
        for i, name, pr in classify(feat, args.fc, args.labels, args.top):
            print('  {:6.2f} %  {:4d}  {}'.format(pr * 100.0, i, name))
    elif not args.check:
        print('error: {} not found (make it on a PC with tools/make_weights.py and copy it here); the 1280 features were computed'.format(args.fc), file=sys.stderr)
        return 2
    return status


if __name__ == '__main__':
    sys.exit(main())
