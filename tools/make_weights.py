#!/usr/bin/env python3
"""make_weights.py - build the weight files for the mnv2 QPU runtime from torchvision's mobilenet_v2.

Run this on a PC (or on the Pi) that has torch and torchvision. It writes four files:

  weights.bin           float32 weights of the 52 convolution layers (conv1 ... conv6_4), BatchNorm already folded
                        into the convolutions, and of the classifier (Linear 1280 -> 1000, in the 16-output-wide
                        layout of the fc kernel), laid out exactly as pack/net.meta ("const" lines) says. This is
                        the default network: the classifier and the softmax run on the QPUs. Pass it to
                        `runtime/qrt_cli net-run --weights` (run_mnv2.py does this for you).
  weights_exit_cpu.bin  the same without the classifier, for the network of pack/exit_cpu/net.meta (it ends at the
                        global average pool; run_mnv2.py --exit cpu runs the classifier on the CPU).
  fc.npz                the CPU-side classifier (Linear 1280 -> 1000): arrays "W" (1000, 1280) and "b" (1000,).
                        Only run_mnv2.py --exit cpu reads it.
  labels.txt            the 1000 ImageNet class names, one per line (from torchvision's weight metadata).

  python3 tools/make_weights.py                # pretrained (IMAGENET1K_V1; downloads the checkpoint once)
  python3 tools/make_weights.py --random       # a random model (fixed seeds, see load_model)
  python3 tools/make_weights.py --out-dir DIR  # where to write the files (default: the repository root)

Layer names (convclip_N, convdwclip_N, conv_N) are the names used in pack/net.meta. They are the names that
the pnnx tool gives to the layers of the exported network: convclip_N is a 1x1 (or the first 3x3) convolution
followed by ReLU6, convdwclip_N is a 3x3 depthwise convolution followed by ReLU6, conv_N is a 1x1 convolution
without activation (the "linear" projection of an inverted-residual block). LAYERS below maps every name to
the torchvision modules; it is checked against the modules (channels, kernel, stride, groups) at run time.
"""
import argparse
import os
import sys

import numpy as np

# directory of this file (tools/)
HERE = os.path.dirname(os.path.abspath(__file__))
# repository root (the parent of tools/)
ROOT = os.path.abspath(os.path.join(HERE, '..'))
# network descriptions and the weight file made for each: (net.meta path, weight file name)
NETS = (
    (os.path.join(ROOT, 'pack', 'net.meta'), 'weights.bin'),
    (os.path.join(ROOT, 'pack', 'exit_cpu', 'net.meta'), 'weights_exit_cpu.bin'),
)
# the classifier layer: name used in net.meta -> torchvision module path of its Linear
FC_LAYER = ('linear_36', 'classifier.1')

# Layer name -> torchvision modules. Each row is
#   (layer name, Conv2d path, BatchNorm2d path, kind, in channels, out channels, kernel, stride)
# kind is 'conv' (ordinary convolution, groups = 1) or 'dw' (3x3 depthwise, groups = channels).
# The order is the order of the network. 52 rows = conv1 + 17 blocks (expand, depthwise, project; the first
# block has no expand layer) + the last 1x1 convolution.
LAYERS = (
    ('convclip_0', 'features.0.0', 'features.0.1', 'conv', 3, 32, 3, 2),
    ('convdwclip_0', 'features.1.conv.0.0', 'features.1.conv.0.1', 'dw', 32, 32, 3, 1),
    ('conv_2', 'features.1.conv.1', 'features.1.conv.2', 'conv', 32, 16, 1, 1),
    ('convclip_1', 'features.2.conv.0.0', 'features.2.conv.0.1', 'conv', 16, 96, 1, 1),
    ('convdwclip_1', 'features.2.conv.1.0', 'features.2.conv.1.1', 'dw', 96, 96, 3, 2),
    ('conv_4', 'features.2.conv.2', 'features.2.conv.3', 'conv', 96, 24, 1, 1),
    ('convclip_2', 'features.3.conv.0.0', 'features.3.conv.0.1', 'conv', 24, 144, 1, 1),
    ('convdwclip_2', 'features.3.conv.1.0', 'features.3.conv.1.1', 'dw', 144, 144, 3, 1),
    ('conv_6', 'features.3.conv.2', 'features.3.conv.3', 'conv', 144, 24, 1, 1),
    ('convclip_3', 'features.4.conv.0.0', 'features.4.conv.0.1', 'conv', 24, 144, 1, 1),
    ('convdwclip_3', 'features.4.conv.1.0', 'features.4.conv.1.1', 'dw', 144, 144, 3, 2),
    ('conv_8', 'features.4.conv.2', 'features.4.conv.3', 'conv', 144, 32, 1, 1),
    ('convclip_4', 'features.5.conv.0.0', 'features.5.conv.0.1', 'conv', 32, 192, 1, 1),
    ('convdwclip_4', 'features.5.conv.1.0', 'features.5.conv.1.1', 'dw', 192, 192, 3, 1),
    ('conv_10', 'features.5.conv.2', 'features.5.conv.3', 'conv', 192, 32, 1, 1),
    ('convclip_5', 'features.6.conv.0.0', 'features.6.conv.0.1', 'conv', 32, 192, 1, 1),
    ('convdwclip_5', 'features.6.conv.1.0', 'features.6.conv.1.1', 'dw', 192, 192, 3, 1),
    ('conv_12', 'features.6.conv.2', 'features.6.conv.3', 'conv', 192, 32, 1, 1),
    ('convclip_6', 'features.7.conv.0.0', 'features.7.conv.0.1', 'conv', 32, 192, 1, 1),
    ('convdwclip_6', 'features.7.conv.1.0', 'features.7.conv.1.1', 'dw', 192, 192, 3, 2),
    ('conv_14', 'features.7.conv.2', 'features.7.conv.3', 'conv', 192, 64, 1, 1),
    ('convclip_7', 'features.8.conv.0.0', 'features.8.conv.0.1', 'conv', 64, 384, 1, 1),
    ('convdwclip_7', 'features.8.conv.1.0', 'features.8.conv.1.1', 'dw', 384, 384, 3, 1),
    ('conv_16', 'features.8.conv.2', 'features.8.conv.3', 'conv', 384, 64, 1, 1),
    ('convclip_8', 'features.9.conv.0.0', 'features.9.conv.0.1', 'conv', 64, 384, 1, 1),
    ('convdwclip_8', 'features.9.conv.1.0', 'features.9.conv.1.1', 'dw', 384, 384, 3, 1),
    ('conv_18', 'features.9.conv.2', 'features.9.conv.3', 'conv', 384, 64, 1, 1),
    ('convclip_9', 'features.10.conv.0.0', 'features.10.conv.0.1', 'conv', 64, 384, 1, 1),
    ('convdwclip_9', 'features.10.conv.1.0', 'features.10.conv.1.1', 'dw', 384, 384, 3, 1),
    ('conv_20', 'features.10.conv.2', 'features.10.conv.3', 'conv', 384, 64, 1, 1),
    ('convclip_10', 'features.11.conv.0.0', 'features.11.conv.0.1', 'conv', 64, 384, 1, 1),
    ('convdwclip_10', 'features.11.conv.1.0', 'features.11.conv.1.1', 'dw', 384, 384, 3, 1),
    ('conv_22', 'features.11.conv.2', 'features.11.conv.3', 'conv', 384, 96, 1, 1),
    ('convclip_11', 'features.12.conv.0.0', 'features.12.conv.0.1', 'conv', 96, 576, 1, 1),
    ('convdwclip_11', 'features.12.conv.1.0', 'features.12.conv.1.1', 'dw', 576, 576, 3, 1),
    ('conv_24', 'features.12.conv.2', 'features.12.conv.3', 'conv', 576, 96, 1, 1),
    ('convclip_12', 'features.13.conv.0.0', 'features.13.conv.0.1', 'conv', 96, 576, 1, 1),
    ('convdwclip_12', 'features.13.conv.1.0', 'features.13.conv.1.1', 'dw', 576, 576, 3, 1),
    ('conv_26', 'features.13.conv.2', 'features.13.conv.3', 'conv', 576, 96, 1, 1),
    ('convclip_13', 'features.14.conv.0.0', 'features.14.conv.0.1', 'conv', 96, 576, 1, 1),
    ('convdwclip_13', 'features.14.conv.1.0', 'features.14.conv.1.1', 'dw', 576, 576, 3, 2),
    ('conv_28', 'features.14.conv.2', 'features.14.conv.3', 'conv', 576, 160, 1, 1),
    ('convclip_14', 'features.15.conv.0.0', 'features.15.conv.0.1', 'conv', 160, 960, 1, 1),
    ('convdwclip_14', 'features.15.conv.1.0', 'features.15.conv.1.1', 'dw', 960, 960, 3, 1),
    ('conv_30', 'features.15.conv.2', 'features.15.conv.3', 'conv', 960, 160, 1, 1),
    ('convclip_15', 'features.16.conv.0.0', 'features.16.conv.0.1', 'conv', 160, 960, 1, 1),
    ('convdwclip_15', 'features.16.conv.1.0', 'features.16.conv.1.1', 'dw', 960, 960, 3, 1),
    ('conv_32', 'features.16.conv.2', 'features.16.conv.3', 'conv', 960, 160, 1, 1),
    ('convclip_16', 'features.17.conv.0.0', 'features.17.conv.0.1', 'conv', 160, 960, 1, 1),
    ('convdwclip_16', 'features.17.conv.1.0', 'features.17.conv.1.1', 'dw', 960, 960, 3, 1),
    ('conv_34', 'features.17.conv.2', 'features.17.conv.3', 'conv', 960, 320, 1, 1),
    ('convclip_17', 'features.18.0', 'features.18.1', 'conv', 320, 1280, 1, 1),
)

# The kinds of "const" that pack/net.meta may contain, and what each one is (see const_values).
CONST_KINDS = ('B', 'biasp', 'wt_rec16', 'wt_blk16', 'bias', 'fc_w16')


def _ceil16(n):
    """Round n up to a multiple of 16.
    @param n : a non-negative integer"""
    return -(-n // 16) * 16


def load_model(random=False):
    """Return a torchvision mobilenet_v2 in eval mode.
    random=False: the pretrained IMAGENET1K_V1 weights (downloaded on first use by torchvision).
    random=True: a random model made the same way as the model used to cross-check this code:
    torch.manual_seed(0), default initialisation, then the BatchNorm statistics and affine parameters are
    randomised with a torch.Generator seeded with 1 (mean ~ N(0, 0.1), var ~ U(0.5, 1.5), weight ~ U(0.5, 1.5),
    bias ~ N(0, 0.1), drawn in this order for every BatchNorm2d in model.modules() order). The BN
    randomisation keeps the folded weights away from zero so that a comparison is sensitive.
    @param random : True for the random model, False for the pretrained one"""
    import torch
    import torchvision

    if not random:
        weights = torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1
        model = torchvision.models.mobilenet_v2(weights=weights)
        model.eval()
        return model
    torch.manual_seed(0)
    model = torchvision.models.mobilenet_v2(weights=None)
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                m.running_mean.copy_(torch.randn(m.running_mean.shape, generator=g) * 0.1)
                m.running_var.copy_(torch.rand(m.running_var.shape, generator=g) + 0.5)
                m.weight.copy_(torch.rand(m.weight.shape, generator=g) + 0.5)
                m.bias.copy_(torch.randn(m.bias.shape, generator=g) * 0.1)
    model.eval()
    return model


def fold_bn(conv, bn):
    """Fold an inference-mode BatchNorm2d into the Conv2d in front of it and return float32 (W, b).
    W has the shape of conv.weight, with the depthwise (C, 1, 3, 3) squeezed to (C, 3, 3).
    The arithmetic is done in float64 and rounded once to float32.
    @param conv : torch.nn.Conv2d
    @param bn : torch.nn.BatchNorm2d that follows conv"""
    w = conv.weight.detach().double().numpy()
    cb = conv.bias.detach().double().numpy() if conv.bias is not None else np.zeros(w.shape[0])
    gamma = bn.weight.detach().double().numpy()
    beta = bn.bias.detach().double().numpy()
    mean = bn.running_mean.detach().double().numpy()
    var = bn.running_var.detach().double().numpy()
    scale = gamma / np.sqrt(var + bn.eps)
    w2 = w * scale.reshape(-1, 1, 1, 1)
    b2 = beta + (cb - mean) * scale
    if conv.groups != 1:
        # depthwise: (C, 1, 3, 3) -> (C, 3, 3)
        w2 = w2.reshape(w2.shape[0], w2.shape[2], w2.shape[3])
    return w2.astype(np.float32), b2.astype(np.float32)


def collect_layers(model):
    """Return {layer name: (W, b)} for the 52 layers of LAYERS, BatchNorm folded, plus the classifier FC_LAYER
    (W (1000, 1280), b (1000,)). Every module is checked against the row of LAYERS (channels, kernel, stride,
    groups, padding) or, for the classifier, against the Linear shape; a mismatch raises ValueError.
    @param model : torchvision mobilenet_v2"""
    mods = dict(model.named_modules())
    out = {}
    for name, cpath, bpath, kind, cin, cout, k, s in LAYERS:
        conv, bn = mods[cpath], mods[bpath]
        groups = 1 if kind == 'conv' else cin
        got = (conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride, conv.groups, conv.padding)
        want = (cin, cout, (k, k), (s, s), groups, (k // 2, k // 2))
        if got != want:
            raise ValueError('{}: module {} is {} but LAYERS expects {}'.format(name, cpath, got, want))
        if bn.num_features != cout:
            raise ValueError('{}: BatchNorm {} has {} channels, expected {}'.format(name, bpath, bn.num_features, cout))
        out[name] = fold_bn(conv, bn)
    fc = mods[FC_LAYER[1]]
    if (fc.in_features, fc.out_features) != (1280, 1000):
        raise ValueError('{}: module {} is {} -> {} but a 1280 -> 1000 Linear is expected'.format(
            FC_LAYER[0], FC_LAYER[1], fc.in_features, fc.out_features))
    out[FC_LAYER[0]] = (fc.weight.detach().numpy().astype(np.float32), fc.bias.detach().numpy().astype(np.float32))
    return out


def parse_net_meta(path):
    """Read the weight region size and the "const" lines of pack/net.meta.
    Returns (weights_bytes, consts) where consts is a list of dicts (name, off, bytes, layer, what)
    in file order. Offsets and sizes are in bytes.
    @param path : path of net.meta"""
    total = None
    consts = []
    with open(path, encoding='utf-8') as fp:
        for line in fp:
            t = line.split()
            if not t or t[0].startswith('#'):
                continue
            if t[0] == 'weights':
                total = int(t[1])
            elif t[0] == 'const':
                if len(t) != 6:
                    raise ValueError('bad const line: {}'.format(line.strip()))
                consts.append(dict(name=t[1], off=int(t[2]), bytes=int(t[3]), layer=t[4], what=t[5]))
    if total is None:
        raise ValueError('{} has no "weights" line'.format(path))
    return total, consts


def const_values(what, W, b):
    """The contents of one const as a 1-D float32 array.
      B         1x1 / 3x3 convolution matrix: W reshaped to (OC, IC*k*k), transposed to (IC*k*k, OC)
                (k order is c, kh, kw), each row padded with zeros to a multiple of 16 columns.
      biasp     the bias, zero-padded to a multiple of 16.
      wt_rec16  depthwise records, 16 words per channel: 9 weights (row-major 3x3), bias, 6.0, five zeros.
      wt_blk16  depthwise records per group of 16 channels, (C/16, 10, 16): [g][k][lane] with k = 0..8 the
                3x3 weights, k = 9 the bias; lane = channel 16g + lane.
      bias      the bias as it is.
      fc_w16    classifier matrix W (OC, K): zero-padded to a multiple of 16 rows, laid out (OC/16, K, 16) so that
                W[o][k] is at [o // 16][k][o % 16] (each group of 16 outputs is one vector per k).
    @param what : the kind string of the const line
    @param W : float32 weights, (OC, IC, k, k), depthwise (C, 3, 3) or classifier (OC, K)
    @param b : float32 bias (OC,)"""
    W = np.asarray(W, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    if what == 'B':
        wm = np.ascontiguousarray(W.reshape(W.shape[0], -1).T)
        bp = np.zeros((wm.shape[0], _ceil16(wm.shape[1])), dtype=np.float32)
        bp[:, :wm.shape[1]] = wm
        return bp.reshape(-1)
    if what == 'biasp':
        bp = np.zeros(_ceil16(b.size), dtype=np.float32)
        bp[:b.size] = b
        return bp
    if what == 'wt_rec16':
        c = W.shape[0]
        rec = np.zeros((c, 16), dtype=np.float32)
        rec[:, :9] = W.reshape(c, 9)
        rec[:, 9] = b
        rec[:, 10] = np.float32(6.0)
        return rec.reshape(-1).copy()
    if what == 'wt_blk16':
        c = W.shape[0]
        rec = np.zeros((c // 16, 10, 16), dtype=np.float32)
        rec[:, :9, :] = W.reshape(c // 16, 16, 9).transpose(0, 2, 1)
        rec[:, 9, :] = b.reshape(c // 16, 16)
        return rec.reshape(-1).copy()
    if what == 'bias':
        return b.copy()
    if what == 'fc_w16':
        oc, k = W.shape
        g = _ceil16(oc) // 16
        pad = np.zeros((g * 16, k), dtype=np.float32)
        pad[:oc] = W
        return np.ascontiguousarray(pad.reshape(g, 16, k).transpose(0, 2, 1)).reshape(-1)
    raise ValueError('unknown const kind {!r} (known: {})'.format(what, ', '.join(CONST_KINDS)))


def build_weights(total_bytes, consts, layers):
    """Lay the consts out in one float32 array of total_bytes // 4 words (words not covered by a const
    stay 0).
    @param total_bytes : size of the weight region in bytes (the "weights" line of net.meta)
    @param consts : the list returned by parse_net_meta
    @param layers : {layer name: (W, b)} from collect_layers"""
    if total_bytes % 4:
        raise ValueError('weights size {} is not a multiple of 4'.format(total_bytes))
    out = np.zeros(total_bytes // 4, dtype=np.float32)
    used = np.zeros(total_bytes // 4, dtype=bool)
    for c in consts:
        if c['layer'] not in layers:
            raise ValueError('const {}: layer {} is not in LAYERS'.format(c['name'], c['layer']))
        W, b = layers[c['layer']]
        v = const_values(c['what'], W, b)
        if c['off'] % 4 or c['bytes'] % 4:
            raise ValueError('const {}: offset/size not a multiple of 4'.format(c['name']))
        if v.size * 4 > c['bytes']:
            raise ValueError('const {}: {} words do not fit in {} bytes'.format(c['name'], v.size, c['bytes']))
        lo = c['off'] // 4
        if lo + c['bytes'] // 4 > out.size:
            raise ValueError('const {} is outside the weight region'.format(c['name']))
        if used[lo:lo + c['bytes'] // 4].any():
            raise ValueError('const {} overlaps another const'.format(c['name']))
        used[lo:lo + c['bytes'] // 4] = True
        out[lo:lo + v.size] = v
    return out


def labels_of_imagenet():
    """The 1000 ImageNet class names from torchvision's weight metadata (works offline)."""
    import torchvision

    return list(torchvision.models.MobileNet_V2_Weights.IMAGENET1K_V1.meta['categories'])


def main(argv=None):
    """Command line entry. Returns the exit status.
    @param argv : argument list (None means sys.argv[1:])"""
    ap = argparse.ArgumentParser(description='Build weights.bin, weights_exit_cpu.bin, fc.npz and labels.txt from torchvision mobilenet_v2.')
    ap.add_argument('--random', action='store_true', help='use the random model (fixed seeds) instead of the pretrained weights')
    ap.add_argument('--out-dir', default=ROOT, help='directory for the output files (default: repository root)')
    args = ap.parse_args(argv)

    model = load_model(random=args.random)
    layers = collect_layers(model)

    os.makedirs(args.out_dir, exist_ok=True)
    print('model: {}'.format('random (seeds 0 / 1)' if args.random else 'pretrained IMAGENET1K_V1'))
    for net_path, name in NETS:
        total, consts = parse_net_meta(net_path)
        kinds = sorted({c['what'] for c in consts})
        bad = [k for k in kinds if k not in CONST_KINDS]
        if bad:
            print('error: {} contains const kinds this tool does not know: {}'.format(net_path, bad), file=sys.stderr)
            return 2
        weights = build_weights(total, consts, layers)
        wpath = os.path.join(args.out_dir, name)
        with open(wpath, 'wb') as fp:
            fp.write(weights.astype('<f4').tobytes())
        print('{}: {} const lines, kinds: {}'.format(os.path.relpath(net_path, ROOT), len(consts), ', '.join(kinds)))
        print('wrote {} ({} bytes)'.format(wpath, weights.size * 4))

    fc = model.classifier[1]
    fpath = os.path.join(args.out_dir, 'fc.npz')
    np.savez(fpath, W=fc.weight.detach().numpy().astype(np.float32), b=fc.bias.detach().numpy().astype(np.float32))

    lpath = os.path.join(args.out_dir, 'labels.txt')
    with open(lpath, 'w', encoding='utf-8') as fp:
        fp.write('\n'.join(labels_of_imagenet()) + '\n')

    print('layers: {} (BatchNorm folded)'.format(len(layers) - 1))
    print('wrote {} (W {}, b {})'.format(fpath, tuple(fc.weight.shape), tuple(fc.bias.shape)))
    print('wrote {} (1000 classes)'.format(lpath))
    return 0


if __name__ == '__main__':
    sys.exit(main())
