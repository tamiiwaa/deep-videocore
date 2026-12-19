#!/usr/bin/env python3
"""Assemble the QPU kernels of the mnv2 pack from their py-videocore sources and check them.

Every file in kernels/ is a py-videocore internal-DSL program (an `@qpu` function named
`kernel`). This script assembles each one with py-videocore's assembler and compares the
result with what pack/pack.meta records:

  * the SHA-256 and the word count recorded in pack/pack.meta (kernel blocks and `drain`);
  * the pack/<code>.code.bin file, if it exists (these files are not committed: make them
    with --write).

For every kernel it prints OK or NG; the exit status is 0 only if all of them match.

Requirements
------------
Python 3.9 or newer, numpy, and py-videocore (https://github.com/nineties/py-videocore,
tested with commit 43fbb6b6b447b91c200aaf84e6d0cd2a765964e4). Only the assembler is used;
the Raspberry Pi specific packages in py-videocore's requirements.txt (rpi-vcsm, ioctl-opt)
are NOT needed. py-videocore can be found either way:

  # (a) installed into the environment
  pip install numpy git+https://github.com/nineties/py-videocore
  python3 tools/build_kernels.py

  # (b) from a checkout, via PYTHONPATH (or --py-videocore DIR)
  git clone https://github.com/nineties/py-videocore /path/to/py-videocore
  PYTHONPATH=/path/to/py-videocore python3 tools/build_kernels.py

Usage
-----
  python3 tools/build_kernels.py [--root DIR] [--py-videocore DIR] [--write]

  --root DIR           repository root holding kernels/ and pack/ (default: parent of tools/)
  --py-videocore DIR   put DIR in front of sys.path (same effect as PYTHONPATH)
  --write              write pack/<code>.code.bin from the assembled kernels. Only kernels
                       whose SHA-256 matches pack.meta are written, so the pack stays consistent.

Note: py-videocore's setup.py imports distutils. On Python 3.12 and newer, pip handles this
through its isolated build environment (which provides setuptools); a build with
--no-build-isolation needs setuptools installed first.
"""
import argparse
import contextlib
import hashlib
import importlib.util
import io
import os
import sys

PVC_COMMIT = '43fbb6b6b447b91c200aaf84e6d0cd2a765964e4'

# do not leave kernels/__pycache__ behind
sys.dont_write_bytecode = True


def read_meta(path):
    """Return the kernel blocks and the drain block of pack.meta as dicts
    (name, code, words, sha256). `call` blocks are skipped."""
    entries = []
    cur = None
    with open(path) as fp:
        for raw in fp:
            tok = raw.split()
            if not tok or tok[0].startswith('#'):
                continue
            if cur is None:
                if tok[0] in ('kernel', 'drain', 'call'):
                    cur = {'kind': tok[0], 'name': tok[1] if tok[0] != 'drain' else 'drain'}
            elif tok[0] == 'end':
                if cur['kind'] in ('kernel', 'drain'):
                    for key in ('code', 'words', 'sha256'):
                        if key not in cur:
                            raise SystemExit('pack.meta: block "%s" has no %s line' % (cur['name'], key))
                    entries.append(cur)
                cur = None
            elif cur['kind'] != 'call' and tok[0] in ('code', 'words', 'sha256') and len(tok) == 2:
                cur[tok[0]] = tok[1]
    return entries


def load_kernel(path):
    """Import a kernels/*.py file and return its `kernel` function."""
    spec = importlib.util.spec_from_file_location('mnv2_kernel_' + os.path.basename(path)[:-3].replace('-', '_'), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.kernel


def main():
    ap = argparse.ArgumentParser(description='Assemble kernels/*.py with py-videocore and compare with pack/pack.meta.')
    ap.add_argument('--root', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'),
                    help='repository root holding kernels/ and pack/ (default: parent of tools/)')
    ap.add_argument('--py-videocore', metavar='DIR', help='py-videocore checkout to put in front of sys.path')
    ap.add_argument('--write', action='store_true',
                    help='write pack/<code>.code.bin from the assembled kernels (only kernels that match pack.meta)')
    args = ap.parse_args()

    if args.py_videocore:
        sys.path.insert(0, os.path.abspath(args.py_videocore))
    try:
        import videocore
        from videocore.assembler import assemble
    except ImportError as e:
        sys.stderr.write('cannot import py-videocore (%s).\n'
                         'Install it (pip install git+https://github.com/nineties/py-videocore) or point PYTHONPATH /\n'
                         '--py-videocore at a checkout (tested commit %s). numpy is also required.\n' % (e, PVC_COMMIT))
        return 2
    print('py-videocore: %s' % os.path.dirname(os.path.abspath(videocore.__file__)))

    root = os.path.abspath(args.root)
    pack = os.path.join(root, 'pack')
    kdir = os.path.join(root, 'kernels')
    meta_path = os.path.join(pack, 'pack.meta')
    if not os.path.isfile(meta_path):
        sys.stderr.write('missing %s\n' % meta_path)
        return 2
    entries = read_meta(meta_path)

    ok = ng = 0
    written = set()
    for e in entries:
        name = e['name']
        src = os.path.join(kdir, name + '.py')
        if not os.path.isfile(src):
            print('NG  %-40s kernels/%s.py is missing' % (name, name))
            ng += 1
            continue
        try:
            fn = load_kernel(src)
            with contextlib.redirect_stdout(io.StringIO()):      # the assembler may print debug output
                code = assemble(fn)
        except Exception as ex:                                  # noqa: BLE001 - report any assembler failure
            print('NG  %-40s assembling kernels/%s.py failed: %s: %s' % (name, name, type(ex).__name__, ex))
            ng += 1
            continue
        code = bytes(code)
        sha = hashlib.sha256(code).hexdigest()
        words = len(code) // 8
        problems = []
        if sha != e['sha256']:
            problems.append('sha256 %s... differs from pack.meta %s...' % (sha[:16], e['sha256'][:16]))
        if str(words) != e['words']:
            problems.append('%d words, pack.meta says %s' % (words, e['words']))
        note = ''
        binpath = os.path.join(pack, e['code'])
        if args.write and not problems:
            # the assembled code matches pack.meta, so it is safe to (re)write the binary
            if e['code'] not in written:
                with open(binpath, 'wb') as fp:
                    fp.write(code)
                written.add(e['code'])
            note = '  (wrote pack/%s)' % e['code']
        elif os.path.isfile(binpath):
            with open(binpath, 'rb') as fp:
                if fp.read() != code:
                    problems.append('pack/%s differs from the assembled code' % e['code'])
        else:
            note = '  (pack/%s not present)' % e['code']
        if problems:
            print('NG  %-40s %s' % (name, '; '.join(problems)))
            ng += 1
        else:
            print('OK  %-40s %5d words  sha256 %s...%s' % (name, words, sha[:16], note))
            ok += 1
    print('%d kernels: %d OK, %d NG' % (ok + ng, ok, ng))
    return 0 if ng == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
