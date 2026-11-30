#!/usr/bin/env python3
"""Resolve \\ifdefined\\NAME ... \\else ... \\fi blocks for a given set of defined names (nested blocks allowed).
Usage: flatten_ifdefined.py in.tex out.tex [NAME ...]"""
import re, sys
src, out, defined = sys.argv[1], sys.argv[2], set(sys.argv[3:])
t = open(src).read()
tok = re.compile(r'\\ifdefined\\([A-Za-z]+)|\\else\b|\\fi\b')
def resolve(s, pos=0, stop=False):
    res, i = [], pos
    while True:
        m = tok.search(s, i)
        if not m:
            res.append(s[i:]); return ''.join(res), len(s), None
        res.append(s[i:m.start()])
        if m.group(1):
            name = m.group(1)
            yes, j, how = resolve(s, m.end(), True)
            no = ''
            if how == 'else':
                no, j, how = resolve(s, j, True)
            res.append(yes if name in defined else no); i = j
        else:
            if not stop:  # stray \else/\fi outside a block: keep (e.g. \ifdefined in preamble handled above)
                res.append(m.group(0)); i = m.end(); continue
            return ''.join(res), m.end(), ('else' if m.group(0).startswith('\\else') else 'fi')
flat, _, _ = resolve(t)
open(out, 'w').write(flat)
