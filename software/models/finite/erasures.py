"""Verificacion exhaustiva de la lectura Bell ideal con banderas locales de datos."""

from collections import Counter

from fractions import Fraction

from math import comb

def submasks(mask):
    value = mask
    while True:
        yield value
        if value == 0:
            return
        value = (value - 1) & mask

def geometry(width, height):
    vertex = lambda y, x: 2 + y * (width - 1) + x
    middle = height // 2
    edges = []
    for y in range(height):
        row = [0] + [vertex(y, x) for x in range(width - 1)] + [1]
        edges.extend((i, j, y < middle) for i, j in zip(row, row[1:]))
        if y + 1 < height:
            edges.extend((vertex(y, x), vertex(y + 1, x), y < middle)
                         for x in range(width - 1))
    contacts = [0] + [vertex(middle, x) for x in range(width - 1)] + [1]
    return edges, contacts

def partition(edges, contacts, flags):
    parent = {v: v for e in edges for v in e[:2]}
    def root(v):
        while parent[v] != v:
            v = parent[v]
        return v
    for i, (u, v, _) in enumerate(edges):
        if (flags >> i) & 1:
            parent[root(u)] = root(v)
    groups = {}
    for j, v in enumerate(contacts):
        groups.setdefault(root(v), []).append(j)
    return sorted(groups.values())

def encode(groups, count):
    incoming = outgoing = 0
    for group in groups:
        for left, right in zip(group, group[1:]):
            outgoing |= 1 << left
            incoming |= 1 << right
    return incoming, outgoing

def decode(packet, count):
    incoming, outgoing = packet
    stack = []
    groups = []
    for j in range(count):
        if (incoming >> j) & 1:
            group = stack.pop()
            group.append(j)
        else:
            group = [j]
            groups.append(group)
        if (outgoing >> j) & 1:
            stack.append(group)
    assert not stack
    return groups

