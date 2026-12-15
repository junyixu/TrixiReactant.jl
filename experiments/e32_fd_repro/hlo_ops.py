"""Count the operations of the ENTRY computation of an optimized HLO module (text), e.g. how many
fusions (kernels) XLA launches.  usage: python hlo_ops.py file.txt [...]"""
import re
import sys
from collections import Counter

OP = re.compile(r"=\s*(?:\([^=]*\)|[\w\[\]{},:.\s]+?)\s+([a-z][\w-]*)\(")

for path in sys.argv[1:]:
    text = open(path).read()
    start = text.find("\nENTRY ")
    if start < 0:
        print(path, "no ENTRY computation")
        continue
    body = text[start:]
    body = body[: body.find("\n}") + 2]
    ops = Counter()
    for line in body.splitlines()[1:]:
        m = OP.search(line)
        if m:
            ops[m.group(1)] += 1
    kinds = Counter(re.findall(r"kind=(k\w+)", body))
    print(f"{path}: {sum(ops.values())} ops in ENTRY; fusions {ops.get('fusion', 0)} {dict(kinds)}; "
          f"others {dict((k, v) for k, v in ops.most_common() if k not in ('fusion', 'parameter'))}")
