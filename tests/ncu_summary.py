#!/usr/bin/env python3
"""Summarize an ncu --csv --page raw dump: total time per kernel (short name) over the profiled launches."""
import csv, sys, collections
rows = list(csv.reader(open(sys.argv[1])))
hdr = next(i for i, r in enumerate(rows) if "Kernel Name" in r)
h = rows[hdr]
ki, ti = h.index("Kernel Name"), h.index("gpu__time_duration.sum")
extra = [c for c in h if c.startswith("sm__") or c.startswith("dram__")]
agg = collections.defaultdict(lambda: [0, 0.0, collections.defaultdict(float)])
for r in rows[hdr + 2:]:
    if len(r) <= ti or not r[ti]:
        continue
    name = r[ki].split("(")[0].split("<")[0].replace("void ", "")
    if "gemm_kernel" in r[ki]:
        name = r[ki].split("(")[0]
    a = agg[name]
    a[0] += 1
    a[1] += float(r[ti].replace(",", ""))
    for c in extra:
        try:
            a[2][c] += float(r[h.index(c)].replace(",", "")) * float(r[ti].replace(",", ""))
        except ValueError:
            pass
tot = sum(a[1] for a in agg.values())
for n, (cnt, t, ex) in sorted(agg.items(), key=lambda x: -x[1][1]):
    e = " ".join(f"{c.split('__')[1].split('.')[0][:14]}={v / t:.0f}%" for c, v in ex.items())
    print(f"{t / 1e6:8.3f} ms {100 * t / tot:5.1f}%  n={cnt:4d}  {n[:70]}  {e}")
print(f"total {tot / 1e6:.2f} ms")
