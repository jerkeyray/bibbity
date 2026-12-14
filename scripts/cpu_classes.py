#!/usr/bin/env python3
"""Print BIBBITY_CPU_CLASSES in logical CPU order for the weighted GEMV experiment."""

import os
import plistlib
import subprocess

tree = plistlib.loads(subprocess.check_output(
    ["ioreg", "-al", "-p", "IODeviceTree", "-r", "-n", "cpus"]
))
classes = [""] * os.cpu_count()
for node in tree[0]["IORegistryEntryChildren"]:
    cpu = node.get("logical-cpu-id")
    if cpu is None:
        continue
    kind = node.get("cluster-type", b"").rstrip(b"\0")
    if not 0 <= cpu < len(classes) or classes[cpu] or kind not in (b"E", b"P"):
        raise SystemExit("Unknown or duplicate CPU entry")
    classes[cpu] = kind.decode("ascii")
if "" in classes:
    raise SystemExit("Incomplete CPU topology")
print("".join(classes))
