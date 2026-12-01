"""Convert internally constructed project Paths; public input guards stay strict."""
from pathlib import Path
from baseline_quality_cost import common as c

def relative(value):
    p=Path(value)
    if p.is_absolute():p=p.resolve().relative_to(c.ROOT.resolve())
    # Reuse protected-payload/traversal/symlink checks before any read/hash.
    c.path(p)
    return p

def internal_ref(value):return c.ref(relative(value))
def internal_load(value):return c.load(relative(value))
