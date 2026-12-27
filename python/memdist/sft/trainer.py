"""Complete adaptive FSDP SFT entry point.

The implementation is shared with ``sft_probe`` so the frozen one-epoch P0
training path remains backward compatible while adaptive runs use a stable,
non-probe module name.
"""

from memdist.sft.probe import main

if __name__ == "__main__":
    raise SystemExit(main())
