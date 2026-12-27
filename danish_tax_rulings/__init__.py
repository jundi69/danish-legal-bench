"""Danish tax rulings as a task: the questions, the statute collection with its three look-up tools, and scoring.

The verifiers taskset is imported on first use, because verifiers itself only runs on Linux and macOS while the rest
of this package runs anywhere.
"""

__all__ = ['RulingsTaskset', 'LastCallHarness']


def __getattr__(name):
    if name in __all__:  # LastCallHarness is exported so the library finds it as harness id "danish-tax-rulings"
        from danish_tax_rulings import vf_taskset
        return getattr(vf_taskset, name)
    raise AttributeError(name)
