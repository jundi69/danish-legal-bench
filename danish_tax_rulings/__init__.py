"""Danish tax rulings as a task: the questions, the statute collection with its three look-up tools, and scoring.

The verifiers taskset is imported on first use, because verifiers itself only runs on Linux and macOS while the rest
of this package runs anywhere.
"""

__all__ = ['RulingsTaskset']


def __getattr__(name):
    if name == 'RulingsTaskset':
        from danish_tax_rulings.vf_taskset import RulingsTaskset
        return RulingsTaskset
    raise AttributeError(name)
