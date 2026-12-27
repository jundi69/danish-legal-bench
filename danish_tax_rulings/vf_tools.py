"""The three statute tools as a verifiers (v1) toolset: one tool server per environment worker.

The collection and its search index are built once in `setup`. What differs between rollouts is kept in the rollout's
state: the decision date (set by the task before the model starts) and the record of what the tools showed.
Laid out after the library's own wiki_search environment (three read-only tools: search, list, read).
"""
from typing import Annotated

import verifiers.v1 as vf
from pydantic import Field

from danish_tax_rulings.task import TOOLS, call_tool, is_failure

# The model must read the same tool descriptions here as under danish_tax_rulings/run.py, so both come from TOOLS.
_SPEC = {t['function']['name']: t['function'] for t in TOOLS}


def _arg(tool, name):
    return Field(description=_SPEC[tool]['parameters']['properties'][name]['description'])


class LookupState(vf.State):
    date: str = ''                  # the decision date; the tools show each law as it stood then
    shown: list[list[str]] = []     # every [law, section] a tool has shown the model
    read: list[list[str]] = []      # the ones it opened in full with read_section
    calls: int = 0
    failed: int = 0                 # calls that came back as an error message
    forced: bool = False            # the answer came from the last call, with the tools off (set when the rollout ends)


class LawToolset(vf.Toolset[vf.SharedToolsetConfig, LookupState]):
    TOOL_PREFIX = 'law'  # the model sees law_search, law_list_sections, law_read_section

    async def setup(self) -> None:
        from danish_tax_rulings.collection import Collection
        self.collection = Collection()

    def _call(self, name: str, args: dict) -> str:
        shown, read = list(self.state.shown), list(self.state.read)
        text = call_tool(self.collection, self.state.date, name, args, shown, read)
        self.state.shown, self.state.read = shown, read
        self.state.calls += 1
        self.state.failed += is_failure(text)
        return text

    @vf.tool
    def search(self, query: Annotated[str, _arg('law_search', 'query')]) -> str:
        return self._call('law_search', {'query': query})

    @vf.tool
    def list_sections(self, law: Annotated[str, _arg('law_list_sections', 'law')]) -> str:
        return self._call('law_list_sections', {'law': law})

    @vf.tool
    def read_section(self, law: Annotated[str, _arg('law_read_section', 'law')], section: Annotated[str, _arg('law_read_section', 'section')],
                     part: Annotated[int, _arg('law_read_section', 'part')] = 1) -> str:
        return self._call('law_read_section', {'law': law, 'section': section, 'part': part})


for _method in (LawToolset.search, LawToolset.list_sections, LawToolset.read_section):  # the library sends a tool's docstring as its description
    _method.__doc__ = _SPEC[f'{LawToolset.TOOL_PREFIX}_{_method.__name__}']['description']


if __name__ == '__main__':
    LawToolset.run()
