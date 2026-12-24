"""The three statute tools as a verifiers (v1) toolset: one tool server per environment worker.

The collection and its search index are built once in `setup`. What differs between rollouts is kept in the rollout's
state: the decision date (set by the task before the model starts) and the record of what the tools showed.
Laid out after the library's own wiki_search environment (three read-only tools: search, list, read).
"""
import verifiers.v1 as vf

from danish_tax_rulings.task import call_tool, is_failure


class LookupState(vf.State):
    date: str = ''                  # the decision date; the tools show each law as it stood then
    shown: list[list[str]] = []     # every [law, section] a tool has shown the model
    read: list[list[str]] = []      # the ones it opened in full with read_section
    calls: int = 0
    failed: int = 0                 # calls that came back as an error message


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
    def search(self, query: str) -> str:
        """Søg med ord i skattelovgivningen, som den gjaldt på afgørelsesdatoen. Giver de 5 bedste paragraffer med
        lov, paragrafnummer og begyndelsen af teksten."""
        return self._call('law_search', {'query': query})

    @vf.tool
    def list_sections(self, law: str) -> str:
        """Vis en lovs paragraffer med de første ord af hver. `law` er lovens navn, fx "ligningsloven"."""
        return self._call('law_list_sections', {'law': law})

    @vf.tool
    def read_section(self, law: str, section: str, part: int = 1) -> str:
        """Læs en paragrafs fulde tekst, fx law="ligningsloven", section="16 A". Lange paragraffer kommer i dele;
        bed om næste del med `part`."""
        return self._call('law_read_section', {'law': law, 'section': section, 'part': part})


if __name__ == '__main__':
    LawToolset.run()
