"""The benchmark as a verifiers (v1) taskset, for evaluation and for RL training.

    vf-run danish-tax-rulings --env.taskset.track lookup --env.taskset.split validation -n 5

Five tracks over the same questions (see danish_tax_rulings/task.py): "rules" hands the model the rules the agency
applied, "closed" gives no law, "paste" pastes one keyword search's hits, "lookup" gives the three statute tools, and
"lookup_must" adds a sentence that demands one section read before the answer.
The reward is the outcome alone in all of them; what the tools showed and what the answer cites are logged as metrics.

One difference from danish_tax_rulings/run.py is open: at the turn limit run.py asks once more with the tools switched
off, while the stock verifiers loop stops the run and marks it truncated. Evaluation and training must use the same
rule before any RL result is compared with a run.py result.

Status: written against verifiers 0.5.2 and checked on Windows for class definitions, task loading and scoring only.
The library does not start on Windows, so no rollout has run through it yet; that needs a Linux machine.
"""
import json
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path
from typing import Literal

import verifiers.v1 as vf

from danish_tax_rulings import task as T
from danish_tax_rulings.vf_tools import LawToolset, LookupState

ROOT = Path(__file__).resolve().parent.parent
FILES = {'train': 'items/auto_skat_v6_sft_train.jsonl', 'validation': 'items/auto_skat_v4_sft_val.jsonl',
         'test': 'items/auto_skat_v4_test_law.jsonl'}


@lru_cache(maxsize=1)
def _collection():
    from danish_tax_rulings.collection import Collection
    return Collection()


class RulingData(vf.TaskData):
    answer: str                # "ja" or "nej": how the agency decided
    decided: str               # the decision date
    listed: list[list[str]]    # the [law, section] pairs the agency lists that the collection holds


class RulingTask(vf.Task[RulingData, LookupState, vf.TaskConfig]):
    async def setup(self, trace: vf.Trace) -> None:
        trace.state.date = self.data.decided

    @vf.reward
    async def correct(self, trace: vf.Trace) -> float:
        return T.score(trace.last_reply, self.data.answer)['reward']

    @vf.metric
    async def lookup(self, trace: vf.Trace) -> dict[str, float]:
        s = T.score(trace.last_reply, self.data.answer, self.data.listed, trace.state.shown, trace.state.read, _collection().known)
        s.pop('reward')
        return {**s, 'tool_calls': float(trace.state.calls), 'failed_calls': float(trace.state.failed)}

    async def validate(self, runtime: vf.Runtime) -> bool:
        """The gold check: the agency's answer scores 1, the other answer and an empty reply score 0."""
        other = 'nej' if self.data.answer == 'ja' else 'ja'
        return (T.score(f'Svar: {self.data.answer.capitalize()}', self.data.answer)['reward'] == 1.0
                and T.score(f'Svar: {other.capitalize()}', self.data.answer)['reward'] == 0.0
                and T.score('', self.data.answer)['reward'] == 0.0)


class RulingsConfig(vf.TasksetConfig):
    track: Literal['rules', 'closed', 'paste', 'lookup', 'lookup_must'] = 'lookup'
    split: Literal['train', 'validation', 'test'] = 'validation'
    tools: vf.SharedToolsetConfig = vf.SharedToolsetConfig()


class RulingsTaskset(vf.Taskset[RulingTask, RulingsConfig]):
    @classmethod
    def toolsets(cls, config: RulingsConfig) -> list[vf.Toolset]:
        return [LawToolset(config.tools)] if config.track in T.LOOKUP_TRACKS else []

    def load(self) -> Iterator[RulingTask]:
        collection = _collection()
        for line in open(ROOT / FILES[self.config.split], encoding='utf-8'):
            if not line.strip():
                continue
            item = json.loads(line)
            system, user = T.messages(item, self.config.track, collection)
            yield RulingTask(RulingData(id=item['id'], prompt=user['content'], system_prompt=system['content'],
                                        answer=item['outcome_class'], decided=item['case_decided'],
                                        listed=T.listed(item, collection)), self.config.task)
