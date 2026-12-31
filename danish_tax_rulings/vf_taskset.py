"""The benchmark as a verifiers (v1) taskset, for evaluation and for RL training.

    vf-run danish-tax-rulings --env.taskset.track lookup --env.taskset.split validation -n 5

Five tracks over the same questions (see danish_tax_rulings/task.py): "rules" hands the model the rules the agency
applied, "closed" gives no law, "paste" pastes one keyword search's hits, "lookup" gives the three statute tools, and
"lookup_must" adds a sentence that demands one section read before the answer.
The reward is the outcome alone in all of them; what the tools showed and what the answer cites are logged as metrics.

At the turn limit danish_tax_rulings/run.py asks once more with the tools switched off, while the library's own "null"
harness goes on until --env.agent.max-turns stops the run without an answer. LastCallHarness below does what run.py
does; it must be the harness in evaluation and in training before a result is compared with a run.py result, with
max-turns at MAX_TURNS + 1 or unset (at MAX_TURNS the library refuses the last call). It has not run on Linux yet.
The library finds a harness by module name, so this file's folder must be on the path:

    PYTHONPATH=danish_tax_rulings vf-run danish-tax-rulings --env.agent.harness.id vf-taskset --env.agent.max-turns 11 ...

Status: written against verifiers 0.5.2 and checked on Windows for class definitions, task loading and scoring only.
The library does not start on Windows, so no rollout has run through it yet; that needs a Linux machine.
"""
import json
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path
from typing import Literal

import verifiers.v1 as vf
from verifiers.v1.harnesses.null.harness import NullHarness
from verifiers.v1.harnesses.utils.launch import CHAT_PROGRAM_SOURCE, compaction_args, launch_chat_program

from danish_tax_rulings import task as T
from danish_tax_rulings.vf_tools import LawToolset, LookupState

__all__ = ['RulingsTaskset', 'LastCallHarness']

ROOT = Path(__file__).resolve().parent.parent
FILES = {'train': 'items/auto_skat_v6_sft_train.jsonl', 'validation': 'items/auto_skat_v4_sft_val.jsonl',
         'test': 'items/auto_skat_v4_test_law.jsonl'}


@lru_cache(maxsize=1)
def _collection():
    from danish_tax_rulings.collection import Collection
    return Collection()


# The library's chat program asks the model through Compactor.complete, once per turn. This goes in just before the
# program starts and makes the turn after MAX_TURNS the last call of run.py: LAST_CALL as a user message, the tools still
# listed, calls barred. The training client ignores tool_choice, so a call the model makes anyway is dropped here (the
# trace keeps it) and the program ends.
_MAIN = 'if __name__ == "__main__":'
_LAST_CALL = f"""
_complete = Compactor.complete


async def _complete_or_last_call(self, messages):
    self.turn = getattr(self, 'turn', 0) + 1
    if self.turn <= {T.MAX_TURNS}:
        return await _complete(self, messages)
    messages.append({{'role': 'user', 'content': {ascii(T.LAST_CALL)}}})
    completion = await chat(self.client, self.model, messages, self.tools, tool_choice='none')
    completion.choices[0].message.tool_calls = None
    return completion, messages


Compactor.complete = _complete_or_last_call


"""
_before, _after = CHAT_PROGRAM_SOURCE.rsplit(_MAIN, 1)  # fails on import if a new library version has no such line
PROGRAM = _before + _LAST_CALL + _MAIN + _after


class LastCallHarness(NullHarness):
    """The null harness with run.py's last call. The two methods are the null harness's own, with PROGRAM as the program."""

    async def setup(self, runtime):
        await runtime.prepare_uv_script(PROGRAM, self.config.resolved_env)

    async def launch(self, ctx, trace, runtime, endpoint, secret, mcp_urls, data, tool_interception_url=None):
        system_prompt, prompt = self.resolve_prompt(data)
        args = compaction_args(self.config.compaction)
        if tool_interception_url:
            args.append(f'--tool-interception-url={tool_interception_url}')
        return await launch_chat_program(PROGRAM, self.config, ctx, trace, runtime, endpoint, secret, mcp_urls,
                                         system_prompt, prompt, extra_args=args)


class RulingData(vf.TaskData):
    answer: str                # "ja" or "nej": how the agency decided
    decided: str               # the decision date
    listed: list[list[str]]    # the [law, section] pairs the agency lists that the collection holds


class RulingTask(vf.Task[RulingData, LookupState, vf.TaskConfig]):
    async def setup(self, trace: vf.Trace) -> None:
        trace.state.date = self.data.decided

    async def finalize(self, trace: vf.Trace) -> None:
        # Read off the calls and not the messages: a last call the server refused counts as forced too, as in run.py.
        trace.state.forced = any(getattr(c.sampling, 'tool_choice', None) == 'none' for c in trace.calls)

    @vf.reward
    async def correct(self, trace: vf.Trace) -> float:
        return T.score(trace.last_reply, self.data.answer)['reward']

    @vf.metric
    async def lookup(self, trace: vf.Trace) -> dict[str, float]:
        s = T.score(trace.last_reply, self.data.answer, self.data.listed, trace.state.shown, trace.state.read, _collection().known)
        s.pop('reward')
        return {**s, 'tool_calls': float(trace.state.calls), 'failed_calls': float(trace.state.failed)}

    @vf.metric
    async def forced(self, trace: vf.Trace) -> float:
        return float(trace.state.forced)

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
