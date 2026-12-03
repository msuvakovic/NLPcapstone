"""Shared-budget GEPA, repository EvoPrompt-lite, and an AdaEvolve text adapter."""
import json
import sys
from dataclasses import asdict
from pathlib import Path

from adaptive_search import feedback_examples
from core import BASE, BudgetExceeded, Evaluator, fingerprint, strip_fence
from fresh_data import ROOT
from methods import run_gepa

SKYDISCOVER_COMMIT = '0d932b690670a7e544388ad362e9876c8bd256a0'
SKYDISCOVER_ROOT = ROOT/'tmp/skydiscover_reference'
METHODS = ('gepa', 'evoprompt', 'adaevolve')
EVALUATIONS = 768
PROPOSALS = 24
PROPOSAL_TOKENS = 2048


class SearchEvaluator(Evaluator):
    def propose(self, prompt, max_tokens=PROPOSAL_TOKENS):
        # Every method, including meta-guidance, uses the same decoding cap.
        return super().propose(prompt, max_tokens=PROPOSAL_TOKENS)


def adaevolve_components():
    sys.path.insert(0, str(SKYDISCOVER_ROOT))
    from skydiscover.optimize.config import AdaEvolveDatabaseConfig, Config
    from skydiscover.optimize.context_builder.adaevolve import AdaEvolveContextBuilder
    from skydiscover.optimize.search.adaevolve.database import AdaEvolveDatabase
    from skydiscover.optimize.search.adaevolve.paradigm import ParadigmGenerator
    from skydiscover.optimize.search.base_database import Program
    from skydiscover.optimize.utils.code_utils import parse_full_rewrite
    return AdaEvolveDatabaseConfig, Config, AdaEvolveContextBuilder, AdaEvolveDatabase, ParadigmGenerator, Program, parse_full_rewrite


def evoprompt(ev, train, val, seed, directory, feedback):
    from prompt_opt_harness.optimizers.evoprompt import EvoPromptLite
    class Stats:
        @property
        def calls(self):
            return ev.eval_count + ev.proposal_count
    class Backend:
        stats = Stats()
        def generate(self, prompt):
            return ev.propose(prompt)
    class ExactEvo(EvoPromptLite):
        def _dev_score(self, instruction, examples):
            rows = ev.evaluate(instruction, examples)
            return sum(row['correct'] for row in rows)/len(rows)
    optimizer = ExactEvo(Backend(), budget=ev.budget+ev.proposal_limit, seed=seed)
    optimizer.optimize(BASE, val)
    return dict(implementation='Repository EvoPrompt-lite: population 4, initial mutations, top-two crossover; not reference EvoPrompt GA/DE')


def adaevolve(ev, train, val, seed, directory, feedback):
    DBConfig, Config, Builder, Database, Generator, Program, parse_rewrite = adaevolve_components()
    db_config = DBConfig(random_seed=seed)
    config = Config(language='text', diff_based_generation=False)
    config.search.database = db_config
    config.context_builder.system_message = (
        'Optimize a standalone instruction for binary sentiment classification. The fixed task wrapper '
        'requires exactly Positive or Negative. Do not change that schema or embed labeled examples. '
        'Optimize source accuracy; there is no target-domain feedback. Return the rewritten prompt '
        'in a fenced text block, without commentary.')
    database = Database('sentiment', db_config)
    database.language = 'text'
    builder = Builder(config)
    generator = Generator(None, system_message=config.context_builder.system_message,
        evaluator_code='Score = fraction of correct exact Positive/Negative labels on source selection examples.',
        language='text', num_paradigms=db_config.paradigm_num_to_generate)
    base_rows = ev.evaluate(BASE, val)
    base_score = sum(r['correct'] for r in base_rows)/len(base_rows)
    # Explicit IDs/timestamps keep initial copies deterministic without changing upstream code.
    for island in range(db_config.num_islands):
        database.add(Program(id=f'seed-{island}', solution=BASE, language='text', timestamp=0,
            metrics={'combined_score':base_score}), iteration=0, target_island=island)
    events = []
    step = 0
    while ev.remaining >= len(val) and ev.proposal_count < ev.proposal_limit:
        step += 1
        if database.is_paradigm_stagnating() and not database.has_active_paradigm():
            if ev.proposal_count + 2 > ev.proposal_limit:
                break  # reserve a proposal to apply the generated guidance
            best = database.get_best_program()
            prompt = generator._build_prompt(best.solution, database.get_program_proxy_score(best),
                database.get_previously_tried_ideas(), evaluator_feedback=json.dumps(feedback))
            raw = ev.propose(generator._get_system_message()+'\n\n'+prompt)
            ideas = generator._parse_response(raw)
            if ideas:
                database.set_paradigms(ideas)
            events.append(dict(kind='meta_guidance', ideas=ideas, proposal=ev.proposal_count))
        parents, context = database.sample(num_context_programs=4)
        label, parent = next(iter(parents.items()))
        paradigm = database.get_current_paradigm()
        if paradigm:
            parent = database.get_best_program()
            parents = {label:parent}
        prompt = builder.build_prompt(parents, dict(program_metrics=parent.metrics,
            other_context_programs=context, paradigm=paradigm, siblings=database.get_children(parent.id)))
        if paradigm:
            database.use_paradigm()
        raw = ev.propose(prompt['system']+'\n\n'+prompt['user']+
            '\nBaseline source TRAINING feedback (not evaluations of the current candidate):\n'+json.dumps(feedback))
        instruction = parse_rewrite(raw, language='text')
        if not instruction or not instruction.strip():
            events.append(dict(kind='invalid_rewrite', step=step, raw=raw))
            database.end_iteration(step)
            continue
        instruction = instruction.strip()
        rows = ev.evaluate(instruction, val)
        score = sum(row['correct'] for row in rows)/len(rows)
        island = database.current_island
        intensity = database.adapter.get_search_intensity(island)
        mode = database._last_sampling_mode
        database.add(Program(id=f'candidate-{step}', solution=instruction, language='text', timestamp=step,
            metrics={'combined_score':score}, parent_id=parent.id, generation=parent.generation+1),
            iteration=step, parent_id=parent.id)
        events.append(dict(kind='candidate', step=step, instruction=instruction, score=score,
            island=island, intensity=intensity, mode=mode, paradigm=paradigm))
        database.end_iteration(step)
    return dict(implementation='AdaEvolve prompt adapter using pinned upstream database, archive, adaptive scheduling, context builder and paradigm generation; custom budgeted execution loop',
        upstream_commit=SKYDISCOVER_COMMIT, config=asdict(db_config), events=events,
        final_island_count=database.num_islands)


def run_search(ev, train, val, method, seed, directory):
    if method not in METHODS:
        raise ValueError('Unknown method')
    if any(e.domain != 'sst2' or e.split != 'train' for e in train) or any(
            e.domain != 'sst2' or e.split != 'validation' for e in val):
        raise ValueError('Search accepts source training/selection only')
    if not train or not val or {e.id for e in train} & {e.id for e in val}:
        raise ValueError('Nonempty disjoint search splits required')
    base_train = ev.evaluate(BASE, train)
    ev.evaluate(BASE, val)  # common fully evaluated fallback, charged to each method
    feedback = feedback_examples(train, base_train, seed)
    detail, reason = {}, 'completed_or_budget_boundary'
    try:
        if method == 'gepa':
            detail = run_gepa(ev, train, val, seed, directory)
        else:
            detail = globals()[method](ev, train, val, seed, directory, feedback)
    except BudgetExceeded as exc:
        if 'physical-request' in str(exc):
            raise
        reason = str(exc)
    except RuntimeError as exc:
        if str(exc) != 'Truncated proposal; do not silently evaluate an incomplete instruction':
            raise
        reason = 'truncated_proposal_stopped_search'
    # Identical final selection policy for every method; no partial candidate scores.
    candidates = list(dict.fromkeys(instruction for instruction, _ in ev.rows))
    candidates = [p for p in candidates if p.strip() and all((p,e.id) in ev.rows for e in val)]
    vectors = [[ev.rows[p,e.id]['correct'] for e in val] for p in candidates]
    index = max(range(len(candidates)), key=lambda i:(sum(vectors[i]), candidates[i] == BASE,
                                                     -len(candidates[i]), -i))
    return dict(method=method, seed=seed, selected=candidates[index], candidates=candidates,
        vectors=vectors, validation_accuracy=sum(vectors[index])/len(val),
        stop_reason=reason, detail=detail, resources=ev.summary(), audit=ev.audit)
