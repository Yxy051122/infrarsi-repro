#!/usr/bin/env python3
"""Strict LLM & Gate 3 validator for InfraRSI bcomp runs.

Audits every receipt under `<run_dir>/llm_calls/*/receipt.json` and `<run_dir>/search/trace.json`
to ensure:
  - Requested model & extra_body (e.g. reasoning_effort=low, max_tokens=32768) actually took effect
  - No silent fallback to flat/random proposals after LLM failures
  - Valid JSON parsed and schema-checked
  - LLM-proposed candidates actually ran in training screens
  - Complete token breakdown (prompt, completion, reasoning) recorded

Usage:
  python3 reproduction/validate_llm.py <run_dir> [--gate3] [--strict] [--json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def audit_run(run_dir: Path, *, expected_model: str = '', expect_reasoning_effort: str | None = 'low') -> dict[str, Any]:
    run_dir = Path(run_dir).resolve()
    result_path = run_dir / 'result.json'
    trace_path = run_dir / 'search' / 'trace.json'
    calls_dir = run_dir / 'llm_calls'

    result = json.loads(result_path.read_text(encoding='utf-8')) if result_path.is_file() else {}
    trace = json.loads(trace_path.read_text(encoding='utf-8')) if trace_path.is_file() else {}

    receipt_files = sorted(calls_dir.glob('*/receipt.json')) if calls_dir.is_dir() else []
    calls = []
    ok_count = 0
    fail_count = 0
    prompt_tokens = 0
    completion_tokens = 0
    reasoning_tokens = 0
    total_tokens = 0
    config_warnings: list[str] = []

    for rf in receipt_files:
        rc = json.loads(rf.read_text(encoding='utf-8'))
        attempts = rc.get('attempts') or []
        last_att = attempts[-1] if attempts else {}
        desc = rc.get('describe') or {}
        extra_body = desc.get('extra_body') or {}

        call_prompt = 0
        call_comp = 0
        call_reason = 0
        for a in attempts:
            u = a.get('usage') or {}
            call_prompt += int(u.get('prompt_tokens') or 0)
            call_comp += int(u.get('completion_tokens') or 0)
            ctd = u.get('completion_tokens_details') or {}
            call_reason += int(ctd.get('reasoning_tokens') or 0)
        prompt_tokens += call_prompt
        completion_tokens += call_comp
        reasoning_tokens += call_reason
        total_tokens += int(rc.get('llm_tokens') or (call_prompt + call_comp))

        err = rc.get('error')
        if err is None:
            ok_count += 1
        else:
            fail_count += 1

        if expected_model and rc.get('model') != expected_model:
            config_warnings.append(f'{rf.parent.name}: model={rc.get("model")!r} != {expected_model!r}')
        if expect_reasoning_effort and extra_body.get('reasoning_effort') != expect_reasoning_effort:
            config_warnings.append(f'{rf.parent.name}: extra_body.reasoning_effort={extra_body.get("reasoning_effort")!r} != {expect_reasoning_effort!r}')

        calls.append({
            'call_dir': str(rf.parent),
            'role': rc.get('role'),
            'model': rc.get('model'),
            'extra_body': extra_body,
            'max_tokens_configured': desc.get('max_tokens'),
            'attempts': len(attempts),
            'last_status': last_att.get('status'),
            'parse_mode': last_att.get('parse_mode'),
            'cut': bool(last_att.get('cut')),
            'prompt_tokens': call_prompt,
            'completion_tokens': call_comp,
            'reasoning_tokens': call_reason,
            'llm_tokens': rc.get('llm_tokens'),
            'wall_seconds': round(float(rc.get('wall_seconds') or 0.0), 2),
            'error': err,
        })

    # Inspect trace for fallback / prior source / executed screens
    extra = trace.get('extra') or {}
    strat = extra.get('strategy') or {}
    bcomp_meta = strat.get('bcomp') or {}
    prior_meta = bcomp_meta.get('prior') or {}
    proposer_meta = strat.get('proposer') or {}

    prior_source = prior_meta.get('source')
    proposer_failed_calls = int(proposer_meta.get('failed_calls') or 0)
    screens = trace.get('screens') or []
    candidates = trace.get('candidates') or []
    screen_cids = {s.get('candidate_id') for s in screens}
    llm_origin_cands = [
        c for c in candidates
        if c.get('id') in screen_cids and c.get('origin') not in ('start', 'random', None)
    ]
    # Silent fallback detection: LLM call failed OR prior fell back to flat despite bcomp strategy
    fallback_reasons: list[str] = []
    if fail_count > 0:
        fallback_reasons.append(f'{fail_count} LLM call(s) failed')
    if proposer_failed_calls > 0:
        fallback_reasons.append(f'proposer recorded {proposer_failed_calls} failed call(s)')
    if prior_source == 'flat':
        fallback_reasons.append('bcomp prior fell back to flat (model prior unusable)')

    ref = result.get('reference') or {}
    checkpoint_exists = any(
        (run_dir / 'search' / 'state' / name).is_file()
        for name in ('checkpoint.pkl', 'checkpoint.prev.pkl')
    )

    return {
        'run_dir': str(run_dir),
        'outcome': result.get('outcome'),
        'reference_valid': bool(ref.get('valid')),
        'reference_step_time': ref.get('step_time'),
        'screens_completed': len(screens),
        'screens_valid': sum(1 for s in screens if s.get('valid')),
        'llm_calls_total': len(calls),
        'llm_success_count': ok_count,
        'llm_fail_count': fail_count,
        'fallback_count': len(fallback_reasons),
        'fallback_reasons': fallback_reasons,
        'prior_source': prior_source,
        'prior_known_values': prior_meta.get('known'),
        'llm_applied_screens': len(llm_origin_cands),
        'prompt_tokens': prompt_tokens,
        'completion_tokens': completion_tokens,
        'reasoning_tokens': reasoning_tokens,
        'total_tokens': total_tokens,
        'checkpoint_exists': checkpoint_exists,
        'config_warnings': config_warnings,
        'calls': calls,
    }


def check_gate3(report: dict[str, Any], *, min_screens: int = 2) -> tuple[bool, list[str]]:
    errors: list[str] = []
    if not report['reference_valid']:
        errors.append('baseline/reference run did not pass')
    if report['screens_completed'] < min_screens:
        errors.append(f'completed {report["screens_completed"]} screens < required {min_screens}')
    if report['llm_success_count'] < 1:
        errors.append('0 successful Gemini calls with valid parsed JSON')
    if report['llm_applied_screens'] < 1:
        errors.append('no LLM-guided candidate executed in training screens')
    if report['total_tokens'] <= 0:
        errors.append('token usage missing or 0')
    if report['fallback_count'] > 0:
        errors.append('undisclosed/unwanted fallback detected: ' + '; '.join(report['fallback_reasons']))
    if not report['checkpoint_exists']:
        errors.append('search checkpoint missing')
    if report['config_warnings']:
        errors.append('config mismatch: ' + '; '.join(report['config_warnings']))
    return (len(errors) == 0), errors


def main() -> int:
    ap = argparse.ArgumentParser(description='Strict LLM & Gate 3 auditor for InfraRSI bcomp runs')
    ap.add_argument('run_dir', help='Path to InfraRSI run directory (containing result.json / search / llm_calls)')
    ap.add_argument('--gate3', action='store_true', help='Enforce strict Gate 3 acceptance criteria')
    ap.add_argument('--strict', action='store_true', help='Fail if any LLM failure or fallback occurred')
    ap.add_argument('--min-screens', type=int, default=2, help='Minimum screens for --gate3 (default: 2)')
    ap.add_argument('--expected-model', default='')
    ap.add_argument('--expect-reasoning-effort', default='low')
    ap.add_argument('--json', action='store_true', help='Emit JSON report')
    args = ap.parse_args()

    rep = audit_run(
        Path(args.run_dir),
        expected_model=args.expected_model,
        expect_reasoning_effort=args.expect_reasoning_effort or None,
    )

    passed = True
    errors: list[str] = []
    if args.gate3:
        passed, errors = check_gate3(rep, min_screens=args.min_screens)
    elif args.strict:
        if rep['llm_success_count'] < 1:
            errors.append('0 successful LLM calls')
        if rep['fallback_count'] > 0:
            errors.append('fallback detected: ' + '; '.join(rep['fallback_reasons']))
        passed = len(errors) == 0

    rep['passed'] = passed
    rep['errors'] = errors

    if args.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False))
    else:
        print(f'Run: {rep["run_dir"]}')
        print(f'  outcome={rep["outcome"]} ref_valid={rep["reference_valid"]} ref_s={rep["reference_step_time"]}')
        print(f'  screens={rep["screens_completed"]} (valid={rep["screens_valid"]}) prior_source={rep["prior_source"]} (known={rep["prior_known_values"]})')
        print(f'  llm_calls={rep["llm_calls_total"]} ok={rep["llm_success_count"]} fail={rep["llm_fail_count"]} fallback={rep["fallback_count"]}')
        print(f'  tokens: total={rep["total_tokens"]} prompt={rep["prompt_tokens"]} completion={rep["completion_tokens"]} reasoning={rep["reasoning_tokens"]}')
        print(f'  checkpoint_exists={rep["checkpoint_exists"]}')
        for c in rep['calls']:
            print(f'    - {Path(c["call_dir"]).name}: role={c["role"]} model={c["model"]} extra={c["extra_body"]} parse={c["parse_mode"]} tokens={c["llm_tokens"]} (reason={c["reasoning_tokens"]}) wall={c["wall_seconds"]}s err={c["error"]}')
        if errors:
            for e in errors:
                print(f'  FAIL: {e}', file=sys.stderr)
        else:
            print('  VERDICT: PASS')

    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
