"""Build human-readable, CSV and offline HTML views of a completed campaign."""
import argparse
import collections
import csv
import html
import json
from pathlib import Path
import re
import statistics
import numpy as np


def average(values):
    return sum(values) / len(values) if values else None


def cache_nmse(record, kind):
    diagnostic = record.get('cache_diagnostics')
    if not diagnostic:
        return None
    layers = diagnostic['layers']
    power = sum(sum(layer[kind]['reference_power']) for layer in layers)
    error = sum(sum(layer[kind]['error_sum']) for layer in layers)
    return error / power if power else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--campaign', type=Path, required=True)
    args = parser.parse_args()
    base = args.campaign.resolve()
    records = [json.loads(line) for line in (base / 'predictions.jsonl').read_text().splitlines()]
    examples = {r['example_id']: r for r in
                (json.loads(line) for line in (base / 'evaluation-examples.jsonl').read_text().splitlines())}
    methods = ['native', 'no_context', 'reinject', 'source', 'identity', 'cfm', 'kv_lingo', 'cachebridge', 'cachelink']
    indexed = {(r['example_id'], r['method']): r for r in records}
    assert len(indexed) == len(records) == 98 * len(methods)
    assert all((key, method) in indexed for key in examples for method in methods)
    cells = sorted({(r['source_name'], str(r['length_variant'])) for r in records})
    compact = []
    flags = collections.defaultdict(collections.Counter)
    for record in records:
        native = indexed[(record['example_id'], 'native')]
        flags[record['method']]['examples'] += 1
        if native['em'] == 1 and record['em'] == 0:
            flags[record['method']]['native_exact_method_miss'] += 1
            if record['f1'] > 0:
                flags[record['method']]['native_exact_partial_overlap'] += 1
        if record['stop_reason'] == 'token_limit':
            flags[record['method']]['token_limit'] += 1
        code_present = None
        if record['source_name'] == 'synthetic_debug':
            codes = set(re.findall(r'(?<!\d)\d{8}(?!\d)', record['prediction']))
            code_present = bool(codes & set(record['answers']))
            flags[record['method']]['synthetic_examples'] += 1
            flags[record['method']]['correct_code_present'] += code_present
            flags[record['method']]['correct_code_format_miss'] += code_present and record['em'] == 0
        compact.append(dict(example_id=record['example_id'], document_id=record['document_id'],
             source=record['source_name'], length=str(record['length_variant']), method=record['method'],
             em=record['em'], f1=record['f1'], prediction=record['prediction'],
             native_em=native['em'], native_f1=native['f1'],
             native_exact_method_miss=bool(native['em'] == 1 and record['em'] == 0),
             f1_delta_native=record['f1'] - native['f1'],
             f1_delta_no_context=record['f1'] - indexed[(record['example_id'], 'no_context')]['f1'],
             synthetic_code_present=code_present,
             stop_reason=record['stop_reason'], output_tokens=len(record['token_ids']),
             first_token_kl=record['first_token_kl'],
             mean_gold_nll=record['gold_continuation']['mean_gold_nll'] if record['gold_continuation'] else None,
             gold_probe_truncated=record['gold_continuation']['truncated'] if record['gold_continuation'] else None,
             cache_k_nmse=cache_nmse(record, 'K'),
             cache_v_nmse=cache_nmse(record, 'V'),
             handoff_seconds=average(record['first_answer_token_seconds']),
             generation_seconds=average([t['generation_seconds'] for t in record['timing_samples']]),
             handoff_matmul_flops=record['handoff_matmul_flops'],
             translator_parameters=record['translator_parameters']))
    with (base / 'results.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(compact[0]))
        writer.writeheader()
        writer.writerows(compact)
    aggregates = []
    for source, length in cells:
        for method in methods:
            rows = [r for r in compact if r['source'] == source and r['length'] == length and r['method'] == method]
            aggregates.append(dict(source=source, length=length, method=method, examples=len(rows),
                em=average([r['em'] for r in rows]), f1=average([r['f1'] for r in rows]),
                handoff_seconds=average([r['handoff_seconds'] for r in rows]),
                matmul_flops=average([r['handoff_matmul_flops'] for r in rows]),
                first_token_kl=average([r['first_token_kl'] for r in rows]),
                synthetic_code_present=average([r['synthetic_code_present'] for r in rows]) if source == 'synthetic_debug' else None,
                token_limit_fraction=average([r['stop_reason'] == 'token_limit' for r in rows])))
    (base / 'aggregate-table.json').write_text(json.dumps(aggregates, indent=2) + '\n')
    (base / 'failure-flags.json').write_text(json.dumps(dict(flags), indent=2) + '\n')
    # This is explicitly a post-hoc diagnostic; keep prespecified EM/F1 unchanged.
    retrieval_intervals = {}
    synthetic = [r for r in compact if r['source'] == 'synthetic_debug']
    for length in ['all', '256', '2048', '4096']:
        cell = synthetic if length == 'all' else [r for r in synthetic if r['length'] == length]
        docs = sorted({r['document_id'] for r in cell})
        draws = np.random.default_rng(620004).integers(len(docs), size=(2000, len(docs)))
        values = {}
        for method in methods:
            by_doc = [average([r['synthetic_code_present'] for r in cell if r['document_id'] == d and r['method'] == method]) for d in docs]
            values[method] = np.array(by_doc, dtype=float)
        retrieval_intervals[length] = {}
        native_draws = values['native'][draws].mean(1)
        for method in methods:
            boot = values[method][draws].mean(1)
            retrieval_intervals[length][method] = dict(score=float(values[method].mean()),
                ci95=np.quantile(boot, [0.025, 0.975]).tolist(),
                delta_native_ci95=np.quantile(boot - native_draws, [0.025, 0.975]).tolist(),
                independent_documents=len(docs), posthoc=True)
    (base / 'synthetic-code-presence.json').write_text(json.dumps(retrieval_intervals, indent=2) + '\n')
    lines = ['# Initial four-method comparison', '',
             'Completed local development evaluation: **98 examples, 26 document groups, nine conditions, 882 predictions**.', '',
             '**Frozen Qwen3-0.6B → Qwen3-1.7B**, Apple M4 Pro / MPS, float32, SDPA, batch one, greedy non-thinking generation.', '',
             'The four methods are paper-mechanism reimplementations with the bounded training/data choices in [PROTOCOL.md](PROTOCOL.md). '
             'These scores describe this pilot, not the papers\' fully trained methods. No final holdout was used.', '',
             '## Quality overview', '',
             'Retrieval repeats 16 document groups at three context lengths. RepLiQA has 50 questions from ten document groups. '
             'Code presence is an explicitly post-hoc content diagnostic, described below.', '',
             '| Condition | Retrieval exact / 48 | Correct code present / 48 | RepLiQA exact / 50 | RepLiQA token F1 |',
             '|---|---:|---:|---:|---:|']
    for method in methods:
        synthetic_rows = [r for r in compact if r['source'] == 'synthetic_debug' and r['method'] == method]
        natural_rows = [r for r in compact if r['source'] == 'repliqa' and r['method'] == method]
        lines.append(f"| {method} | {int(sum(r['em'] for r in synthetic_rows))} | {flags[method]['correct_code_present']} | {int(sum(r['em'] for r in natural_rows))} | {100*average([r['f1'] for r in natural_rows]):.1f}% |")
    stage = json.loads((base / 'stages/evaluate-98-examples.json').read_text())
    lines += ['', f"The successful resumed evaluation stage took **{stage['elapsed_seconds']/60:.1f} minutes**. "
              'Earlier fitting/training, archive preparation, and restart time are additional. '
              'This includes nine conditions, two timing repetitions, generation up to 64 tokens, and diagnostic probes; '
              'five matching control predictions from the interrupted attempt were reused.', '']
    lines += ['', '## Quality and cost by dataset and length', '',
              '| Dataset | Length | Method | N | EM | Token F1 | Mean handoff seconds | Matmul GFLOPs |',
              '|---|---:|---|---:|---:|---:|---:|---:|']
    for r in aggregates:
        lines.append(f"| {r['source']} | {r['length']} | {r['method']} | {r['examples']} | {100*r['em']:.1f}% | {100*r['f1']:.1f}% | {r['handoff_seconds']:.3f} | {r['matmul_flops']/1e9:.1f} |")
    validation = json.loads((base / 'initial-validation.json').read_text())
    lines += ['', '## Checkpoint selection before QA', '',
              'Both trained methods ran all 200 updates. The evaluation checkpoint was selected by '
              'mean forward KL on eight separate FineWeb validation documents (16 prefix variants), '
              'before QA evaluation. Lower KL means closer native receiver continuation distributions; '
              'it is not a task accuracy score.', '',
              '| Method | Initial validation KL | Selected step | Selected validation KL | Step 200 validation KL |',
              '|---|---:|---:|---:|---:|']
    for method in ['kv_lingo', 'cachelink']:
        curve = json.loads((base / 'checkpoints' / method / 'learning-curve.json').read_text())
        best = curve['best']
        lines.append(f"| {method} | {validation[method]['mean_kl']:.4f} | {best['step']} | {best['mean_kl']:.4f} | {curve['latest_validation']['mean_kl']:.4f} |")
    lines += ['', 'Later updates did not improve this validation criterion. These observations motivate '
              'checking data, optimization, and the training-to-QA distribution gap before assuming '
              'that more updates alone will fix task errors. All intermediate checkpoints remain archived.', '',
              '## Retrieval content versus answer formatting', '',
              'This additional diagnostic was added after inspecting the first evaluated case: '
              'some methods returned the correct code inside a full sentence, which strict EM marks wrong. '
              'It does not replace the prespecified EM/F1 scores. Code-present counts the exact gold '
              'eight-digit code with digit boundaries anywhere in the output; it does not require a unique or concise answer.', '',
              '| Method | Correct code present / 48 | Correct code present but strict EM fails |',
              '|---|---:|---:|']
    for m in methods:
        lines.append(f"| {m} | {flags[m]['correct_code_present']} | {flags[m]['correct_code_format_miss']} |")
    lines += ['', '## Observed failure flags', '',
              'A native-exact/method-miss flag identifies a lost literal answer on an item B answers correctly. '
              'Partial token overlap and token-limit flags need answer inspection. These flags do not establish a cause.', '',
              '| Method | Native exact / method miss | Of those, partial overlap | Hit generation limit |',
              '|---|---:|---:|---:|']
    for m in methods:
        lines.append(f"| {m} | {flags[m]['native_exact_method_miss']} | {flags[m]['native_exact_partial_overlap']} | {flags[m]['token_limit']} |")
    lines += ['', '## What can and cannot be inferred', '',
              '- Native versus no-context checks whether these items reward using the document.',
              '- Native versus reinjection checks the evaluation cache path. Their generated tokens must agree.',
              '- The short generic-text fitting/training budget, post-key-norm coordinate choice, support width, and prompt distribution all affect transfer. '
              'An error here is not evidence that the source cache lacks the answer or that the published method has reached its ceiling.',
              '- Inspect checkpoint learning curves and held-out text KL before attributing a failure to model architecture.',
              '- Cache reconstruction diagnostics quantify mismatch. CSV K/V NMSE is total squared error divided by total native squared magnitude, '
              'summed across layers, heads, and prefix positions. Per-layer/head/token values remain in each prediction JSON. '
              'Their correlation with answer quality does not establish causation.',
              '- Timings describe warm weights, batch one, this Mac/MPS adapter, and the recorded cost boundary. '
              'They do not reproduce distributed serving systems or published GPU speedups.',
              '- Confidence intervals in `summary.json` use paired document bootstrap, separately by dataset/length. '
              'There are 16 synthetic and ten natural QA document groups, so uncertainty is substantial.', '',
              '## Files', '',
              '- [Inspected error examples and interpretation limits](OBSERVED-ERRORS.md)',
              '- [Every answer in an offline browser](cases.html)',
              '- [One row per prediction](results.csv)',
              '- [Detailed quality and cost summary](summary.json)',
              '- [Exact method/data/code identity](evaluation-context.json)',
              '- [Locally archived reference papers and provenance](references/source-manifest.json), including CacheBridge v2.',
              '- [Initial held-out text validation](initial-validation.json)',
              '- `checkpoints/`: initial/intermediate/final weights, optimizer/RNG state, validation curves, chosen checkpoint.',
              '- `predictions/`, `raw-logits/`: durable individual outputs, generation traces, gold-answer probes, layer/head/token cache diagnostics.',
              '- `input-snapshot/`: original code, locked environment, input data, prior experiments, and model weights.',
              '- `SHA256-complete.json`: complete file inventory with SHA-256 verification against the second local copy.', '',
              f'Second copy: `/Users/rafaelhajjar/Documents/Research Backups/CIS6200/{base.name}/`. '
              'Both copies are on this computer; physical disk-loss protection would require another device or an external backup.', '']
    (base / 'REPORT.md').write_text('\n'.join(lines))
    esc = lambda v: html.escape(str(v))
    page = ['<!doctype html><meta charset="utf-8"><title>CIS 6200 initial comparison</title>',
            '<style>body{font:16px/1.5 system-ui;max-width:1250px;margin:35px auto;padding:0 20px;color:#18212c} '
            'table{border-collapse:collapse;width:100%}td,th{text-align:left;vertical-align:top;border-bottom:1px solid #ddd;padding:7px} '
            'details{margin:18px 0;padding:12px;border:1px solid #ccd3db;border-radius:8px}pre{white-space:pre-wrap;overflow-wrap:anywhere} '
            'input{width:100%;font:inherit;padding:10px;box-sizing:border-box}summary{cursor:pointer;font-weight:650}small{color:#536171}</style>',
            '<h1>CIS 6200: initial four-method comparison</h1>',
            '<p>98 development examples. Frozen Qwen3-0.6B → Qwen3-1.7B. Bounded pilot implementations; see PROTOCOL.md for paper departures.</p>',
            '<p><a href="REPORT.md">Report</a> · <a href="results.csv">CSV</a> · <a href="summary.json">Summary with uncertainty</a></p>',
            '<input id="filter" placeholder="Filter by question, answer, example ID, or source">']
    for key, example in examples.items():
        page.append('<details class="case"><summary>' + esc(example['source_name']) + ' / ' + esc(example['length_variant']) + ' — ' + esc(example['question']) + '</summary>')
        page.append('<small>' + esc(key) + ' · document ' + esc(example['document_id']) + '</small>')
        page.append('<p><b>Gold:</b> ' + esc(' | '.join(example['answers'])) + '</p>')
        page.append('<p><b>Support:</b> ' + esc(example.get('support_annotation', '')) + '</p>')
        page.append('<table><tr><th>Condition</th><th>Prediction</th><th>EM / F1</th><th>Handoff</th><th>First-token KL</th><th>Stop</th></tr>')
        for method in methods:
            r = indexed[(key, method)]
            metadata = 'predictions/' + Path(r['raw_logits_path']).with_suffix('.json').name
            page.append('<tr><td><a href="' + esc(metadata) + '">' + esc(method) + '</a></td><td>' + esc(r['prediction']) + '</td><td>' +
                        f"{r['em']:.2f} / {r['f1']:.2f}" + '</td><td>' + f"{average(r['first_answer_token_seconds']):.3f}s" +
                        '</td><td>' + f"{r['first_token_kl']:.3f}" + '</td><td>' + esc(r['stop_reason']) + '</td></tr>')
        page.append('</table><details><summary>Original context</summary><pre>' + esc(example['context_text']) + '</pre></details></details>')
    page.append('<script>document.getElementById("filter").addEventListener("input",e=>{const q=e.target.value.toLowerCase();document.querySelectorAll("details.case").forEach(d=>d.hidden=!d.textContent.toLowerCase().includes(q))})</script>')
    (base / 'cases.html').write_text('\n'.join(page))
    print('Created REPORT.md, cases.html, results.csv, aggregate-table.json, failure-flags.json')


if __name__ == '__main__':
    main()
