"""Run the team's F4 submission predictor on the official September batch."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prepare import prepare_train
from base import generate_base

CUTOFF = '2026-09-21'

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True,
                        help='Official package data directory containing the two CSV files')
    parser.add_argument('--output-dir', type=Path, required=True,
                        help='New or empty local directory; contains private audit files and predictions')
    parser.add_argument('--score-py', type=Path, help='Official tools/score.py (default: sibling of data directory)')
    args = parser.parse_args()
    if not __debug__:
        parser.error('Run without -O so the upstream checks stay enabled.')
    data, out = args.data_dir.resolve(), args.output_dir.resolve()
    score = args.score_py.resolve() if args.score_py else data.parent/'tools'/'score.py'
    train_csv, test = data/'train_202608_0920.csv', data/'test_202609.csv'
    upstream = HERE.parent/'yws'/'v2'/'scripts'
    for path in [train_csv, test, score, upstream/'f4lib.py', upstream/'12_lgb_cqr.py']:
        if not path.is_file():
            parser.error(f'Missing input: {path}')
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error('Choose a new or empty output directory to preserve previous results.')
    out.mkdir(parents=True, exist_ok=True)
    audit = out/'audit'
    audit.mkdir()
    train = audit/'train.parquet'
    print('Preparing the local training file.', flush=True)
    prepare_train(train_csv, train)
    from policy import apply_policy, freeze_tiers
    tiers = freeze_tiers(train, CUTOFF)
    tiers.to_csv(audit/'historical_tiers.csv', index=False)
    print('Historical volume ranks frozen. Computing V2 base quotes.', flush=True)
    baseline, ledger = generate_base(train, test, audit, CUTOFF, upstream, score)
    submission = out/'submission.csv'
    result = apply_policy(tiers, baseline, ledger, test, submission)
    with submission.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    report = dict(cutoff=CUTOFF, fit_limit=1_000_000, rounds=400, small_add_hours=12,
                  file=submission.name, sha256=digest, official_test_A=None, validation=result)
    (audit/'submission.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'Validated output: {submission}\nSHA-256: {digest}', flush=True)

if __name__ == '__main__':
    main()
