"""Approved F4 volume policy. No evaluated outcomes or fixed carrier IDs are used."""
from pathlib import Path
from tempfile import NamedTemporaryFile

import duckdb
import numpy as np
import pandas as pd


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _tiers(counts):
    r = counts[['carrier', 'size']].copy()
    _require(len(r) == 8 and r.carrier.notna().all() and r.carrier.is_unique and
             r.carrier.ne('').all() and pd.api.types.is_integer_dtype(r['size']) and
             r['size'].gt(0).all(), 'Expected eight distinct carriers with positive integer intake counts')
    r = r.sort_values(['size', 'carrier'], ascending=[False, True]).reset_index(drop=True)
    r['rank'] = range(1, 9)
    r['tier'] = ['large'] * 3 + ['middle'] * 2 + ['small'] * 3
    return r


def freeze_tiers(train_parquet: Path, cutoff: str):
    """Count distinct registered packages in [cutoff - 14 days, cutoff)."""
    c = pd.Timestamp(cutoff)
    _require(c == c.normalize() and c.tz is None, 'Expected a timezone-naive midnight cutoff')
    with duckdb.connect() as db:
        db.read_parquet(str(train_parquet)).project(
            'pkg_no,lgs_company_nm as carrier,pay_time,issue_time').create_view('history')
        # No evaluated batch inputs or transport outcomes are read for this ranking.
        db.execute('''CREATE TEMP TABLE intakes AS SELECT * FROM history
                      WHERE issue_time >= ? AND issue_time < ?''',
                   [c - pd.Timedelta(days=14), c])
        n, unique, days, bad = db.execute('''
            SELECT count(*), count(DISTINCT pkg_no), count(DISTINCT CAST(issue_time AS DATE)),
                   count(*) FILTER (WHERE pkg_no IS NULL OR pkg_no='' OR carrier IS NULL
                                    OR carrier='' OR pay_time IS NULL OR pay_time>issue_time)
            FROM intakes''').fetchone()
        _require(n == unique and bad == 0, 'Duplicate ID, missing field or invalid historical intake interval')
        _require(days == 14, '14 complete days cannot be verified from the available intake records')
        counts = db.execute('SELECT carrier,count(*) AS size FROM intakes GROUP BY carrier').df()
    return _tiers(counts)


def apply_policy(tiers, base_csv: Path, ledger: Path, test_csv: Path, out_csv: Path, *, expected_rows=911_415):
    """Apply the frozen ranks to verified base quotes; write validated, three-decimal hours."""
    base_csv, ledger, test_csv, out_csv = map(Path,(base_csv,ledger,test_csv,out_csv))
    _require(out_csv.resolve() not in {p.resolve() for p in (base_csv,ledger,test_csv)},
             'The output cannot replace an input')
    orig = tiers.sort_values('rank').reset_index(drop=True)
    rule = _tiers(tiers)
    _require(all(orig[k].equals(rule[k]) for k in ('carrier','size','rank','tier')), 'Inconsistent ranking')
    reg = pd.read_parquet(ledger,columns=['pkg_no','pay_time','issue_time','gap_us','elapsed_hours'])
    _require(len(reg)==expected_rows, 'Unexpected package count for the selected batch')
    _require(len(reg)>0 and reg.notna().all().all() and reg.pkg_no.is_unique and reg.pkg_no.ne('').all(),
             'Invalid intake registration')
    pay_us = reg.pay_time.to_numpy('datetime64[us]').astype('int64')
    issue_us = reg.issue_time.to_numpy('datetime64[us]').astype('int64')
    gaps = issue_us-pay_us
    _require(np.array_equal(gaps,reg.gap_us) and (gaps>=0).all() and
             np.array_equal(gaps/3_600_000_000.,reg.elapsed_hours),'Invalid registered time difference')
    with duckdb.connect() as db:
        test = db.execute('''SELECT pkg_no,lgs_company_nm AS carrier,
                         epoch_us(pay_time::timestamp) AS pay_us,epoch_us(issue_time::timestamp) AS issue_us
                         FROM read_csv(?,all_varchar=true,header=true)''',[str(test_csv)]).df()
    _require(test.notna().all().all() and len(test)==len(reg) and test.pkg_no.is_unique and
             test.pkg_no.isin(reg.pkg_no).all(), 'Test and ledger IDs must correspond one to one')
    test = test.set_index('pkg_no').loc[reg.pkg_no]
    _require(np.array_equal(test.pay_us,pay_us) and np.array_equal(test.issue_us,issue_us),
             'Test timestamps disagree with the intake registration')
    _require(test.carrier.isin(rule.carrier).all(),'Unknown carrier in evaluated inputs')
    base = pd.read_csv(base_csv,dtype=str,keep_default_na=False)
    _require(list(base)==['pkg_no','pred_hours'] and len(base)==len(reg) and base.pkg_no.is_unique
             and base.pkg_no.isin(reg.pkg_no).all(), 'Base quote IDs must match the intake registration')
    base = base.set_index('pkg_no').loc[reg.pkg_no].reset_index()
    _require(base.pred_hours.str.fullmatch(r'[0-9]+\.[0-9]{3}').all(), 'Base must contain three decimal hours')
    m = base.pred_hours.str.replace('.','',regex=False).astype('int64')
    floor = gaps//3_600_000 + (gaps%3_600_000 != 0)
    _require((m>0).all() and (m>=floor).all(), 'A base quote is nonpositive or below the exact intake floor')
    add = test.carrier.isin(rule.loc[rule.tier=='small','carrier']).to_numpy(dtype='int64')*12_000
    final = m+add
    _require(np.array_equal(final-m,add) and (final>=floor).all(), 'Invalid final quote')
    base['pred_hours']=(final//1000).astype(str)+'.'+(final%1000).astype(str).str.zfill(3)
    out_csv.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=out_csv.parent,suffix='.part',delete=False) as temp:
        staging = Path(temp.name)
    try:
        base.to_csv(staging,index=False,lineterminator='\r\n',encoding='utf8')
        check = pd.read_csv(staging,dtype=str,keep_default_na=False)
        _require(check.equals(base), 'CSV round-trip changed IDs or predictions')
        actual = check.pred_hours.str.replace('.','',regex=False).to_numpy(dtype='int64')
        _require((actual>=floor).all() and np.array_equal(actual-m.to_numpy(),add),
                 'Written CSV did not pass the exact lower bound or adjustment check')
        staging.replace(out_csv)
    finally:
        staging.unlink(missing_ok=True)
    return dict(rows=int(len(base)), changed=int((add>0).sum()), below_floor=0,
                gap_missing=0,gap_negative=0,pkg_unmatched=0,mean_hours=float(final.mean()/1000))
