"""Run with python -m unittest discover -s code/mainline -p test_policy.py."""
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from policy import apply_policy, freeze_tiers


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.train = self.root / 'train.parquet'
        self.end = pd.Timestamp('2026-09-21')
        self.start = self.end - pd.Timedelta(days=14)
        rows = []
        # M and N tie across ranks 5/6, listed in the opposite source order.
        for name, count in [('T', 1), ('P', 2), ('N', 3), ('M', 3),
                            ('K', 5), ('H', 6), ('F', 7), ('B', 8)]:
            for i in range(count):
                when = self.start + pd.Timedelta(days=len(rows) % 14)
                rows.append((f'{name}{i}', name, when-pd.Timedelta(hours=1), when))
        rows.extend([('later','T',self.end-pd.Timedelta(days=2), self.end),
                     ('older','T',self.start-pd.Timedelta(days=1), self.start-pd.Timedelta(microseconds=1))])
        self.history = pd.DataFrame(rows, columns=['pkg_no','lgs_company_nm','pay_time','issue_time'])
        self.history.to_parquet(self.train)
        self.ledger = self.root/'ledger.parquet'
        self.test = self.root/'test.csv'
        self.base = self.root/'base.csv'
        self.out = self.root/'submission.csv'
        t = pd.DataFrame(dict(pkg_no=['0001','0002','0003'], lgs_company_nm=['N','M','B'],
                              pay_time=[self.end]*3,issue_time=[self.end+pd.Timedelta(hours=1,microseconds=1)]*3))
        t.to_csv(self.test,index=False)
        ledger=t[['pkg_no','pay_time','issue_time']].copy()
        ledger['gap_us']=3_600_000_001
        ledger['elapsed_hours']=ledger.gap_us/3_600_000_000.
        ledger.to_parquet(self.ledger,index=False)
        self.base.write_bytes(b'pkg_no,pred_hours\r\n0001,1.001\r\n0002,2.340\r\n0003,10.999\r\n')

    def ranks(self):
        return freeze_tiers(self.train,'2026-09-21')

    def run_policy(self):
        return apply_policy(self.ranks(),self.base,self.ledger,self.test,self.out,expected_rows=3)

    def test_incomplete_official_test_batch_fails(self):
        with self.assertRaisesRegex(ValueError, 'package count'):
            apply_policy(self.ranks(),self.base,self.ledger,self.test,self.out)

    def test_tie_and_window(self):
        r=self.ranks().set_index('carrier')
        self.assertEqual(list(r.index),list('BFHKMNPT'))
        self.assertEqual(r.loc['N','tier'],'small')
        self.assertEqual(r.loc['M','tier'],'middle')
        self.assertEqual(r.loc['T','size'],1)
        self.assertEqual(r.loc['T','rank'],8)

    def test_counting_duplicate_fails(self):
        pd.concat([self.history,self.history.iloc[:1]]).to_parquet(self.train,index=False)
        with self.assertRaises(ValueError): self.ranks()

    def test_incomplete_history_fails(self):
        self.history.loc[self.history.issue_time>=self.start+pd.Timedelta(days=1)].to_parquet(self.train)
        with self.assertRaises(ValueError): self.ranks()

    def test_shuffled_target_and_exact_millihours(self):
        t=pd.read_csv(self.test,dtype=str).iloc[::-1]; t.to_csv(self.test,index=False)
        r=self.run_policy()
        self.assertEqual(r['changed'],1)
        self.assertEqual(r['below_floor'],0)
        self.assertEqual(self.out.read_bytes(),b'pkg_no,pred_hours\r\n0001,13.001\r\n0002,2.340\r\n0003,10.999\r\n')

    def test_existing_floor_error_is_not_hidden_by_small_addon(self):
        self.base.write_bytes(self.base.read_bytes().replace(b'1.001',b'1.000'))
        with self.assertRaises(ValueError): self.run_policy()
        self.assertFalse(self.out.exists())

    def test_unknown_carrier_fails(self):
        t=pd.read_csv(self.test,dtype=str); t.loc[1,'lgs_company_nm']='X'; t.to_csv(self.test,index=False)
        with self.assertRaises(ValueError): self.run_policy()

    def test_mismatched_timestamp_fails(self):
        t=pd.read_csv(self.test,dtype=str)
        t.loc[0,['pay_time','issue_time']]=['2026-09-22 00:00:00','2026-09-22 01:00:00.000001']
        t.to_csv(self.test,index=False)
        with self.assertRaises(ValueError): self.run_policy()

if __name__=='__main__':
    unittest.main()
