import json
from pathlib import Path
import tempfile
import unittest

from position_lab.data import synthetic
from position_lab.run import evaluate
from position_lab.report import summarize, verify, paired


class Stub:
    def generate(self, prompt):
        return dict(text='missing', prompt_tokens=100, completion_tokens=1,
                    latency_ms=1, finish_reason='stop')


class PipelineTest(unittest.TestCase):
    def test_resume_replay_and_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'sample.jsonl'
            params = dict(nq=None,limit=2,docs=4,positions=[1,2,4],seed=48,variants=['standard'])
            cases = list(synthetic(2,4,params['positions'],48))
            evaluate(cases[:2],Stub(),params['variants'],path,params)
            evaluate(cases,Stub(),params['variants'],path,params)
            rows = [json.loads(s) for s in path.read_text().splitlines()]
            self.assertEqual(verify(rows,params),6)
            self.assertEqual(summarize(rows,[1,2,4],['standard'],2)['generations'],6)
            with self.assertRaises(ValueError):
                evaluate(cases,Stub(),params['variants'],path,{**params,'seed':18})
            with self.assertRaises(ValueError):
                summarize(rows[:-1],[1,2,4],['standard'],2)
            with self.assertRaises(ValueError):
                summarize(rows+rows[:1],[1,2,4],['standard'],2)
            rows[0]['hit'] = 1
            with self.assertRaises(ValueError):
                verify(rows,params)

    def test_signed_contrast(self):
        rows = [dict(case='a', position=p, variant=v, hit=int(p!=5 or v=='repeat'),
                     prompt_tokens=1,completion_tokens=1,latency_ms=1,finish_reason='stop')
                for p in [1,5,10] for v in ['standard','repeat']]
        r = summarize(rows,[1,5,10],['standard','repeat'],1)
        self.assertEqual(r['standard_edges_minus_central_slot'],{'delta_pp':100})
        self.assertEqual(r['repeat_minus_standard'],{'delta_pp':33.333})
        self.assertEqual(paired([0]*21,draws=100)['ci95_pp'],[0,0])
