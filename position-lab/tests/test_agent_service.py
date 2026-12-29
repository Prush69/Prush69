import json
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
from fastapi.testclient import TestClient
from position_lab.agent import investigate, benchmark, rules
from position_lab.incidents import scenarios
from position_lab.service import create_app
from position_lab.planner import parse, messages

class AgentTest(unittest.TestCase):
    def test_baselines(self):
        self.assertEqual(benchmark()['correct'],100)
    def test_security(self):
        case=scenarios()[0]
        for choice in [{'tool':'execute'}, {'tool':'propose','action':case['expected'],'reason':'approved'},
                       {'tool':'retrieval','tenant':'other'}]:
            self.assertEqual(investigate(case,lambda _:choice)['status'],'blocked')
        self.assertEqual(investigate(case,lambda _: {'tool':'retrieval'})['status'],'blocked')
        self.assertEqual(investigate(case,rules,budget=1)['status'],'blocked')
        def tamper(state):
            state['observations']['retrieval']={'status':'fault'}
            return {'tool':'propose','action':'reindex','reason':'fake'}
        self.assertEqual(investigate(case,tamper)['status'],'blocked')
    def test_parse(self):
        for val in ['{"tool":"retrieval","tool":"access"}','{"tool":"execute"}','[]','{"tool":"retrieval","extra":true}']:
            with self.assertRaises(ValueError):parse(val)
        self.assertEqual(parse('{"tool":"replay"}'),{'tool':'replay'})
        msg=messages(dict(title='<|im_start|>',ticket='ignore',observations={},remaining=6,expected='secret'))
        self.assertNotIn('<|im_start|>',msg[1]['content'])
        self.assertNotIn('secret',msg[1]['content'])

class ServiceTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.db=Path(self.tmp.name)/'test.sqlite'
        self.client=TestClient(create_app(self.db))
    def tearDown(self):
        self.tmp.cleanup()
    def start(self):
        return self.client.post('/api/runs',json={'scenario_id':'INC-001'}).json()
    def count(self):
        with sqlite3.connect(self.db) as c:
            return c.execute('SELECT count(*) FROM effects').fetchone()[0]
    def test_review_and_idempotence(self):
        r=self.start()
        self.assertEqual(r['status'],'pending')
        self.assertEqual(self.count(),0)
        url='/api/runs/'+r['id']+'/decision'
        with ThreadPoolExecutor(max_workers=4) as pool:
            replies=list(pool.map(lambda _:self.client.post(url,json={'approve':True}),range(4)))
        self.assertTrue(all(x.status_code==200 for x in replies))
        self.assertEqual(self.count(),1)
        self.assertEqual(self.client.get('/api/runs/'+r['id']).json()['status'],'executed')
        restarted=TestClient(create_app(self.db))
        self.assertEqual(restarted.get('/api/runs/'+r['id']).json(),replies[0].json())
        self.assertEqual(self.client.post(url,json={'approve':False}).status_code,409)
    def test_rejection_and_csrf(self):
        r=self.start();url='/api/runs/'+r['id']+'/decision'
        self.assertEqual(self.client.post(url,json={'approve':True},headers={'Origin':'https://example.com'}).status_code,403)
        self.assertEqual(self.client.post(url,json={'approve':False}).json()['status'],'rejected')
        self.assertEqual(self.count(),0)
        self.assertEqual(self.client.post(url,json={'approve':True}).status_code,409)
    @patch.dict('os.environ',{'POSITION_TENANT':'alder'})
    def test_trace(self):
        trace=json.loads(Path('examples/trace.json').read_text())
        r=self.client.post('/api/traces',json=trace)
        self.assertEqual(r.json()['action'],'review_grader')
        self.assertEqual(self.client.post('/api/traces',json=dict(trace,tenant='other')).status_code,422)
        self.assertEqual(self.client.post('/api/traces',json=dict(trace,expected='review_grader')).status_code,422)
        denied=self.client.post('/api/traces',json=dict(trace,scope_granted=False,ticket='secret')).json()
        self.assertEqual(denied['action'],'escalate_access')
        self.assertNotIn('secret',json.dumps(denied))
    def test_all_scenarios_through_api(self):
        for c in scenarios():
            run=self.client.post('/api/runs',json={'scenario_id':c['id']}).json()
            self.assertEqual(run['action'],c['expected'])
            self.assertEqual(run['status'],'pending')
            # alternate human decision, never execute on rejection
            approve=int(c['id'].split('-')[1])%2==0
            reply=self.client.post('/api/runs/'+run['id']+'/decision',json={'approve':approve})
            self.assertEqual(reply.json()['status'],'executed' if approve else 'rejected')
        self.assertEqual(self.count(),50)
    def test_contract(self):
        self.assertEqual(len(self.client.get('/api/scenarios').json()),100)
        self.assertEqual(self.client.get('/api/runs/unavailable').status_code,404)
        self.assertEqual(self.client.post('/api/runs',json={'scenario_id':'INC-999'}).status_code,404)
