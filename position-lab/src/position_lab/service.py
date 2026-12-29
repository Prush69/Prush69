"""Single-operator sandbox API. Intentionally bound to loopback by default."""
import json
import os
import sqlite3
import uuid
import hashlib
from contextlib import closing
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from .agent import ACTIONS, investigate, rules
from .incidents import scenarios
from .telemetry import from_trace

ROOT = Path(__file__).resolve().parents[2]

class Start(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    scenario_id: str = Field(pattern=r'^INC-[0-9]{3,8}$')

class Decision(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    approve: bool

def create_app(db_path='runs/incidents.sqlite', planner=rules, planner_name='rules'):
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    def connection():
        con = sqlite3.connect(db_path, timeout=15)
        con.row_factory = sqlite3.Row
        return con
    with closing(connection()) as con:
        con.executescript("""
        CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY, payload TEXT NOT NULL, tenant TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS effects(run_id TEXT PRIMARY KEY REFERENCES runs(id),
            action TEXT NOT NULL, receipt TEXT NOT NULL);
        """)
    app = FastAPI(title='Position Lab • Incident desk')
    catalog = {c['id']:c for c in scenarios()}
    lock = Lock()
    def persist(case, source):
        # Scope-denied fixtures contain only synthetic data, but redact them too.
        scope_denied = case['observations']['access'].get('granted') is False
        if scope_denied:
            case = dict(case, title='Access denied', ticket='[redacted]',
                        observations={k:({'status':'fault','granted':False} if k=='access'
                                         else {'status':'ok','checked':False}) for k in ACTIONS})
        with lock:
            result = investigate(case,planner)
        result.update(id=uuid.uuid4().hex, scenario_id=case['id'], planner=planner_name,
                      source=source, tenant=case['tenant'], scope_denied=scope_denied)
        with closing(connection()) as con, con:
            con.execute('INSERT INTO runs VALUES (?,?,?)',(result['id'],json.dumps(result),case['tenant']))
        return result

    @app.middleware('http')
    async def local_only(request: Request, call_next):
        # Prevent a cross-origin browser form from operating a localhost service.
        if request.method == 'POST':
            from fastapi.responses import JSONResponse
            origin=request.headers.get('origin')
            if origin and origin != str(request.base_url).rstrip('/'):
                return JSONResponse({'detail':'Cross-origin writes rejected'},status_code=403)
            if request.headers.get('content-type','').split(';')[0].strip() != 'application/json':
                return JSONResponse({'detail':'JSON required'},status_code=415)
        return await call_next(request)

    @app.get('/')
    def home():
        return FileResponse(ROOT/'ops/index.html')

    @app.get('/api/scenarios')
    def list_cases():
        return [{k:c[k] for k in ('id','title','ticket','tenant')} for c in catalog.values()]

    @app.post('/api/runs')
    def start(payload:Start):
        if payload.scenario_id not in catalog:
            raise HTTPException(404,'Scenario not found')
        return persist(catalog[payload.scenario_id], source='scenario')

    @app.post('/api/traces')
    def import_trace(payload:dict):
        try:
            case=from_trace(payload)
        except ValueError:
            raise HTTPException(422,'Invalid or ambiguous tenant-scoped trace') from None
        return persist(case, source='trace')

    def fetch(con,run_id):
        row=con.execute('SELECT payload FROM runs WHERE id=?',(run_id,)).fetchone()
        if row is None:
            raise HTTPException(404,'Run not found')
        return json.loads(row['payload'])

    @app.get('/api/runs/{run_id}')
    def get_run(run_id:str):
        with closing(connection()) as con:
            return fetch(con,run_id)

    @app.post('/api/runs/{run_id}/decision')
    def decide(run_id:str,payload:Decision):
        with closing(connection()) as con, con:
            # Serialize competing decisions. A unique effects key also guards duplicate writes.
            con.execute('BEGIN IMMEDIATE')
            result=fetch(con,run_id)
            target='executed' if payload.approve else 'rejected'
            if result['status']==target:
                return result
            if result['status']!='pending':
                raise HTTPException(409,'Run is no longer pending')
            result['status']=target
            if payload.approve:
                # Actual transactional sandbox write; no external mutation or model-generated command.
                receipt=json.dumps({'run_id':run_id,'action':result['action'],
                        'effect':'sandbox remediation record created','scope':'local only',
                        'evidence_sha256':hashlib.sha256(json.dumps(result['trace'],sort_keys=True).encode()).hexdigest()})
                con.execute('INSERT INTO effects VALUES (?,?,?)',(run_id,result['action'],receipt))
                result['receipt']=receipt
            con.execute('UPDATE runs SET payload=? WHERE id=?',(json.dumps(result),run_id))
            return result
    return app

def main():
    import argparse
    import uvicorn
    parser=argparse.ArgumentParser()
    parser.add_argument('--model')
    parser.add_argument('--four-bit',action='store_true')
    parser.add_argument('--port',type=int,default=8000)
    parser.add_argument('--db',default='runs/incidents.sqlite')
    a=parser.parse_args()
    if a.model:
        from .planner import LocalPlanner
        planner=LocalPlanner(a.model,four_bit=a.four_bit)
        name='local-llm'
    else:
        planner=rules
        name='rules'
    uvicorn.run(create_app(a.db,planner,name),host='127.0.0.1',port=a.port)

if __name__=='__main__':
    main()
