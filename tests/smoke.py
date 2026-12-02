import os
import tempfile
_tmp = tempfile.TemporaryDirectory()
os.environ["DATABASE_URL"] = "sqlite:///" + os.path.join(_tmp.name, "test.db").replace("\\", "/")
from fastapi.testclient import TestClient
from backend.main import app
from ml.prediction import predict
with TestClient(app) as c:
    assert c.get('/api/health').status_code==200
    assert c.get('/').status_code==200
    for p in [{'seed':43},{'seed':43,'spike_t':110}]:
        r=c.post('/api/telemetry',json=p); assert r.status_code==200,r.text; assert len(r.json()['rows'])==500
    assert len(predict._cache)==2
    assert c.get('/api/runs').status_code==200
    assert c.post('/api/telemetry/csv',json={}).status_code==200
print('API smoke tests and distinct cache entries passed')
