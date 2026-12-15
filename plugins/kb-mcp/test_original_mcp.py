import asyncio, base64, hashlib, tempfile
from pathlib import Path
import httpx
import app, operations
from auth import OAuthProvider, Records
from gateway import KNOWLEDGE_BASES

pdf=b'%PDF-fixture'
doc='doc-'+'a'*32
sha=hashlib.sha256(pdf).hexdigest()
origin='https://kb.example'
async def mock(r):
 if r.url.path.endswith('/openapi.json'):
  return httpx.Response(200,json={"paths":{"/documents/{document_id}/original":{"get":{}}, "/login":{"post":{}}}})
 assert r.headers['X-API-Key']=='test-key'
 assert r.url.path.endswith('/documents/'+doc+'/original')
 if '/lead-acid/' not in r.url.path:
  return httpx.Response(404)
 return httpx.Response(200,content=pdf,headers={'Content-Type':'application/pdf','X-Content-SHA256':sha,'Content-Disposition':"attachment; filename*=UTF-8''test.pdf"})
async def run():
 with tempfile.TemporaryDirectory() as td:
  db=Path(td)/'auth.db'
  token=OAuthProvider(origin,Records(db)).issue('test','owner',['kb:read']).access_token
  a=app.create_app(origin=origin,state_path=db,api_keys=dict.fromkeys(KNOWLEDGE_BASES,'test-key'),admin_users=set(),upstream_transport=httpx.MockTransport(mock))
  async with a.router.lifespan_context(a),httpx.AsyncClient(transport=httpx.ASGITransport(a),base_url=origin) as client:
   head={'Accept':'application/json, text/event-stream'}
   args={'kb':'lead-acid','document_id':doc}
   req={'jsonrpc':'2.0','id':1,'method':'tools/call','params':{'name':'get_document_file','arguments':args}}
   assert (await client.post('/mcp',json=req,headers=head)).status_code==401
   head['Authorization']='Bearer '+token
   ls=(await client.post('/mcp',headers=head,json={'jsonrpc':'2.0','id':1,'method':'tools/list'})).json()
   assert 'get_document_file' in [t['name'] for t in ls['result']['tools']]
   result=(await client.post('/mcp',json=req,headers=head)).json()['result']
   assert result['structuredContent']['sha256']==sha
   assert base64.b64decode(result['content'][1]['resource']['blob'])==pdf
   args['kb']='battery-life'
   result=(await client.post('/mcp',json=req,headers=head)).json()['result']
   assert result['isError'] and result['structuredContent']['status']==404
   print('MCP authenticated RPC: tool registration, binary roundtrip, and wrong-workspace rejection passed.')
def test_get_original_mcp_roundtrip(monkeypatch):
    monkeypatch.setattr(app, "OPERATIONS", ())
    monkeypatch.setattr(operations, "OPERATIONS", ())
    asyncio.run(run())

