import asyncio
import base64
import hashlib
from types import SimpleNamespace
import pytest
from astrbot_plugin_astrbotex_interaction.jetmax_client import (
    JetMaxClient,JetMaxError,RequestJournal,validate_request,validate_response)
from astrbot_plugin_astrbotex_interaction.zmq_transport import ZmqRequestTimeout

class FakeControl:
    def __init__(self):
        self.is_running=True;self.channel=self;self.calls=[];self.session='session-1';self.robot='robot-1'
        self.routes=['route-1'];self.peers=(b'ex-control',);self.fail=False;self.group='A';self.hang_asset=None
        self.raw=b'\xff\xd8frozen-picture\xff\xd9';self.corrupt=False;self.gate=True;self.caps_fail=False;self.return_observation=False
        self.catalog_version='cat-1';self.prompt_version='prompt-1'
    def online_peers(self): return self.peers
    def resolve_peer(self,p):
        if p!=b'ex-control' or p not in self.peers: raise JetMaxError('peer_unavailable')
        return p
    async def request(self,method,payload,**kwargs):
        assert kwargs['peer']==b'ex-control'
        self.calls.append((method,payload))
        if method=='upper.capabilities.get':
            if self.caps_fail: raise ZmqRequestTimeout('heartbeat lost')
            return SimpleNamespace(binary=None,payload={'ok':True,'robot_id':self.robot,'route_refs':self.routes,'ex_session':self.session})
        if method=='jetmax.catalog.get':
            data={'capability':'jetmax.control.v1','schema_version':1,'catalog_version':self.catalog_version,'prompt_version':self.prompt_version,
                  'group':self.group,'execution_gate':self.gate,'profile_ready':True,
                  'binding':{'robot_id':self.robot,'route_ref':self.routes[0],'ex_session':self.session}}
        elif method=='jetmax.skill.get':
            text='按冻结目录选择自然语言动作'
            data={'skill_ref':payload['skill_ref'],'catalog_version':self.catalog_version,'version':'skill-1',
                  'content':text,'sha256':hashlib.sha256(text.encode()).hexdigest()}
        elif method=='jetmax.execution.submit':
            if self.fail: raise ZmqRequestTimeout('lost receipt')
            data={'execution_ref':'execution-1','group':self.group,'state':'queued','idempotent_replay':False}
        elif 'asset_request' in payload:
            if self.hang_asset:
                self.hang_asset.set();await asyncio.Future()
            a=payload['asset_request'];chunk=self.raw[a['offset']:a['offset']+a['max_bytes']]
            data={'asset_chunk':{'bundle_id':a['bundle_id'],'asset_sha256':a['asset_sha256'],
                'mime_type':'image/jpeg','total_bytes':len(self.raw),'offset':a['offset'],
                'bytes_base64':base64.b64encode(b'bad' if self.corrupt else chunk).decode(),'eof':a['offset']+len(chunk)==len(self.raw)}}
        elif method=='jetmax.execution.get':
            data={'execution_ref':'execution-1','group':self.group,'state':'waiting_assessment','current_step_ref':'step-1',
                  'completed_prefix':[],'unexecuted_suffix':[],'missing_fields':[],'goal_refs':[],'command_refs':[],
                  'assessment':None,'resource_state':{'resources_released':False},'frozen_versions':{},
                  'observation':{'bundle_id':'bundle-1','assets':[{'sha256':hashlib.sha256(self.raw).hexdigest()}]} if self.return_observation else None}
        else: data={'execution_ref':'execution-1','state':'cancel_requested','stop_proven':False,'resources_released':False}
        return SimpleNamespace(binary=None,payload={'schema_version':1,'request_id':payload['request_id'],'ok':True,'data':data,'error':None})

def client(control=None,journal=None,**kw):
    return JetMaxClient(control or FakeControl(),peer_id='ex-control',robot_id='robot-1',route_ref='route-1',
                        journal=journal or RequestJournal(':memory:'),enabled=True,**kw)

def submit(c,rid='same-input',text='寻找红色杯子'):
    return c.submit([{'text':text}],'cat-1','prompt-1',caller_ref='chat-1',request_id=rid)

@pytest.mark.asyncio
async def test_durable_idempotence_and_conflict(tmp_path):
    f=FakeControl();path=tmp_path/'journal.db';j=RequestJournal(path);c=client(f,j)
    first=await submit(c);assert await submit(c)==first
    assert sum(m.endswith('.submit') for m,_ in f.calls)==1
    with pytest.raises(JetMaxError,match='id_conflict'): await submit(c,text='另一个请求')
    j.close();j=RequestJournal(path);c=client(f,j)
    assert await submit(c)==first
    assert sum(m.endswith('.submit') for m,_ in f.calls)==1
    j.close()

@pytest.mark.asyncio
async def test_lost_receipt_never_retries_after_restart(tmp_path):
    f=FakeControl();f.fail=True;j=RequestJournal(tmp_path/'j');c=client(f,j)
    result=await submit(c);assert result['query_only'] and result['request_id']=='same-input'
    j.close();j=RequestJournal(tmp_path/'j');c=client(f,j)
    assert (await submit(c))['state']=='delivery_unknown'
    assert sum(m.endswith('.submit') for m,_ in f.calls)==1
    j.close()

@pytest.mark.asyncio
async def test_wrong_robot_route_session_and_visual_peer_rejected():
    for attr,value in [('robot','camera2'),('routes',['wrong']),('peers',(b'vision',))]:
        f=FakeControl();setattr(f,attr,value);c=client(f)
        with pytest.raises(JetMaxError): await submit(c)
        assert not any(m.endswith('.submit') for m,_ in f.calls)
    c=client();await c.refresh();c.control.session='session-2'
    with pytest.raises(JetMaxError,match='session_changed'): await c.refresh()
    assert not c.status()['ready']

@pytest.mark.asyncio
async def test_real_heartbeat_refresh_and_stale_revocation():
    now=[0];c=client(clock=lambda:now[0]);await c.refresh();assert c.status()['ready']
    now[0]=16;assert not c.status()['ready']
    await c.refresh();assert c.status()['ready']
    c.control.peers=();assert not c.status()['ready']

@pytest.mark.asyncio
async def test_ac_and_gate_no_model_guards_cancel_still_allowed():
    c=client();c.control.group='C'
    with pytest.raises(JetMaxError,match='c_group'): await c.submit([{'text':'a'},{'text':'b'}],'cat-1','prompt-1',caller_ref='x')
    c=client();await c.refresh()
    with pytest.raises(JetMaxError,match='a_group'): await c.assess({'execution_ref':'e','step_ref':'s','bundle_id':'b','verdict':'success','reason':'ok','evidence_refs':[]},caller_ref='x')
    with pytest.raises(JetMaxError,match='execution_unavailable'): await c.submit([{'text':'a'}],'cat-1','prompt-1',caller_ref='x',model_ready=False)
    c.control.gate=False;await c.refresh()
    with pytest.raises(JetMaxError,match='gate_or_profile'): await submit(c)
    result=await c.cancel('execution-1','stop',caller_ref='x')
    assert not result['stop_proven']

@pytest.mark.asyncio
async def test_assets_hash_and_cancel_priority():
    c=client();sha=hashlib.sha256(c.control.raw).hexdigest()
    assert (await c.read_asset('execution-1','bundle-1',sha,caller_ref='x')).startswith('data:image/jpeg;base64,')
    c.control.corrupt=True
    with pytest.raises(JetMaxError): await c.read_asset('execution-1','bundle-1',sha,caller_ref='x')
    c.control.corrupt=False;c.control.hang_asset=asyncio.Event()
    task=asyncio.create_task(c.read_asset('execution-1','bundle-1',sha,caller_ref='x'))
    await c.control.hang_asset.wait()
    await asyncio.wait_for(c.cancel('execution-1','cancel',caller_ref='x'),1)
    with pytest.raises(asyncio.CancelledError): await task

@pytest.mark.asyncio
async def test_real_heartbeat_repeated_requests_and_disconnect_revocation():
    c=client(heartbeat_sec=.03,stale_sec=.1)
    await c.start()
    try:
        await asyncio.sleep(.12)
        assert c.status()['ready'] and sum(m=='upper.capabilities.get' for m,_ in c.control.calls)>=3
        c.control.caps_fail=True
        await asyncio.sleep(.15)
        assert not c.status()['ready']
        assert not any(m.endswith('.submit') for m,_ in c.control.calls)
    finally:await c.close()

@pytest.mark.asyncio
async def test_multichunk_image_and_duplicate_offset_rejection():
    c=client();c.control.raw=b'\xff\xd8'+b'picture'*18000+b'\xff\xd9'
    sha=hashlib.sha256(c.control.raw).hexdigest()
    url=await c.read_asset('execution-1','bundle-1',sha,caller_ref='x')
    assert base64.b64decode(url.split(',',1)[1])==c.control.raw
    original=c.control.request
    async def repeated_offset(method,payload,**kwargs):
        reply=await original(method,payload,**kwargs)
        if payload.get('asset_request',{}).get('offset',0)>0:reply.payload['data']['asset_chunk']['offset']=0
        return reply
    c.control.request=repeated_offset
    with pytest.raises(JetMaxError,match='metadata_conflict'):
        await c.read_asset('execution-1','bundle-1',sha,caller_ref='x')

@pytest.mark.asyncio
async def test_catalog_new_versions_reach_next_submit_without_mixing_old_prompt():
    c=client();await c.refresh();c.control.catalog_version='cat-2';c.control.prompt_version='prompt-2'
    result=await c.catalog_get(caller_ref='x')
    assert result['catalog_version']==c.catalog['catalog_version']=='cat-2'
    with pytest.raises(JetMaxError,match='version_mismatch'):await submit(c)

@pytest.mark.asyncio
async def test_authoritative_stale_assessment_and_foreign_help_rejections_survive():
    f=FakeControl();f.group='C';original=f.request
    async def reject(method,payload,**kwargs):
        if method in ('jetmax.execution.assess','jetmax.execution.help_reply'):
            code='stale_observation' if method.endswith('.assess') else 'caller_mismatch'
            return SimpleNamespace(binary=None,payload={'schema_version':1,'request_id':payload['request_id'],'ok':False,
                'data':None,'error':{'code':code,'message':code,'fields':[]}})
        return await original(method,payload,**kwargs)
    f.request=reject;c=client(f)
    with pytest.raises(JetMaxError,match='stale_observation'):
        await c.assess({'execution_ref':'e','step_ref':'old','bundle_id':'old','verdict':'success',
            'reason':'old image','evidence_refs':[]},caller_ref='x')
    with pytest.raises(JetMaxError,match='caller_mismatch'):
        await c.help_reply('e','h','reply',caller_ref='foreign-chat')

@pytest.mark.parametrize('body',[{'steps':[{'text':'x','owner':'bad'}],'catalog_version':'c','prompt_version':'p'},
    {'execution_ref':'e','asset_request':{'bundle_id':'b','asset_sha256':'a'*64,'offset':True,'max_bytes':1}},
    {'execution_ref':'e','refresh_observation':1}, {'execution_ref':'../../x'}, {'execution_ref':'e','extra':float('nan')}])
def test_strict_input_budget_and_types(body):
    with pytest.raises(JetMaxError): validate_request('jetmax.execution.submit' if 'steps' in body else 'jetmax.execution.get',body)


@pytest.mark.asyncio
async def test_v2_catalog_single_step_and_lost_receipt():
    f = FakeControl()
    old = f.request
    async def request(method, body, **options):
        assert options["timeout_sec"] == 5
        if method.startswith("jetmax."):
            assert body["schema_version"] == 2
        response = await old(method, body, **options)
        if method == "jetmax.catalog.get":
            response.payload.update(schema_version=2)
            response.payload["data"].update(schema_version=2, capability="jetmax.control.v2")
        return response
    f.request = request
    c = client(f)
    try:
        await c.refresh()
        assert c.version == 2
        with pytest.raises(JetMaxError, match="single_step_required"):
            await c.submit([{"text":"a"},{"text":"b"}],"cat-1","prompt-1",caller_ref="chat-1")
        f.fail = True
        assert (await submit(c))["state"] == "delivery_unknown"
        assert (await submit(c))["query_only"]
        assert len([m for m, _ in f.calls if m == "jetmax.execution.submit"]) == 1
    finally:
        await c.close()
        c.journal.close()


def test_v2_observation_and_assessment_identities():
    validate_request("jetmax.execution.assess", dict(execution_ref="e", step_ref="s",
        terminal_event_id="ev", verdict="unknown", reason="test", evidence_refs=[]), 2)
    validate_request("jetmax.execution.get", dict(execution_ref="e", search_step_ref="s"), 2)
    with pytest.raises(JetMaxError, match="conflicting_observation"):
        validate_request("jetmax.execution.get", dict(execution_ref="e", feedback_step_ref="s",search_step_ref="s"), 2)
    with pytest.raises(JetMaxError, match="invalid_asset"):
        validate_request("jetmax.execution.get", dict(execution_ref="e", asset_request={
            "bundle_id":"old","asset_sha256":"a"*64,"offset":0,"max_bytes":1}), 2)


@pytest.mark.asyncio
async def test_explicit_operator_command_identity_and_replay():
    from astrbot_plugin_astrbotex_interaction.jetmax_client import operator_command
    c = client()
    scope = dict(platform="chat", conversation="room", sender="owner")
    try:
        assert "缺少唯一编号" in await operator_command(c, "submit test", message_id=None, **scope)
        assert not c.control.calls
        for _ in range(2):
            msg = await operator_command(c, "submit test", message_id="id", **scope)
            assert "execution-1" in msg
        assert sum(m.endswith(".submit") for m, _ in c.control.calls) == 1
        assert "waiting_assessment" in await operator_command(c, "get execution-1", message_id="q", **scope)
        await operator_command(c, "cancel execution-1", message_id="cancel", **scope)
        assert len({b["caller_ref"] for m, b in c.control.calls if m.startswith("jetmax.execution.")}) == 1
    finally:
        await c.close()
        c.journal.close()
