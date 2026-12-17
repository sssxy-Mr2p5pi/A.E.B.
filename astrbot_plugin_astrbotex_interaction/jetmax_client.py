"""JetMax v2/v1 client. Negotiate on catalog reads only. Never replay motion."""
from __future__ import annotations
import asyncio
import base64
import hashlib
import json
import re
import sqlite3
import time
import uuid
from pathlib import Path
from .control_channel import ControlError
from .zmq_transport import ZmqTransportError, ZmqRemoteError

METHODS = frozenset(('jetmax.catalog.get','jetmax.skill.get','jetmax.execution.submit',
    'jetmax.execution.get','jetmax.execution.assess','jetmax.execution.cancel','jetmax.execution.help_reply'))
FIELDS = {
    'jetmax.catalog.get': (set(),set()),
    'jetmax.skill.get': ({'skill_ref','catalog_version'},set()),
    'jetmax.execution.submit': ({'steps','catalog_version','prompt_version'},set()),
    'jetmax.execution.get': ({'execution_ref'},{'refresh_observation','asset_request'}),
    'jetmax.execution.assess': ({'execution_ref','step_ref','bundle_id','verdict','reason','evidence_refs'},set()),
    'jetmax.execution.cancel': ({'execution_ref','reason'},set()),
    'jetmax.execution.help_reply': ({'execution_ref','help_ref','reply_text'},set()),
}

class JetMaxError(ValueError):
    def __init__(self,code,fields=()):
        super().__init__(code);self.code=code;self.fields=list(fields)

def canonical(value):
    try: return json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
    except (TypeError,ValueError) as e: raise JetMaxError('invalid_json') from e

def wire_id(value):
    return (isinstance(value,str) and 0<len(value)<=128 and value==value.strip()
            and not any(c<' ' or c=='\x7f' for c in value) and '/' not in value and '\\' not in value)

def validate_request(method,body,version=1):
    if method not in METHODS: raise JetMaxError('unsupported_method')
    required,optional=FIELDS[method]
    if version == 2:
        if method == "jetmax.execution.assess":
            required = (required - {"bundle_id"}) | {"terminal_event_id"}
        if method == "jetmax.execution.get":
            optional = optional | {"feedback_step_ref", "search_step_ref"}
            if isinstance(body, dict) and len(optional.intersection(body)) > 1:
                raise JetMaxError("conflicting_observation_request")
    if not isinstance(body,dict) or not required<=body.keys() or body.keys()-required-optional:
        raise JetMaxError('invalid_fields')
    if len(canonical(body))>128*1024: raise JetMaxError('payload_too_large')
    for k,v in body.items():
        if k.endswith('_ref') or k in ('catalog_version','prompt_version','bundle_id','terminal_event_id'):
            if not wire_id(v): raise JetMaxError('invalid_reference',[k])
        if k in ('reason','reply_text') and (not isinstance(v,str) or not 0<len(v)<=2048):
            raise JetMaxError('invalid_text',[k])
    if 'steps' in body:
        steps=body['steps']
        if not isinstance(steps,list) or not 1<=len(steps)<=32: raise JetMaxError('invalid_steps')
        if version == 2 and len(steps) != 1:
            raise JetMaxError("single_step_required")
        for s in steps:
            if (not isinstance(s,dict) or set(s)!={'text'} or not isinstance(s['text'],str)
                    or not s['text'].strip() or len(s['text'])>2048): raise JetMaxError('invalid_steps')
    if 'verdict' in body and body['verdict'] not in ('success','failure','unknown'): raise JetMaxError('invalid_verdict')
    if 'evidence_refs' in body:
        refs=body['evidence_refs']
        if not isinstance(refs,list) or len(refs)>32 or not all(wire_id(r) for r in refs): raise JetMaxError('invalid_evidence')
    if 'refresh_observation' in body and type(body['refresh_observation']) is not bool: raise JetMaxError('invalid_refresh')
    if 'asset_request' in body:
        if 'refresh_observation' in body: raise JetMaxError('conflicting_observation_request')
        a=body['asset_request']
        identity = {"step_ref", "viewpoint_id"} if version == 2 else {"bundle_id"}
        if not isinstance(a,dict) or set(a) != identity | {"asset_sha256", "offset", "max_bytes"}:
            raise JetMaxError("invalid_asset_request")
        if not all(wire_id(a[k]) for k in identity) or not isinstance(a['asset_sha256'],str) or not re.fullmatch('[0-9a-f]{64}',a['asset_sha256']): raise JetMaxError('invalid_asset_reference')
        if type(a['offset']) is not int or a['offset']<0 or type(a['max_bytes']) is not int or not 1<=a['max_bytes']<=49152: raise JetMaxError('invalid_asset_range')

def validate_response(value,request_id=None,version=1):
    if (not isinstance(value,dict) or set(value)!={'schema_version','request_id','ok','data','error'}
            or type(value['schema_version']) is not int or value['schema_version'] not in ((1, 2) if version is None else (version,))
            or not wire_id(value['request_id']) or type(value['ok']) is not bool
            or (request_id is not None and value['request_id']!=request_id)):
        raise JetMaxError('invalid_response')
    if len(canonical(value))>128*1024: raise JetMaxError('response_too_large')
    if value['ok']:
        if value['error'] is not None or not isinstance(value['data'],dict): raise JetMaxError('invalid_response')
    else:
        e=value['error']
        if (value['data'] is not None or not isinstance(e,dict) or set(e)!={'code','message','fields'}
                or not isinstance(e['code'],str) or not isinstance(e['message'],str)
                or not isinstance(e['fields'],list) or not all(isinstance(f,str) for f in e['fields'])):
            raise JetMaxError('invalid_response')
    return value

class RequestJournal:
    """Input fence, not an execution ledger. Write must succeed before any mutation."""
    def __init__(self,path):
        if str(path)!=':memory:': Path(path).parent.mkdir(parents=True,exist_ok=True)
        self.db=sqlite3.connect(str(path))
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('PRAGMA synchronous=FULL')
        self.db.execute('CREATE TABLE IF NOT EXISTS requests(scope TEXT,id TEXT,digest TEXT,response TEXT,PRIMARY KEY(scope,id))')
        self.db.commit()
    def reserve(self,scope,rid,digest):
        row=self.db.execute('SELECT digest,response FROM requests WHERE scope=? AND id=?',(scope,rid)).fetchone()
        if row:
            if row[0]!=digest: raise JetMaxError('id_conflict')
            return False,json.loads(row[1]) if row[1] else None
        with self.db: self.db.execute('INSERT INTO requests VALUES(?,?,?,NULL)',(scope,rid,digest))
        return True,None
    def finish(self,scope,rid,response):
        with self.db: self.db.execute('UPDATE requests SET response=? WHERE scope=? AND id=?',(canonical(response).decode(),scope,rid))
    def close(self): self.db.close()

class JetMaxClient:
    def __init__(self,control,*,peer_id,robot_id,route_ref,journal,enabled=False,
                 heartbeat_sec=5,stale_sec=15,clock=time.monotonic,request_timeout_sec=5):
        if not all(wire_id(x) for x in (peer_id,robot_id,route_ref)): raise JetMaxError('invalid_binding')
        if not 0<heartbeat_sec<stale_sec<=30: raise JetMaxError('invalid_heartbeat_window')
        self.control,self.peer_id,self.robot_id,self.route_ref=control,peer_id,robot_id,route_ref
        self.journal,self.enabled=journal,enabled;self.clock=clock
        self.heartbeat_sec,self.stale_sec=heartbeat_sec,stale_sec
        if type(request_timeout_sec) not in (int, float) or not 0 < request_timeout_sec <= 30:
            raise JetMaxError("invalid_request_timeout")
        self.request_timeout_sec = request_timeout_sec
        self.version = None
        self.session=None;self.catalog=None;self.checked_at=None;self.error='not_probed'
        self._heartbeat=None;self._probe_lock=asyncio.Lock();self._assets={};self.closed=False

    def invalidate(self,reason):
        self.checked_at=None;self.catalog=None;self.error=reason

    def accept_catalog(self,data):
        version = data.get("schema_version")
        if (type(version) is not int or version not in (1, 2)
                or data.get("capability") != f"jetmax.control.v{version}"
                or self.version not in (None, version)):
            raise JetMaxError("unsupported_capability")
        if data.get('binding')!={'robot_id':self.robot_id,'route_ref':self.route_ref,'ex_session':self.session}:
            raise JetMaxError('binding_mismatch')
        if (not wire_id(data.get('catalog_version')) or not wire_id(data.get('prompt_version'))
                or data.get('group') not in ('A','C')): raise JetMaxError('invalid_catalog')
        for key in ('execution_gate','profile_ready'):
            if type(data.get(key)) is not bool: raise JetMaxError('invalid_catalog')
        self.version = version
        self.catalog=data;self.checked_at=self.clock();self.error=None

    def status(self):
        online=self.control.is_running and self.peer_id.encode() in self.control.online_peers()
        fresh=self.checked_at is not None and self.clock()-self.checked_at<self.stale_sec
        data=self.catalog or {}
        return {'enabled':self.enabled,'aeb':True,'control':online,'identity_bound':bool(fresh and self.session),
                'ex_capability':fresh,'catalog':bool(fresh and self.catalog),
                'gate':data.get('execution_gate'),'profile':data.get('profile_ready'),
                'ready':bool(self.enabled and online and fresh and self.catalog),
                'reason':self.error if not fresh else None,'ex_session':self.session,
                'robot_id':self.robot_id,'route_ref':self.route_ref}

    async def refresh(self):
        async with self._probe_lock:
            try:
                target=self.control.resolve_peer(self.peer_id.encode())
                reply=await self.control.channel.request('upper.capabilities.get',{'schema':'aeb.upper_steps.v1'},peer=target,timeout_sec=self.request_timeout_sec)
                caps=reply.payload
                if reply.binary is not None or not isinstance(caps,dict) or caps.get('ok') is False: raise JetMaxError('capabilities_unavailable')
                session=caps.get('ex_session')
                if not wire_id(session): raise JetMaxError('invalid_session')
                if self.session is not None and session!=self.session: raise JetMaxError('session_changed_reload_required')
                self.session=session
                data=await self._wire('jetmax.catalog.get',{},caller_ref='aeb-capability-probe',request_id=uuid.uuid4().hex)
                # Existing upper capabilities contain session only. Do not change
                # that receipt contract: identity is confirmed by the new catalog.
                self.accept_catalog(data)
                return data
            except (JetMaxError,ControlError,ZmqTransportError,OSError) as e:
                self.invalidate(getattr(e,'code','control_unavailable'));raise

    async def start(self):
        self.closed=False
        async def heartbeat():
            while not self.closed:
                try: await self.refresh()
                except (JetMaxError,ControlError,ZmqTransportError,OSError): pass
                await asyncio.sleep(self.heartbeat_sec)
        if self._heartbeat is None: self._heartbeat=asyncio.create_task(heartbeat(),name='aeb-jetmax-heartbeat')

    async def close(self):
        self.closed=True;self.enabled=False;self.invalidate('closed')
        if self._heartbeat:
            self._heartbeat.cancel();await asyncio.gather(self._heartbeat,return_exceptions=True);self._heartbeat=None
        for task in list(self._assets): task.cancel()
        if self._assets: await asyncio.gather(*list(self._assets),return_exceptions=True)

    async def _wire(self,method,body,*,caller_ref,request_id,probe_version=None):
        probe = method == "jetmax.catalog.get" and self.version is None
        version = self.version or probe_version or 2
        validate_request(method,body,version)
        if not wire_id(caller_ref) or not wire_id(request_id) or not self.session: raise JetMaxError('invalid_identity')
        payload={'schema_version':version,'request_id':request_id,'ex_session':self.session,'caller_ref':caller_ref,**body}
        if len(canonical(payload))>128*1024: raise JetMaxError('payload_too_large')
        target=self.control.resolve_peer(self.peer_id.encode())
        try:
            reply=await self.control.channel.request(method,payload,peer=target,timeout_sec=self.request_timeout_sec,
                business_rejection_validator=lambda p: validate_response(p,request_id,None if probe else version))
        except ZmqRemoteError as exc:
            if 'unknown method' in str(exc) or 'unsupported_method' in str(exc):
                raise JetMaxError('unsupported_method') from exc
            raise
        if reply.binary is not None: raise JetMaxError('unexpected_binary')
        response=validate_response(reply.payload,request_id,None if probe else version)
        if (probe and version == 2 and not response["ok"] and response["schema_version"] == 1
                and response["error"]["code"] in {"unsupported_version", "invalid_fields_or_contract_version", "invalid_version"}):
            return await self._wire(method, body, caller_ref=caller_ref, request_id=uuid.uuid4().hex, probe_version=1)
        if not response['ok']: raise JetMaxError(response['error']['code'],response['error']['fields'])
        data=response['data']
        if method=='jetmax.catalog.get':
            if data.get("schema_version") != response["schema_version"]:
                raise JetMaxError("catalog_version_conflict")
            try: self.accept_catalog(data)
            except JetMaxError as exc:
                self.invalidate(exc.code)
                raise
        if method=='jetmax.execution.submit' and (
                not wire_id(data.get('execution_ref')) or data.get('group') not in ('A','C') or
                not isinstance(data.get('state'),str) or type(data.get('idempotent_replay')) is not bool):
            raise JetMaxError('invalid_submit_response')
        return response['data']

    async def call(self,method,body,*,caller_ref,request_id=None,model_ready=True):
        if self.version is None and method in ("jetmax.execution.get", "jetmax.execution.assess"):
            await self.refresh()
        validate_request(method,body,self.version or 1)
        request_id=request_id or uuid.uuid4().hex
        if not wire_id(request_id) or not wire_id(caller_ref): raise JetMaxError('invalid_identity')
        if self.closed: raise JetMaxError('client_closed')
        if method.endswith('.cancel'):
            for task,execution in list(self._assets.items()):
                if execution==body['execution_ref']: task.cancel()
        if not self.status()['ready']: await self.refresh()
        validate_request(method, body, self.version)
        if method.endswith('.submit'):
            if not self.enabled or not model_ready: raise JetMaxError('execution_unavailable')
            if self.catalog['group']=='C' and len(body['steps'])!=1: raise JetMaxError('c_group_single_step')
            if self.catalog.get('execution_gate') is not True or self.catalog.get('profile_ready') is not True: raise JetMaxError('gate_or_profile_blocked')
            if (body['catalog_version']!=self.catalog['catalog_version'] or body['prompt_version']!=self.catalog['prompt_version']): raise JetMaxError('version_mismatch')
        if method.endswith('.assess') and self.catalog['group']!='C': raise JetMaxError('a_group_assessment_forbidden')
        mutation="feedback_step_ref" in body or method.rsplit('.',1)[-1] in ('submit','assess','cancel','help_reply')
        scope=hashlib.sha256(canonical([self.peer_id,self.robot_id,self.route_ref,caller_ref])).hexdigest()
        if mutation:
            digest=hashlib.sha256(canonical([method,body])).hexdigest()
            fresh,saved=self.journal.reserve(scope,request_id,digest)
            if not fresh:
                return saved if saved is not None else {'state':'delivery_unknown','request_id':request_id,
                    'execution_ref':body.get('execution_ref'),'query_only':True,
                    'request_reconciliation_required':body.get('execution_ref') is None}
        try:
            result=await self._wire(method,body,caller_ref=caller_ref,request_id=request_id)
        except (ZmqTransportError,OSError,ControlError) as e:
            self.invalidate('control_unavailable')
            if mutation: return {'state':'delivery_unknown','request_id':request_id,'execution_ref':body.get('execution_ref'),
                                 'query_only':True,'request_reconciliation_required':body.get('execution_ref') is None}
            raise JetMaxError('control_unavailable') from e
        if mutation: self.journal.finish(scope,request_id,result)
        return result

    async def read_asset(self,execution_ref,bundle_id=None,asset_sha256=None,*,caller_ref,max_total=8*1024*1024,
                         step_ref=None,viewpoint_id=None):
        if self.version is None:
            await self.refresh()
        identity = ({"step_ref": step_ref, "viewpoint_id": viewpoint_id} if self.version == 2
                    else {"bundle_id": bundle_id})
        task=asyncio.current_task();self._assets[task]=execution_ref
        content=bytearray();total=None;mime=None
        try:
            while total is None or len(content)<total:
                result=await self.call('jetmax.execution.get',{'execution_ref':execution_ref,'asset_request':{
                    **identity,'asset_sha256':asset_sha256,'offset':len(content),'max_bytes':49152}},caller_ref=caller_ref)
                a=result.get('asset_chunk',{})
                if (any(a.get(k) != v for k,v in identity.items()) or a.get('asset_sha256')!=asset_sha256 or
                    type(a.get('offset')) is not int or a['offset']!=len(content) or type(a.get('total_bytes')) is not int or
                    not 0<a['total_bytes']<=max_total or a.get('mime_type') not in ('image/jpeg','image/png') or type(a.get('eof')) is not bool):
                    raise JetMaxError('asset_metadata_conflict')
                if total is not None and (total!=a['total_bytes'] or mime!=a['mime_type']): raise JetMaxError('asset_content_conflict')
                total,mime=a['total_bytes'],a['mime_type']
                try: chunk=base64.b64decode(a['bytes_base64'],validate=True)
                except (ValueError,KeyError,TypeError) as e: raise JetMaxError('invalid_asset_chunk') from e
                if not 0<len(chunk)<=49152 or len(content)+len(chunk)>total: raise JetMaxError('invalid_asset_chunk')
                content.extend(chunk)
                if a['eof']!=(len(content)==total): raise JetMaxError('asset_eof_conflict')
                await asyncio.sleep(0)
            if hashlib.sha256(content).hexdigest()!=asset_sha256: raise JetMaxError('asset_hash_mismatch')
            return 'data:'+mime+';base64,'+base64.b64encode(content).decode()
        finally: self._assets.pop(task,None)

    async def catalog_get(self,**identity): return await self.call('jetmax.catalog.get',{},**identity)
    async def skill_get(self,skill_ref,catalog_version,**identity): return await self.call('jetmax.skill.get',{'skill_ref':skill_ref,'catalog_version':catalog_version},**identity)
    async def submit(self,steps,catalog_version,prompt_version,**identity): return await self.call('jetmax.execution.submit',{'steps':steps,'catalog_version':catalog_version,'prompt_version':prompt_version},**identity)
    async def get(self, execution_ref, *, refresh_observation=None, search_step_ref=None,
                  feedback_step_ref=None, **identity):
        body = {"execution_ref": execution_ref}
        for key, value in (("refresh_observation", refresh_observation), ("search_step_ref", search_step_ref),
                           ("feedback_step_ref", feedback_step_ref)):
            if value is not None:
                body[key] = value
        return await self.call("jetmax.execution.get", body, **identity)
    async def assess(self,body,**identity): return await self.call('jetmax.execution.assess',body,**identity)
    async def cancel(self,execution_ref,reason,**identity): return await self.call('jetmax.execution.cancel',{'execution_ref':execution_ref,'reason':reason},**identity)
    async def help_reply(self,execution_ref,help_ref,reply_text,**identity): return await self.call('jetmax.execution.help_reply',{'execution_ref':execution_ref,'help_ref':help_ref,'reply_text':reply_text},**identity)


async def operator_command(client, text, *, platform, conversation, sender, message_id):
    """Only called from the authenticated admin command. No free-text takeover."""
    if not client or not client.enabled or client.closed:
        return "JetMax 专用通道未启用。"
    if not all(isinstance(x, str) and x.strip() for x in (platform, conversation, sender)):
        return "无法核实操作者身份。"
    caller = hashlib.sha256(canonical([platform, conversation, sender])).hexdigest()
    fields = text.strip().split(maxsplit=1)
    op = fields[0] if fields else "status"
    arg = fields[1] if len(fields) > 1 else ""
    if op == "status" and not arg:
        catalog = await client.refresh()
        permitted = [row["action_id"] for row in catalog.get("actions", [])
                     if row.get("readiness", {}).get("permitted") is True]
        return f"JetMax v{client.version} · {client.robot_id} · 当前允许的动作 " + ("、".join(permitted) or "无")
    if op not in {"submit", "get", "cancel"} or not arg:
        return "用法 /jetmax status、/jetmax submit 单步指令、/jetmax get 执行编号、/jetmax cancel 执行编号"
    if op == "get":
        result = await client.get(arg, caller_ref=caller)
    else:
        if not isinstance(message_id, str) or not message_id.strip():
            return "消息缺少唯一编号，未发送。"
        rid = hashlib.sha256(canonical([caller, message_id])).hexdigest()
        if op == "cancel":
            result = await client.cancel(arg, "operator_cancel", caller_ref=caller, request_id=rid)
        else:
            catalog = await client.refresh()
            result = await client.submit([{"text": arg}], catalog["catalog_version"], catalog["prompt_version"],
                                         caller_ref=caller, request_id=rid)
    if result.get("state") == "delivery_unknown":
        return f"回执不明，请在 EX 核对请求 {result['request_id']}。不要重新提交动作。"
    ref = result.get("execution_ref", arg if op != "submit" else "")
    if result.get("cancel_requested"):
        return f"{ref} 已请求取消。请核对驱动停止回执。"
    state = result.get("state", "unknown")
    physical = (result.get("physical") or {}).get("status", "待确认")
    return f"{ref} · 执行状态 {state} · 驱动回执 {physical}"
