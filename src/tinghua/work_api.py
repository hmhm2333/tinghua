"""Version 2 CLI exchange. Hosts supply authority, clients supply proposed data."""
from copy import deepcopy
from hashlib import sha256
from .model import Conflict, name
from .work import Work
from .sheet import Drawing
from .agent import _view
from . import store

PROTOCOL = 'tinghua/2'


def edit(actions, edits):
    """Ordered whole-action inserts, patches and removals, including nonadjacent slots."""
    if not isinstance(edits,list) or not edits:
        raise ValueError("expected nonempty edits")
    ids = [a['id'] for a in actions]
    by_id = {a['id']:a for a in actions}
    for item in edits:
        if not isinstance(item,dict):
            raise ValueError('expected an edit object')
        a = deepcopy(item)
        key = name(a.get('id'))
        op = a.pop('op','edit')
        if op == 'add':
            if key in by_id:
                raise ValueError('duplicate action')
            slots = a.keys() & {'before','after','top'}
            if len(slots)!=1:
                raise ValueError('specify one insertion point')
            slot = slots.pop()
            anchor = a.pop(slot)
            if slot=='top':
                if anchor is not True:
                    raise ValueError('expected top=true')
                ids.append(key)
            else:
                ids.insert(ids.index(anchor)+(slot=='after'),key)
            a.setdefault('kind','paint')
            by_id[key] = a
        elif op=='delete' and key in by_id and len(a)==1:
            del by_id[key]
            ids.remove(key)
        elif op=='edit' and key in by_id and len(a)>1:
            by_id[key] = {**by_id[key],**a}
        else:
            raise ValueError('invalid edit or missing target')
    return [by_id[k] for k in ids]


def schema():
    return dict(protocol=PROTOCOL, operations=['index','actions','view','observe','preview','accept'],
                proposal=('current plus actions (full list) or edits (list of objects with id and op, '
                          'default edit). Use {"op":"delete","id":"arc"} to remove a stroke. '
                          'Use op=add with a complete action and exactly one of top=true, before or after.'),
                fields=['tick','intent','protect','once','update','release'],
                accept='repeat proposal with confirm, optional operation id and host --allow-accept',
                controls='host --controls for guard changes, --only ID for source scope')


def call(path,request,*,allow_accept=False,controls=False,only=None,output=None):
    if not isinstance(request,dict):
        raise ValueError('expected JSON object')
    q = dict(request)
    op = q.pop('op',None)
    if op not in schema()['operations']:
        raise ValueError('unknown work operation')
    if op=='accept' and not allow_accept:
        raise PermissionError('accept requires --allow-accept')
    w = Work.open(path)
    state = w.state
    def summary():
        return dict(protocol=PROTOCOL,current=w.current,snapshot=w.snapshot,
                    canvas=w.canvas_info(),recipe=w.recipe,info=w.info,
                    tick=state['tick'],count=len(state['actions']),guards=state['guards'],
                    intent=state['intent'])
    if op=='index' and not q:
        return summary()
    if op=='actions' and q.keys() <= {'start','count','snapshot'}:
        start,count = q.get('start',0),q.get('count',100)
        if type(start) is not int or type(count) is not int or start<0 or not 1<=count<=4096:
            raise ValueError('invalid range')
        snap=q.get('snapshot',w.snapshot)
        source=w.at(snap)
        result=summary()
        result.update(source=snap,count=len(source['actions']),tick=source['tick'],
                      guards=source['guards'],intent=source['intent'],
                      actions=source['actions'][start:start+count])
        if snap!=w.snapshot:
            result.pop('info')
        return result
    if op=='observe' and q.keys() <= {'box', 'points', 'limit'}:
        from .observe import observe
        return dict(protocol=PROTOCOL, **observe(w, output=output, **q))
    if op=='view' and q.keys() <= {'box'}:
        return dict(**summary(),view=_view(w,q.get('box'),output is None,output))
    if op not in ('preview','accept'):
        raise ValueError('unknown request fields')
    confirm = q.pop('confirm',None)
    operation = q.pop('operation',None)
    current = q.pop('current',None)
    box = q.pop('box',None)
    if q.keys() - {'actions','edits','tick','intent','protect','once','update','release'}:
        raise ValueError('unsupported field')
    if not controls and q.keys() & {'protect','once','update','release'}:
        raise PermissionError('host did not grant protection changes')
    digest = sha256(store.encode([request,only,controls])).hexdigest()
    if op=='accept' and operation is not None:
        previous = w.accepted(operation,digest)
        if previous is not None:
            return dict(**summary(),accepted=previous,repeated=True)
    if current!=w.current:
        raise Conflict('stale proposal')
    if 'edits' in q:
        if 'actions' in q:
            raise ValueError('specify actions or edits')
        q['actions'] = edit(w.actions,q.pop('edits'))
    if 'actions' not in q:
        q['actions']=state['actions']
    if type(q['actions']) is not list:
        raise ValueError('expected action array')
    if 'protect' in q and not isinstance(q['protect'],dict):
        raise ValueError('expected guard object')
    for k in ('once','update','release'):
        if k in q and not isinstance(q[k],list):
            raise ValueError('expected guard names')
    draft=w.preview(allowed=only,**q)
    if op=='accept':
        if confirm!=draft.confirm:
            raise Conflict('proposal differs from preview')
        n=w.accept(draft,operation=operation,request_digest=digest)
        state=w.state
        return dict(**summary(),accepted=n)
    return dict(**summary(),confirm=draft.confirm,conflicts=draft.conflicts,
                changed=draft.payload!=store.encode(state),image_changed=draft.rgb!=w.rgb,
                proposed=dict(tick=draft.state['tick'],guards=draft.state['guards'],info=draft.info),
                view=_view(Drawing((),draft.rgb,w.canvas),box,output is None,output))
