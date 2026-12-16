"""Deterministic conversion of Req2Inst structured diagram JSON to swimlane PlantUML flowcharts.

Run with Python 3.10+, Pillow, and numpy. Pass `--no-render` to generate and
verify all 1,500 `.puml` sources without requiring Java/PlantUML, or provide
`--java` and `--plantuml-jar` (PlantUML 1.2024.3, Java 17) to render PNGs.
"""
import argparse, ast, csv, json, re, shutil, subprocess, hashlib, statistics, itertools, zipfile
from pathlib import Path
from collections import Counter, defaultdict
from PIL import Image
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT = REPO_ROOT / "outputs" / "flowchart_conversion"
JAVA = Path(shutil.which("java") or "java")
JAR = REPO_ROOT / "plantuml.jar"
SOURCE = Path(__file__).resolve().parent / "generate_plantuml_usecases.py"
DATASET_ZIP = REPO_ROOT / "datasets" / "flowcharts" / "flowchart_dataset.zip"
SPLITS_CSV = REPO_ROOT / "datasets" / "splits.csv"
INPUTS_DIR = None
AUX = "System (Auxiliary)"

DOMAIN_ACTOR_ORDER = {
    'ecommerce': (
        'Guest', 'Customer', 'Buyer', 'Seller',
        'Inventory System', 'Payment Gateway', 'Warehouse Staff', 'Shipping Service',
        'Support Agent', 'Marketing Manager', 'Admin',
    ),
    'authentication': (
        'Guest', 'User', 'OAuth Provider', 'Email Service',
        'SMS Gateway', 'Token Service', 'Admin', 'System Administrator',
        'Security Manager', 'Audit System',
    ),
    'content_management': (
        'Author', 'Content Creator', 'Editor', 'Media Manager',
        'SEO Specialist', 'Reviewer', 'Moderator', 'Publisher',
        'Reader', 'Workflow Manager', 'Admin',
    ),
    'social_interaction': (
        'User', 'Friend', 'Follower', 'Content Creator',
        'Influencer', 'Advertiser', 'Notification Service', 'Recommendation Engine',
        'Group Admin', 'Moderator', 'Analytics System',
    ),
    'customer_service': (
        'Customer', 'Chatbot', 'Support Agent', 'Knowledge Base',
        'Ticketing System', 'Technical Support', 'Escalation Handler', 'Supervisor',
        'Manager', 'QA Team',
    ),
    'data_analysis': (
        'Data Engineer', 'Analyst', 'Data Scientist', 'BI Specialist',
        'Dashboard Creator', 'User', 'Report Viewer', 'Stakeholder',
        'Manager', 'Admin',
    ),
    'permission_management': (
        'User', 'Resource Owner', 'Manager', 'Role Manager',
        'Access Controller', 'Admin', 'System Administrator', 'Security Officer',
        'Compliance Officer', 'Auditor',
    ),
    'notification_system': (
        'User', 'System', 'Service', 'Template Engine',
        'Scheduler', 'Email Gateway', 'SMS Gateway', 'Push Server',
        'Admin', 'Analytics Service',
    ),
    'file_management': (
        'User', 'Collaborator', 'Viewer', 'Storage Service',
        'Sync Service', 'Search Engine', 'Virus Scanner', 'Media Processor',
        'Backup Service', 'Admin',
    ),
    'booking_system': (
        'Guest', 'Customer', 'Service Provider', 'Resource Manager',
        'Calendar Service', 'Scheduler', 'Payment Gateway', 'Notification Service',
        'Admin', 'Analytics Service',
    ),
}

DOMAIN_UC_ORDER = {
    'ecommerce': (
        'Manage Categories', 'Bulk Import', 'Update Product Info', 'Manage Inventory',
        'Update Stock', 'Set Pricing', 'Create Promotion', 'Browse Products',
        'Search Items', 'Filter Results', 'View Details', 'Compare Products',
        'Add to Wishlist', 'Share Wishlist', 'Shopping Cart', 'Add to Cart',
        'Update Quantity', 'Save for Later', 'Remove from Cart', 'Checkout',
        'Apply Coupon', 'Calculate Tax', 'Payment Processing', 'Make Payment',
        'Confirm Order', 'Generate Invoice', 'Send Notification', 'Track Order',
        'Cancel Order', 'Return Item', 'Report Issue', 'Handle Dispute',
        'Process Refund', 'Rate Product', 'Write Review', 'Upload Photos',
        'Export Data',
    ),
    'authentication': (
        'Register', 'Send Verification', 'Verify Email', 'Verify Phone',
        'Confirm Account', 'Set Security Questions', 'Login', 'User Login',
        'Social Login', 'Login with OAuth', 'Validate Credentials', 'Two Factor Auth',
        'Send OTP', 'Verify OTP', 'Verify Identity', 'Authorize App',
        'Generate Token', 'Remember Device', 'Link Account', 'Update Profile',
        'Change Email', 'Enable 2FA', 'Disable 2FA', 'Manage Sessions',
        'Refresh Token', 'Track Activity', 'Detect Anomaly', 'Lock Account',
        'Account Recovery', 'Request Reset', 'Update Password', 'Unlock Account',
        'Unlink Account', 'Revoke Token', 'Clear Sessions', 'Logout',
        'Force Logout',
    ),
    'content_management': (
        'Assign Task', 'Set Deadline', 'Create Article', 'Import Content',
        'Manage Draft', 'Upload Media', 'Compress Image', 'Generate Thumbnail',
        'Optimize File', 'Edit Document', 'Collaborate', 'Add Comment',
        'Track Changes', 'Resolve Conflict', 'Save Version', 'Compare Versions',
        'Rollback Changes', 'Restore Version', 'Tag Content', 'Categorize',
        'Set Metadata', 'Add Keywords', 'SEO Optimization', 'Monitor Progress',
        'Send Reminder', 'Submit for Review', 'Review Content', 'Approve',
        'Reject', 'Schedule Publication', 'Publish', 'Auto-Publish',
        'Flag Inappropriate', 'Unpublish', 'Export Content', 'Bulk Operations',
        'Archive', 'Remove Content', 'Delete Content',
    ),
    'social_interaction': (
        'Customize Privacy', 'Send Request', 'Accept Request', 'Decline Request',
        'Follow User', 'Filter Feed', 'Create Group', 'Set Rules',
        'Invite Member', 'Join Group', 'Create Post', 'Edit Post',
        'Tag User', 'Mention', 'Check-in Location', 'Post in Group',
        'Share Post', 'Repost', 'Like Post', 'React',
        'Bookmark', 'Comment', 'Reply', 'Report Comment',
        'Create Story', 'View Story', 'React to Story',
        'Delete Comment', 'Unlike', 'Hide Post', 'Delete Post',
        'Encrypt Message', 'Send Message', 'Receive Message', 'Delete Chat',
        'Go Live',
        'Stream Video', 'Watch Stream', 'Send Gift', 'Moderate Group',
        'Leave Group', 'Unfollow User', 'Report User', 'Block User',
        'Unblock User', 'Mute Notifications',
    ),
    'customer_service': (
        'Search Articles', 'View Solution', 'Rate Helpfulness', 'Create Ticket',
        'Assign Category', 'Set Priority', 'Add Tags', 'Assign Ticket',
        'Chat with Agent', 'Send Message', 'Upload Attachment', 'Request Callback',
        'Schedule Appointment', 'Make Call', 'Route Call', 'Record Call',
        'End Call', 'Update Status', 'Merge Tickets', 'Transfer Ticket',
        'Escalate Issue', 'Track History', 'View Conversation', 'Export Chat',
        'Issue Resolution', 'Close Ticket', 'Send Follow-up', 'Rate Service',
        'Submit Feedback', 'Provide Suggestions', 'Monitor Performance', 'Analyze Metrics',
        'Generate Report',
    ),
    'data_analysis': (
        'Create Dataset', 'Import Data', 'Validate Data', 'Clean Data',
        'Join Tables', 'Transform Data', 'Manage Access', 'Grant Permissions',
        'Select Data', 'Apply Filters', 'Optimize Query', 'Run Query',
        'Save Query', 'Schedule Query', 'Select Metrics', 'Analyze Trends',
        'Detect Anomalies', 'Predict Outcomes', 'Create Chart', 'Embed Chart',
        'Share Visualization', 'Customize Widgets', 'View Dashboard', 'Refresh Data',
        'Share Dashboard', 'Set Alerts', 'Configure Threshold', 'Receive Notification',
        'Generate Report', 'Choose Format', 'Schedule Export', 'Export Report',
        'Export Data', 'Batch Export', 'Audit Usage', 'Archive Data',
    ),
    'permission_management': (
        'Create User', 'Update User Info', 'Create Group', 'Add Member',
        'Create Role', 'Edit Role', 'Assign Role', 'Set Policy',
        'Update Policy', 'Enforce Policy', 'Access Request', 'Request Access',
        'Approve Request', 'Deny Request', 'Grant Permission', 'Assign Resource',
        'Share Resource', 'Delegate Authority', 'Inherit Permissions', 'Override Rule',
        'Set Expiry', 'Check Access', 'Encrypt Data', 'Decrypt Data',
        'Mask Sensitive Info', 'Renew Access', 'Monitor Activity', 'Detect Violation',
        'Alert Admin', 'Revoke Permission', 'Auto-Revoke', 'Remove Resource',
        'Remove Member', 'Deactivate User', 'Delete Role', 'View Audit Log',
        'Export Log', 'Generate Report',
    ),
    'notification_system': (
        'Configure Preferences', 'Enable Channel', 'Manage Subscriptions', 'Subscribe Topic',
        'Set Frequency', 'Configure Quiet Hours', 'Create Template', 'Edit Template',
        'Personalize Message', 'Add Attachment', 'Generate Preview', 'Test Notification',
        'A/B Test', 'Activate Template', 'Apply Rules', 'Whitelist',
        'Filter Spam', 'Trigger Alert', 'Escalate Priority', 'Schedule Notification',
        'Reschedule', 'Batch Send', 'Send Email', 'Send SMS',
        'Send Push', 'Send In-App', 'Send Reminder', 'Delivery Tracking',
        'Track Delivery', 'Check Status', 'Retry Failed', 'Cancel Schedule',
        'Unsubscribe', 'Block Sender', 'Disable Channel', 'View History',
        'Export Logs', 'Analytics', 'Analyze Performance',
    ),
    'file_management': (
        'Create Folder', 'Rename Folder', 'Move Folder', 'Upload File',
        'Auto-Upload', 'Security Scan', 'Scan Virus', 'Quarantine File',
        'Clean File', 'Process Media', 'Generate Thumbnail', 'Extract Text',
        'Tag File', 'Search Files', 'Filter Results', 'Sort Files',
        'View Metadata', 'Preview File', 'Version Control', 'Edit Online',
        'Comment', 'Track Changes', 'Compare Versions', 'Restore Version',
        'Compress File', 'Extract Archive', 'Convert Format', 'Set Permissions',
        'Set Expiry', 'Get Link', 'Share File', 'Download File',
        'Selective Sync', 'Sync Files', 'Schedule Backup', 'Backup Data',
        'Restore Backup', 'Revoke Access', 'Archive Old Files', 'Delete File',
        'Restore File', 'Delete Folder', 'Free Space', 'View Activity',
        'Export Report',
    ),
    'booking_system': (
        'Create Service', 'Update Service', 'Set Pricing', 'Add Rules',
        'Manage Slots', 'Set Capacity', 'Block Dates', 'Open Slots',
        'Search Availability', 'View Calendar', 'Select Time', 'Check Slot',
        'Waitlist Add', 'Waitlist Notify', 'Make Booking', 'Auto-Book',
        'Group Booking', 'Multi-Day Reservation', 'Recurring Booking', 'Apply Discount',
        'Process Payment', 'Confirm Booking', 'Send Notification', 'Receive Confirmation',
        'View Bookings', 'Filter List', 'Reschedule', 'Send Reminder',
        'Automated Reminder', 'Update Status', 'Late Arrival', 'Check-in/out',
        'Check-in', 'Check-out', 'No-show', 'Cancel Booking',
        'Refund Payment', 'Follow-up Email', 'Rate Service', 'Leave Review',
        'Respond to Review', 'Track Occupancy', 'Forecast Demand', 'Optimize Schedule',
        'Generate Report', 'Export Data',
    ),
}


STYLE = """skinparam dpi 140
skinparam shadowing false
skinparam backgroundColor white
skinparam ActivityBackgroundColor #F2F4F7
skinparam ActivityBorderColor #536477
skinparam ActivityDiamondBackgroundColor #FFF3C4
skinparam ActivityDiamondBorderColor #947321
skinparam SwimlaneBorderColor #64748B
skinparam SwimlaneBorderThickness 1
skinparam SwimlaneTitleBackgroundColor #E2E8F0
skinparam ArrowColor #475569"""
def esc(s):
    return ''.join(ch if ch.isalnum() or ch in ' -(),./&' else f'<U+{ord(ch):04X}>'
                   for ch in s.replace('\r',' ').replace('\n',' '))

def name(x):
    return x['name'] if isinstance(x,dict) else x

def read_rows():
    tree = ast.parse(SOURCE.read_text('utf-8-sig'))
    pools = {n.name[5:-5]:ast.literal_eval(n.body[-1].value) for n in ast.walk(tree)
             if isinstance(n,ast.FunctionDef) and re.fullmatch('_get_.*_pool',n.name)}
    assert len(pools)==10 and pools.keys()==DOMAIN_ACTOR_ORDER.keys()==DOMAIN_UC_ORDER.keys()
    extras = {}
    for d,v in pools.items():
        a,u = DOMAIN_ACTOR_ORDER[d],DOMAIN_UC_ORDER[d]
        assert len(set(a))==len(a) and len(set(u))==len(u)
        assert set(a)==set(v['actors']) and set(v['usecases'])<=set(u)
        extras[d]=sorted(set(u)-set(v['usecases']))
    rows=[]
    hashes={}
    if INPUTS_DIR is not None:
        for s in ('train','val','test'):
            raw=(INPUTS_DIR/s/'Inputs.json').read_bytes()
            hashes[s]=hashlib.sha256(raw).hexdigest()
            for r in json.loads(raw):
                if r['domain'] not in ('uml','flowchart'):
                    continue
                stem=r['row_id'].split(':',1)[1]
                d,c,num=stem.rsplit('_',2)
                assert c in ('simple','medium','complex') and num.isdecimal()
                x=json.loads(r['input']) if isinstance(r['input'],str) else r['input']
                a,u=[[name(y) for y in x[k]] for k in ('actors','use_cases')]
                assert len(a)==len(set(a)) and len(u)==len(set(u)) and not set(a)&set(u)
                assert set(a)<=set(DOMAIN_ACTOR_ORDER[d]) and set(u)<=set(DOMAIN_UC_ORDER[d])
                rows.append((s,stem,d,c,x,a,u))
    else:
        with SPLITS_CSV.open(encoding='utf-8-sig',newline='') as sf:
            split_map={r['row_id'].split(':',1)[1]:r['split'] for r in csv.DictReader(sf) if r['domain'] in ('flowchart','uml')}
        hashes['splits_csv']=hashlib.sha256(SPLITS_CSV.read_bytes()).hexdigest()
        hashes['dataset_zip']=hashlib.sha256(DATASET_ZIP.read_bytes()).hexdigest()
        by_split={'train':[],'val':[],'test':[]}
        with zipfile.ZipFile(DATASET_ZIP) as zf:
            csv_name=next(n for n in zf.namelist() if n.endswith('.csv'))
            with zf.open(csv_name) as cf:
                for rec in csv.DictReader(line.decode('utf-8-sig') for line in cf):
                    stem=rec['Header'].strip()
                    s=split_map[stem]
                    d,c,num=stem.rsplit('_',2)
                    assert c in ('simple','medium','complex') and num.isdecimal()
                    x=json.loads(rec['Description'])
                    a,u=[[name(y) for y in x[k]] for k in ('actors','use_cases')]
                    assert len(a)==len(set(a)) and len(u)==len(set(u)) and not set(a)&set(u)
                    assert set(a)<=set(DOMAIN_ACTOR_ORDER[d]) and set(u)<=set(DOMAIN_UC_ORDER[d])
                    by_split[s].append((s,stem,d,c,x,a,u))
        for s in ('train','val','test'):
            by_split[s].sort(key=lambda item: item[1])
            rows.extend(by_split[s])
    assert len(rows)==len({r[1].casefold() for r in rows})==1500
    return rows,dict(input_sha256=hashes,actor_pool={d:len(v['actors']) for d,v in pools.items()},
        actor_total=sum(len(v['actors']) for v in pools.values()),expected_in_request=104,
        use_case_pool=sum(len(v['usecases']) for v in pools.values()),extras=extras,
        uc_total=sum(map(len,DOMAIN_UC_ORDER.values())),unmapped_actors=0,unmapped_use_cases=0)

def convert(row):
    split,stem,d,c,x,a,u=row
    actors=sorted(a,key=DOMAIN_ACTOR_ORDER[d].index)
    rank=DOMAIN_UC_ORDER[d].index
    cases=sorted(u,key=rank)
    links=defaultdict(set)
    children=defaultdict(list)
    parents=defaultdict(list)
    edges=[]
    seen={}
    for i,r in enumerate(x['relationships']):
        k,b,t=r['type'],r['from'],r['to']
        e=dict(id=i,type=k,**{'from':b,'to':t})
        edges.append(e)
        if b not in a+u or t not in a+u:
            e['status']='missing_endpoint'
        elif (k,b,t) in seen:
            e.update(status='duplicate',duplicate_of=seen[k,b,t])
        elif k=='association' and b in a and t in u:
            links[t].add(b)
            e['status']='association'
        elif k in ('include','extend') and b in u and t in u:
            p,y=(b,t) if k=='include' else (t,b)
            children[p].append((y,k,i))
            parents[y].append(p)
            e.update(parent=p,child=y)
        else:
            e['status']='invalid_endpoint_type'
        seen.setdefault((k,b,t),i)
    owners={y:sorted(links[y],key=actors.index) for y in cases}
    owner={y:v[0] if v else None for y,v in owners.items()}
    title=name(x['system_boundary'])
    lines=['@startuml',STYLE,f'title {esc(title)} ({stem})']
    active_lane=None
    lanes=[]
    placed={}
    expanded_children=set()
    visited_stack=[]
    events=[]
    cycles=[]
    def switch(l):
        nonlocal active_lane
        if l!=active_lane:
            lines.append('|'+esc(l)+'|')
            lanes.append(dict(actor=l,trunk=[],steps=[]))
            active_lane=l
    def emit(y,edge=None):
        lane=lanes[-1]
        label=esc(y)
        reason=None
        suffix=''
        if edge is not None:
            e=edges[edge]
            optional=e['type']=='extend'
            suffix=' <<optional>>' if optional else ' <<required>>'
            if optional:
                lines.append(f'if ({label} needed?) then (yes)')
            if y in visited_stack:
                reason='cycle'
                cycles.append(dict(edge=edge,path=visited_stack[visited_stack.index(y):]+[y]))
            elif y in placed:
                reason='already_placed'
            elif owner[y] and owner[y]!=active_lane:
                reason='forward_other_lane'
            elif owner[y] and (delayed.get(y)!=visited_stack[-1] or any(
                    owner.get(z)==active_lane and z not in placed for z in REVERSALS.get(y,[]))):
                reason='preserve_trunk'
            e.update(status='reference' if reason else 'expanded',lane=active_lane,reason=reason)
        events.append(dict(name=y,lane=active_lane,edge=edge,reference=reason))
        if reason:
            lines.append(':'+label+' (ref)'+suffix+';')
        else:
            assert y not in placed and y not in expanded_children
            placed[y]=active_lane
            lane['steps'].append(y)
            if edge is None:
                lane['trunk'].append(y)
            if len(owners[y])>1:
                label+=r'\n(co-actors: '+', '.join(map(esc,owners[y][1:]))+')'
            lines.append(':'+label+suffix+';')
            visited_stack.append(y)
            expanded_children.add(y)
            for child,k,i in sorted(children[y],key=lambda z:(z[1],rank(z[0]))):
                emit(child,i)
            visited_stack.pop()
        if edge is not None and optional:
            lines.extend(['else (no)','endif'])
    delayed={}
    for l in actors:
        switch(l)
        if len(lanes)==1:
            lines.append('start')
        own=[y for y in cases if owner[y]==l]
        if not own:
            info='Co-actor only' if any(l in v for v in owners.values()) else 'No linked use case'
            lanes[-1]['annotation']=info
            lines.append('#E8EFF7:'+info+';')
        for y in own:
            for p in sorted(parents[y],key=rank):
                if (rank(p)<rank(y) and p not in delayed and owner[p]==l
                    and not any(z in own and rank(p)<rank(z) for z in REVERSALS.get(y,[]))):
                    delayed[y]=p
                    break
        for fallback in (False,True):
            for y in own:
                if y not in placed and (fallback or y not in delayed):
                    emit(y)
    isolated=[y for y in cases if y not in placed]
    if isolated:
        assert not any(owner[y] for y in isolated)
        switch(AUX)
        lines.append('if (Perform auxiliary system operations?) then (yes)')
        for y in isolated:
            if y not in placed:
                emit(y)
        lines.extend(['else (no)','endif'])
    lines.extend(['stop','@enduml'])
    assert expanded_children==set(cases) and all('status' in e for e in edges)
    return dict(row_id='uml:'+stem,split=split,domain=d,complexity=c,system_boundary=title,
        actors=actors,use_cases=cases,associations=owners,lanes=lanes,events=events,
        relationships=edges,cycle_breaks=cycles,auxiliary_cases=isolated,delayed=delayed,
        coverage=len(placed)/len(cases),puml=f'puml/{stem}.puml',png=f'png/{stem}.png'),'\n'.join(lines)+'\n'

def render(records):
    batches=[]
    for i in range(0,len(records),150):
        group=records[i:i+150]
        cmd=[str(JAVA),'-XX:ActiveProcessorCount=4','-Xmx1536m','-Djava.awt.headless=true',
             '-DPLANTUML_LIMIT_SIZE=12000','-jar',str(JAR),'-charset','UTF-8','-tpng',
             '-Sdpi=140','-o',str(OUT/'png'),'-nbthread','auto']
        result=subprocess.run(cmd+[Path(r['puml']).name for r in group],cwd=OUT/'puml',
                              capture_output=True,text=True,errors='replace')
        batches.append(dict(offset=i,count=len(group),returncode=result.returncode,stderr=result.stderr))
        print(i+len(group),result.returncode,result.stderr[:300],flush=True)
        result.check_returncode()
    return batches



# These lexical screens flag candidates, not business-rule violations.
EARLY = r'^(?:Register|Login|User Login|Social Login|Update Password|Create|Add to Cart|Checkout|Make Payment|Payment Processing|Process Payment|Make Booking|Confirm Booking|Check-in|Upload File|Grant Permission|Assign Role|Send Message|Make Call|Publish|Subscribe Topic|Schedule Notification|Enable Channel|Follow User|Join Group|Link Account|Generate Token|Share File|Comment|Import Data|Save Version|Approve Request|Request Access|Set Policy|Add Member|Backup Data)(?: |$)'
LATE = r'^(?:Logout|Force Logout|Clear Sessions|Revoke|Auto-Revoke|Delete|Cancel|Refund|Process Refund|Return Item|Check-out|Close|End Call|Unpublish|Archive|Remove|Deactivate|Unsubscribe|Disable Channel|Unfollow|Leave Group|Unlink Account|Free Space|Deny Request)(?: |$)'
def phase(b,t):
    if re.search(EARLY,b) and re.search(LATE,t):
        return 'early_to_terminal'
    if re.search(LATE,b) and re.search(EARLY,t):
        return 'terminal_to_early'

def all_cycles(arcs):
    graph=defaultdict(set)
    for b,t in arcs:
        graph[b].add(t)
    def walk(path):
        for nxt in sorted(graph.get(path[-1],())):
            if nxt==path[0]:
                yield path+[nxt]
            elif nxt>path[0] and nxt not in path:
                yield from walk(path+[nxt])
    return [cycle for root in sorted(graph) for cycle in walk([root])]

def inspect_input(rows):
    result=defaultdict(list)
    kinds=Counter()
    for s,stem,d,c,x,a,u in rows:
        def log(key,**details):
            result[key].append(dict(row_id='uml:'+stem,**details))
        seen={}
        pairs=defaultdict(list)
        raw=[]
        oriented=[]
        for i,r in enumerate(x['relationships']):
            k,b,t=r['type'],r['from'],r['to']
            kinds[k]+=1
            item=dict(edge=i,type=k,source=b,target=t)
            if (k,b,t) in seen:
                log('duplicate',first=seen[k,b,t],**item)
            seen.setdefault((k,b,t),i)
            missing=[v for v in (b,t) if v not in a+u]
            if missing:
                log('missing_endpoint',missing=missing,boundary=name(x['system_boundary']),
                    normalized_match=[z for z in a+u for v in missing if ' '.join(z.lower().split())==' '.join(v.lower().split())],**item)
            elif k=='association' and b in a and t in u:
                continue
            elif k in ('extend','include') and b in u and t in u:
                raw.append((b,t))
                p,y=(t,b) if k=='extend' else (b,t)
                oriented.append((p,y))
                pairs[tuple(sorted((b,t)))].append(item)
                if phase(b,t):
                    log(phase(b,t),expansion_direction=phase(p,y),**item)
                if b==t:
                    log('self_loop',**item)
            else:
                log('invalid_endpoint_type',**item)
        for pair,items in pairs.items():
            if len({e['type'] for e in items})>1:
                log('mixed_pair',pair=pair,same_direction=any(i['source']==j['source'] and i['type']!=j['type']
                    for i,j in itertools.combinations(items,2)),edges=items)
        for key,arcs in [('raw_cycles',raw),('expansion_cycles',oriented)]:
            for path in all_cycles(arcs):
                log(key,path=path)
        for y in u:
            if y==name(x['system_boundary']):
                log('title_as_case',name=y)
    for key in ['self_loop','missing_endpoint','invalid_endpoint_type','duplicate','mixed_pair',
                'early_to_terminal','terminal_to_early','raw_cycles','expansion_cycles','title_as_case']:
        result.setdefault(key,[])
    return dict(types=kinds,early_regex=EARLY,terminal_regex=LATE,findings=summarize(result),
        recommendation='Preserve source edges. Review boundary-only endpoints and actor-to-case extend manually. Normalize whitespace/case only for a unique verified match. Duplicate edges share one rendering.')

def summarize(result):
    return {k:dict(count=len(v),samples=len({i['row_id'] for i in v}),details=v) for k,v in result.items()}

def write_json(file,data):
    (OUT/file).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf8')

def build(no_render=False):
    (OUT/'puml').mkdir(parents=True,exist_ok=True)
    if not no_render:
        (OUT/'png').mkdir(parents=True,exist_ok=True)
    rows,v=read_rows()
    pre=inspect_input(rows)
    records=[]
    for row in rows:
        r,p=convert(row)
        records.append(r)
        (OUT/r['puml']).write_text(p,encoding='utf8')
    write_json('manifest.json',records)
    batches=[] if no_render else render(records)
    report=dict(status='puml generated (--no-render)' if no_render else 'pending independent verification',vocabulary=v,source=pre,batches=batches)
    write_json('audit_report.json',report)
    return rows,records,report


def pixel_audit(records):
    sizes=[]
    flags=[]
    for r in records:
        file=OUT/r['png']
        with file.open('rb') as f:
            assert f.read(8)==b'\x89PNG\r\n\x1a\n'
        with Image.open(file) as im:
            im.verify()
        with Image.open(file) as im:
            im.load()
            w,h=im.size
            meta=im.info['plantuml'].split('@enduml')[0].replace('skinparamlocked dpi 140\n','')+'@enduml'
            assert meta==(OUT/r['puml']).read_text('utf8').strip(),file
            red,green,blue=im.convert('RGB').split()
            # Downsampling is unnecessary; compare all pixels for red diagnostic panels.
            rr=np.asarray(red)
            gg=np.asarray(green)
            red_count=int(np.count_nonzero((rr>170)&(gg<100)))
            dark=int(np.count_nonzero(gg<120))
            sizes.append(dict(row_id=r['row_id'],width=w,height=h,red=red_count))
            if red_count>30 or dark<100 or dark>w*h*.5 or max(w,h)>=4096 or max(w/h,h/w)>=4:
                flags.append(sizes[-1])
    def dist(key):
        v=[i[key] for i in sizes]
        return dict(min=min(v),median=statistics.median(v),max=max(v),largest=sizes[v.index(max(v))]['row_id'])
    return dict(verified=len(sizes),embedded_source_matches=len(sizes),width=dist('width'),height=dist('height'),
        max_aspect=max(max(i['width']/i['height'],i['height']/i['width']) for i in sizes),
        limits='Flag aspect >= 4, dimension >= 4096 px, >30 red pixels (R>170 G<100), <100 or >50% dark pixels (G<120).',
        findings=flags,sizes=sizes)


# Narrow screen for business operations on the same object.
REVERSALS={
    'Logout':['Login','Login with OAuth','Social Login','User Login','Register','Update Password'],
    'Force Logout':['Login','Login with OAuth','Social Login','User Login','Register','Update Password'],
    'Login':['Register'],'Login with OAuth':['Register'],'User Login':['Register'],'Social Login':['Register'],
    'Delete Role':['Create Role'],'Delete File':['Upload File'],'Delete Folder':['Create Folder'],
    'Delete Content':['Create Article'],'Delete Chat':['Send Message'],'Delete Post':['Create Post'],
    'Delete Comment':['Comment'],'Close Ticket':['Create Ticket'],'Cancel Schedule':['Schedule Notification'],
    'End Call':['Make Call'],'Cancel Booking':['Make Booking','Process Payment'],
    'Refund Payment':['Make Booking','Process Payment'],'Check-out':['Check-in'],
    'Process Refund':['Make Payment','Checkout'],'Cancel Order':['Checkout','Make Payment'],
    'Unpublish':['Publish'],'Unsubscribe':['Subscribe Topic'],'Unfollow User':['Follow User'],
    'Revoke Permission':['Grant Permission'],'Deactivate User':['Create User'],'Leave Group':['Join Group'],
    'Remove Member':['Add Member'],'Unlink Account':['Link Account'],'Disable Channel':['Enable Channel']
}

def verify(rows,records,report):
    assert report['vocabulary']==read_rows()[1]
    assert len(records)==len(rows)==1500
    assert sum(b['count'] for b in report['batches'] if b['returncode']==0)==1500
    for ext in ('puml','png'):
        assert {p.name for p in (OUT/ext).iterdir()}=={row[1]+'.'+ext for row in rows}
    flags=defaultdict(list)
    statuses=Counter()
    reasons=Counter()
    totals=Counter()
    for row,r in zip(rows,records):
        s,stem,d,c,x,a,u=row
        rid='uml:'+stem
        def add(key,**info):
            flags[key].append(dict(row_id=rid,**info))
        assert (rid,s,d,c)==tuple(r[k] for k in ('row_id','split','domain','complexity'))
        assert r['puml']=='puml/'+stem+'.puml' and r['png']=='png/'+stem+'.png'
        src=(OUT/r['puml']).read_text('utf8')
        lines=src.splitlines()
        assert lines[0]=='@startuml' and lines[-2:]==['stop','@enduml']
        assert lines.count('start')==lines.count('stop')==1 and not re.search(r'(?im)^\s*(end )?fork\b',src)
        assert f'title {esc(name(x["system_boundary"]))} ({stem})' in lines
        ordered=[y for y in DOMAIN_ACTOR_ORDER[d] if y in a]
        assert r['actors']==ordered
        owners={y:[b for b in ordered if any(e['type']=='association' and e['from']==b and e['to']==y
                 for e in x['relationships'])] for y in u}
        assert r['associations']==owners
        es=r['relationships']
        assert len(es)==len(x['relationships'])
        for i,(e,o) in enumerate(zip(es,x['relationships'])):
            assert i==e['id'] and all(e[k]==o[k] for k in ('type','from','to'))
            statuses[e['status']]+=1
            if e.get('reason'):
                reasons[e['reason']]+=1
        # Parse actual action lines independently of the manifest.
        lanes=[]
        steps=[]
        trunks=defaultdict(list)
        depth=[]
        actions=[]
        annotations={}
        for n,line in enumerate(lines):
            if line.startswith('|'):
                assert not depth
                lane=line[1:-1]
                lanes.append(lane)
            elif line=='start':
                assert lanes==ordered[:1] and lines[n-1].startswith('|')
            elif line.startswith('if '):
                depth.append(False)
            elif line=='else (no)':
                assert not depth[-1]
                depth[-1]=True
            elif line=='endif':
                assert depth.pop()
            elif line.startswith('#'):
                expected='Co-actor only' if any(lane in z for z in owners.values()) else 'No linked use case'
                assert line=='#E8EFF7:'+expected+';' and not any(z[:1]==[lane] for z in owners.values())
                annotations[lane]=expected
                add('annotation_only',lane=lane,reason=expected)
            elif line.startswith(':'):
                mat=re.fullmatch(r':([^\\;]+?)(?:\\n\(co-actors: (.*?)\))?(?: <<(required|optional)>>)?;',line)
                assert mat,(rid,line)
                label,co,role=mat.groups()
                ref=label.endswith(' (ref)')
                y=label.removesuffix(' (ref)')
                assert y in u and (not ref or role)
                assert (co or '')==('' if ref else ', '.join(owners[y][1:]))
                if role=='optional':
                    assert lines[n-1]==f'if ({y} needed?) then (yes)'
                actions.append((lane,y,ref,role))
                if not ref:
                    assert not owners[y] or owners[y][0]==lane
                    steps.append((lane,y,role))
                    if not role:
                        trunks[lane].append(y)
        assert not depth and lanes==ordered+([AUX] if r['auxiliary_cases'] else [])
        assert lanes==[l['actor'] for l in r['lanes']]
        assert len(lanes)==len(set(lanes)) and set(lanes)=={b for b,y,k in steps}|set(annotations)
        assert Counter(y for b,y,k in steps)==Counter(u) and r['coverage']==1
        assert [y for y in DOMAIN_UC_ORDER[d] if (AUX,y) in
                {(b,z) for b,z,k in steps}]==r['auxiliary_cases']
        assert len(actions)==len(r['events'])
        referenced=[]
        for action,ev in zip(actions,r['events']):
            lane,y,ref,kind=action
            assert (lane,y,ref)==(ev['lane'],ev['name'],bool(ev['reference']))
            if ev['edge'] is None:
                assert not kind
            else:
                e=es[ev['edge']]
                assert kind==('optional' if e['type']=='extend' else 'required')
                assert e['child']==y and e['lane']==lane and ref==(e['status']=='reference')
                assert (e['parent'],y)==((e['to'],e['from']) if kind=='optional' else (e['from'],e['to']))
                referenced.append(e['id'])
        assert sorted(referenced)==[e['id'] for e in es if e['status'] in ('reference','expanded')]
        for l in r['lanes']:
            b=l['actor']
            assert l['steps']==[y for a1,y,k in steps if a1==b]
            assert l['trunk']==trunks[b]==[y for y in DOMAIN_UC_ORDER[d] if y in trunks[b]]
            assert l.get('annotation')==annotations.get(b)
        for y,p in r['delayed'].items():
            assert owners[y][:1]==owners[p][:1] and owners[y] and p not in r['delayed']
            assert DOMAIN_UC_ORDER[d].index(p)<DOMAIN_UC_ORDER[d].index(y)
        for (b,y,k),(t,z,j) in itertools.combinations(steps,2):
            narrow=z in REVERSALS.get(y,[])
            broad=phase(y,z)=='terminal_to_early'
            if not (narrow or broad):
                continue
            info=dict(first=y,second=z,lanes=[b,t],both_trunk=not(k or j),
                      original_primary_actors=[owners[y][:1],owners[z][:1]])
            if b==t:
                if narrow:
                    assert k or j,(rid,info)
                    add('same_lane_nested',**info)
                continue
            if broad:
                add('cross_broad',**info)
            if narrow:
                add('cross_related',**info)
                if AUX in (b,t):
                    add('related_auxiliary',**info)
                elif not k and not j:
                    add('related_actor_trunks',**info)
                else:
                    add('related_actor_nested',**info)
        arcs=[(e['parent'],e['child']) for e in es if 'parent' in e]
        r['cycle_breaks']=[]
        for path in all_cycles(arcs):
            refs=[dict(edge=e['id'],reason=e['reason']) for e in es if e['status']=='reference'
                  and (e['parent'],e['child']) in set(zip(path,path[1:]))]
            assert refs
            entry=dict(path=path,references=refs)
            r['cycle_breaks'].append(entry)
            add('cycles_cut',**entry)
        totals.update(dict(rows=1,use_cases=len(u),actor_lanes=len(a),auxiliary_lanes=int(AUX in lanes),
                           auxiliary_cases=len(r['auxiliary_cases']),trunk_steps=sum(map(len,trunks.values())),
                           multi_actor_cases=sum(len(z)>1 for z in owners.values())))
    for key in ('duplicate','missing_endpoint','invalid_endpoint_type'):
        assert statuses[key]==report['source']['findings'][key]['count']
    assert len(flags['cycles_cut'])==report['source']['findings']['expansion_cycles']['count']
    report.update(totals=totals,splits=Counter(r['split'] for r in records),edge_disposition=statuses,
        reference_reasons=reasons,post=summarize(flags),related_pairs=REVERSALS,
        interpretation=[
        'Cross screens compare actual first placements, excluding references and annotations. Broad compares lexical terminal to early actions. Related uses explicit pairs, including registration and check-in. Categories may overlap by sample.',
        'Actor trunks follow source associations and fixed actor priority. Auxiliary operations have no actor association. UML associations do not prescribe temporal order.',
        'Nested actions preserve original include/extend semantics even when chronologically questionable. Forward references keep full actions in their owning lanes.',
        'Annotation-only lanes are not business operations. Source edge IDs are zero-based. Duplicate edges reuse the first rendering.',
        'The supplied generator declares 103 actor pool entries, not the estimated 104. No synthetic actor was added.'],
        acceptance=dict(puml=1500,png=report['visual']['verified'],coverage_100_percent=1500,
        unmapped_actors=0,unmapped_use_cases=0,trunk_inversions=0,actor_cases_in_auxiliary=0,
        duplicate_lanes=0,blank_lanes=0,unaccounted_edges=0,parallel_branches=0,duplicate_full_actions=0))
    report['status']='PASS with source findings' if not report['visual']['findings'] else 'Review visual flags'
    findings=report['source']['findings']
    for group in (findings,report['post']):
        for finding in group.values():
            finding['percent_of_rows']=round(100*finding['samples']/len(rows),3)
    report['summary_checks']=dict(
        semantic_candidates_unique_rows=len({i['row_id'] for k in ('early_to_terminal','terminal_to_early')
                                              for i in findings[k]['details']}),
        mixed_same_direction=sum(i['same_direction'] for i in findings['mixed_pair']['details']),
        annotation_reasons=Counter(i['reason'] for i in flags['annotation_only']),
        duplicate_types=Counter(i['type'] for i in findings['duplicate']['details']),
        extra_case_occurrences=[dict(row_id=r['row_id'],name=y,boundary=r['system_boundary'])
            for r in records for y in r['use_cases'] if y in report['vocabulary']['extras'][r['domain']]],
        review_priority=['Check missing_endpoint and invalid_endpoint_type before any source correction.',
                         'Inspect same_lane_nested and related_actor_trunks before interpreting as executable workflows.',
                         'Keep title-like declared cases for Reference alignment. No missing endpoint was promoted to a case.'],
        regression_checks='Guard against an early parent pulling a terminal action ahead of its prerequisite. See content_management_simple_38 (Publish before Unpublish) and authentication_medium_7 (Logout referenced before full placement).')
    write_json('manifest.json',records)
    write_json('audit_report.json',report)

def main():
    global OUT, JAVA, JAR, SOURCE, DATASET_ZIP, SPLITS_CSV, INPUTS_DIR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=OUT, help='Output directory for puml/, png/, manifest.json')
    parser.add_argument('--dataset-zip', type=Path, default=DATASET_ZIP, help='Structured FlowChart dataset ZIP')
    parser.add_argument('--splits-csv', type=Path, default=SPLITS_CSV, help='Official splits CSV')
    parser.add_argument('--inputs-dir', type=Path, default=None, help='Optional prepared split directory (train/val/test/Inputs.json)')
    parser.add_argument('--usecase-generator', type=Path, default=SOURCE, help='Path to generate_plantuml_usecases.py')
    parser.add_argument('--java', type=Path, default=JAVA, help='Java 17 executable path')
    parser.add_argument('--plantuml-jar', type=Path, default=JAR, help='Path to plantuml-1.2024.3.jar')
    parser.add_argument('--no-render', action='store_true', help='Generate .puml files without calling PlantUML')
    args = parser.parse_args()
    OUT = args.output_dir.resolve()
    JAVA = args.java
    JAR = args.plantuml_jar
    SOURCE = args.usecase_generator.resolve()
    DATASET_ZIP = args.dataset_zip.resolve()
    SPLITS_CSV = args.splits_csv.resolve()
    INPUTS_DIR = args.inputs_dir.resolve() if args.inputs_dir else None
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    rows,records,report=build(no_render=args.no_render)
    if not args.no_render:
        report['visual']=pixel_audit(records)
        verify(rows,records,report)
    print(report['status'])


if __name__=='__main__':
    main()

