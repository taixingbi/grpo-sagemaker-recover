"""Run the frozen blind rules on the first job of each finished pilot case: first diagnosis and first correction only. Reads private records."""
import json,sys
sys.path.insert(0,'.')
from recovery_env.rules_blind import Incident
from recovery_env import world as w
from recovery_env.scenarios import DEV,load
from recovery_env.env import RecoveryEnv
obs=RecoveryEnv.plain(RecoveryEnv(load(DEV)[0],0).reset())
for f in sorted(__import__("pathlib").Path("experiments/phase2b/runs").glob("P*-1.json")):
    c=f.name[:2];r=json.loads(f.read_text());e=r['evidence'];m=e['metadata'];ev=e['events']
    hp={k:(float(v) if '.' in v or 'e' in v else int(v)) if v.replace('.','').replace('-','').replace('e','').isdigit() else v for k,v in m['hyperparameters'].items()}
    cfg={'gradient_accumulation_steps':1,'dataloader_workers':0,'max_grad_norm':1.0,'stop_on_nonfinite':1,'max_runtime_seconds':m['max_runtime_seconds'],**hp}
    pts=[x for x in ev if x['event']=='metric' and 'train_loss' in x]
    pace=[(b['time']-a['time'])/(b['step']-a['step']) for a,b in zip(pts,pts[1:])]
    from datetime import datetime
    end=datetime.fromisoformat(m['ended']).timestamp(); last=max(x['timestamp'] for x in e['logs'])/1000
    changes=[]
    def call(tool,**a):
        if tool=='get_cloudwatch_logs': return {'ok':True,'result':{'lines':[{'message':x['message']} for x in e['logs']][-a.get('limit',50):]}}
        if tool=='get_training_progress': return {'ok':True,'result':{'status':m['status'],'last_step':max([x['step'] for x in ev if 'step' in x],default=0),'max_steps':cfg['max_steps'],'seconds_per_step_recent':sorted(pace)[len(pace)//2] if pace else None,'seconds_since_last_log':end-last,'resumed_from':None}}
        if tool=='get_resource_utilization': return {'ok':True,'result':e['instance_metrics']}
        if tool=='get_training_configuration': return {'ok':True,'result':cfg}
        changes.append((tool,a)); return {'ok':True,'result':{}}
    i=Incident(obs,call); i.job={'job_name':'x','status':m['status'],'secondary_status':m['secondary_status'],'failure_reason':(e['failure'] or {}).get('failure_reason') or ''}
    s=i.ending(cfg); getattr(i,'fix_'+s)()
    print(c,'symptom:',s,'| cause:',i.causes,'| changes:',changes)
