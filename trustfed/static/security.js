/* Login panel + Security dashboard. Uses globals from index.html: $, KEY, api, post, td, connect. All text is set with textContent. */
(function(){
const D=()=>{try{let d=localStorage.getItem('tfdev');if(!d){d=(crypto.randomUUID?crypto.randomUUID():String(Math.random()).slice(2)+Date.now());localStorage.setItem('tfdev',d)}return d}catch(e){return 'nodevice'}};
let CD=null;
const say=(id,t,bad)=>{const e=$(id);e.className=bad?'err m':'m';if(id==='#lg_st'&&CD){clearInterval(CD);CD=null}
 const m=bad&&/try again in (\d+) s/.exec(t||'');
 if(m){let n=+m[1];const tick=()=>{e.textContent=n>0?'account temporarily locked after repeated failures, try again in '+n+' s':'Lock time is over. You can log in now.';if(n<=0){clearInterval(CD);CD=null;e.className='m'}n--};tick();CD=setInterval(tick,1000);return}
 e.textContent=t||''};
const call=async(m,p,b)=>{const o={method:m,headers:{'X-API-Key':KEY,'Content-Type':'application/json'}};if(b)o.body=JSON.stringify(b);const r=await fetch(p,o);const j=await r.json().catch(()=>({}));if(!r.ok)throw new Error(j.error||r.status);return j};
const when=t=>new Date(t*1000).toLocaleString();
const row=(t,cells,head)=>{const tr=document.createElement('tr');cells.forEach(c=>{if(c instanceof Node){const d=document.createElement('td');d.appendChild(c);tr.appendChild(d)}else td(tr,c==null?'':String(c),head)});t.appendChild(tr);return tr};
const btn=(txt,fn)=>{const b=document.createElement('button');b.textContent=txt;b.style.marginRight='4px';b.onclick=async()=>{try{await fn();refresh()}catch(e){say('#sec_err',e.message,1)}};return b};
const table=(id,head,rows)=>{const t=$(id);t.textContent='';row(t,head,1);rows.forEach(r=>row(t,r))};
let CH=null;
function setToken(tok,me){KEY=tok;$('#key').value=tok;try{sessionStorage.setItem('tfkey',tok)}catch(e){}
 say('#lg_st','Logged in as '+me.email+' ('+me.role+')');try{$('#hwho').textContent=me.email+' ('+me.role+')'}catch(e){}$('#lg_out').style.display='';$('#lg_mfa').style.display='none';connect();refresh();startPoll()}
$('#lg_login').onclick=async()=>{say('#lg_st','');try{const r=await fetch('/api/v1/auth/login',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({email:$('#lg_email').value,password:$('#lg_pw').value,device_id:D()})});
 const j=await r.json().catch(()=>({}));if(!r.ok)throw new Error(j.error||r.status);
 if(j.mfa_required&&j.method==='face'){try{sessionStorage.setItem('tfchal',j.challenge)}catch(e){}location.href='/face';return}
 if(j.mfa_required){CH=j.challenge;$('#lg_mfa').style.display='';say('#lg_st','Enter the one-time code ('+j.method+'). '+(j.note||''))}else setToken(j.token,j.user)}catch(e){say('#lg_st',e.message,1)}};
$('#lg_code_go').onclick=async()=>{try{const r=await fetch('/api/v1/auth/mfa/verify',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({challenge:CH,code:$('#lg_code').value})});
 const j=await r.json().catch(()=>({}));if(!r.ok)throw new Error(j.error||r.status);
 if(j.mfa_required&&j.method==='face'){try{sessionStorage.setItem('tfchal',CH)}catch(e){}location.href='/face';return}
 if(j.mfa_required){CH=j.challenge;say('#lg_st','Next: '+j.method+'. '+(j.note||''));return}
 setToken(j.token,j.user)}catch(e){say('#lg_st',e.message,1)}};
$('#lg_reg').onclick=async()=>{try{const r=await fetch('/api/v1/auth/register',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({email:$('#lg_email').value,password:$('#lg_pw').value,organization:$('#lg_org').value,full_name:''})});
 const j=await r.json().catch(()=>({}));if(!r.ok)throw new Error(j.error||r.status);say('#lg_st','Registered as '+j.role+'. Status: '+j.status+' (an admin must approve before you can log in).')}catch(e){say('#lg_st',e.message,1)}};
$('#lg_out').onclick=async()=>{try{await call('POST','/api/v1/auth/logout')}catch(e){}KEY='';$('#key').value='';$('#hwho').textContent='not signed in';try{sessionStorage.removeItem('tfkey')}catch(e){}$('#lg_out').style.display='none';say('#lg_st','Logged out');stopPoll()};
$('#mfa_setup').onclick=async()=>{try{const j=await call('POST','/api/v1/auth/mfa/setup');say('#mfa_out','Authenticator secret: '+j.secret+'   (add it manually in Google Authenticator, then type a code below)  '+j.otpauth_uri)}catch(e){say('#mfa_out',e.message,1)}};
$('#mfa_on').onclick=async()=>{try{await call('POST','/api/v1/auth/mfa/enable',{code:$('#mfa_code').value});say('#mfa_out','MFA enabled (authenticator app)')}catch(e){say('#mfa_out',e.message,1)}};
$('#mfa_email').onclick=async()=>{try{const j=await call('POST','/api/v1/auth/mfa/enable',{method:'email'});say('#mfa_out','Email OTP enabled'+(j.note?' - '+j.note:''))}catch(e){say('#mfa_out',e.message,1)}};

async function refresh(){if(!KEY)return;say('#sec_err','');
 let ov;try{ov=await call('GET','/api/v1/security/overview')}catch(e){$('#sec').style.display='none';return}
 $('#sec').style.display='';
 const cards=$('#sec_cards');cards.textContent='';
 [['Status',ov.status],['Users',ov.users],['Organizations',ov.organizations],['Pending approval',ov.pending_users],['Locked',ov.locked_users],['Active sessions',ov.active_sessions],
  ['MFA coverage',ov.mfa_coverage==null?'-':Math.round(ov.mfa_coverage*100)+'%'],['Alerts 24 h',ov.events_24h],['Critical 24 h',ov.critical_24h],['Blocked 24 h',ov.blocked_24h],['Failed logins 24 h',ov.failed_logins_24h],
  ['Audit chain',ov.audit_chain.ok?'intact ('+ov.audit_chain.checked+')':'TAMPERED at #'+ov.audit_chain.first_bad_id]].forEach(([k,v])=>{const d=document.createElement('div');d.style.cssText='border:1px solid var(--grid);border-radius:8px;padding:6px 8px';
  const a=document.createElement('div');a.className='m';a.textContent=k;const b=document.createElement('b');b.textContent=v;d.appendChild(a);d.appendChild(b);cards.appendChild(d)});
 const [us,og,dv,ss,ac,an,ps]=await Promise.all(['users','orgs','devices','sessions','access-log','analytics','privacy-status'].map(p=>call('GET','/api/v1/security/'+p).catch(()=>({}))));
 table('#sec_users',['Email','Org','Role','State','MFA','Risk','Actions'],(us.users||[]).map(u=>{
  const a=document.createElement('span');
  if(!u.active)a.appendChild(btn((!u.last_login)?'Approve':'Enable',()=>call('POST','/api/v1/security/users/'+u.id+((!u.last_login)?'/approve':'/enable'))));
  else a.appendChild(btn('Revoke access',()=>call('POST','/api/v1/security/users/'+u.id+'/disable')));
  if(u.locked)a.appendChild(btn('Unlock',()=>call('POST','/api/v1/security/users/'+u.id+'/unlock')));
  a.appendChild(btn(u.permissions&&u.permissions.client_details?'Remove client-details permission':'Allow client details',()=>call('POST','/api/v1/security/users/'+u.id+'/permissions',{client_details:!(u.permissions&&u.permissions.client_details)})));
  return [u.email,u.org||'',u.role,u.locked?'locked':u.active?'active':((!u.last_login)?'pending':'disabled'),u.mfa_enabled?u.mfa_method:'off',u.risk?u.risk.score+' ('+u.risk.level+')':'',a]}));
 table('#sec_perm',['Email','Role','Client details','Require device approval'],(us.users||[]).map(u=>[u.email,u.role,(u.permissions&&u.permissions.client_details)?'granted':'no',
  btn(u.require_device_approval?'On (turn off)':'Off (turn on)',()=>call('POST','/api/v1/security/users/'+u.id+'/require-device-approval',{on:!u.require_device_approval}))]));
 table('#sec_dev',['User','Device','Approved','Last IP','Last seen','Action'],(dv.devices||[]).map(d=>[d.user,d.label,d.approved?'yes':'NO',d.last_ip,when(d.last_seen),
  btn(d.approved?'Revoke':'Approve',()=>call('POST','/api/v1/security/devices/'+d.id+(d.approved?'/revoke':'/approve')))]));
 table('#sec_acc',['Time','Who','View','Target','Status'],(ac.access||[]).slice(0,30).map(a=>[when(a.ts),a.actor,a.detail&&a.detail.view||a.kind,a.target,a.status]));
 table('#sec_ses',['User','Device/IP','Started','Last seen','State'],(ss.sessions||[]).slice(0,20).map(s=>[s.user,(s.user_agent||'').slice(0,40)+' '+(s.ip||''),when(s.created_at),when(s.last_seen),s.active?'active':'ended']));
 const orgs=$('#sec_org');orgs.textContent='';(og.organizations||[]).forEach(o=>{const p=document.createElement('div');p.className='m';p.textContent=o.name+': '+o.users+' users, IP allow list '+(o.ip_allowlist&&o.ip_allowlist.length?o.ip_allowlist.join(', '):'(none, any IP)');orgs.appendChild(p)});
 const mx=Math.max(1,...(an.hourly||[]).map(h=>h.failed_logins+h.blocked));const sa=$('#sec_an');sa.textContent='';
 (an.hourly||[]).forEach(h=>{const c=document.createElement('div');c.title=h.hour+': '+h.failed_logins+' failed logins, '+h.blocked+' blocked';c.style.cssText='flex:1;background:var(--c2);min-height:2px;height:'+Math.round(60*(h.failed_logins+h.blocked)/mx+2)+'px';sa.appendChild(c)});
 say('#sec_anm','Last 24 hours, one bar per hour = failed logins + blocked attempts. By type: '+Object.entries(an.events_by_kind||{}).map(([k,v])=>k+' '+v).join(', '));
 const pr=$('#sec_pr');pr.textContent='';if(ps.server)[['Passwords',ps.server.passwords],['MFA secrets',ps.server.mfa_secrets],['API keys',ps.server.api_keys],['Transport',ps.server.transport],['Client data',ps.server.client_data]].forEach(([k,v])=>{if(!v)return;if(typeof v==='object')v=v.note||(v.enabled?'encrypted':'not encrypted');const p=document.createElement('div');p.className='m';p.textContent=k+': '+v;pr.appendChild(p)});
 loadAlerts(true)}
let last=0,tm=null;
async function loadAlerts(full){if(!KEY)return;try{const j=await call('GET','/api/v1/security/alerts?limit=60'+(full?'':'&since='+last));
 const box=$('#sec_al');if(full){box.textContent='';last=0}(j.alerts||[]).slice().reverse().forEach(a=>{last=Math.max(last,a.id);const d=document.createElement('pre');d.style.cssText='white-space:pre-wrap;margin:4px 0;padding:6px;border-radius:8px;background:var(--chip);border-left:4px solid '+(a.severity==='critical'?'var(--crit)':'var(--grid)');d.textContent=a.message+'\n('+when(a.ts)+')';box.insertBefore(d,box.firstChild)})}catch(e){}}
function startPoll(){stopPoll();tm=setInterval(()=>loadAlerts(false),3000)}function stopPoll(){if(tm)clearInterval(tm);tm=null}
$('#sec_ver').onclick=async()=>{try{const j=await call('GET','/api/v1/security/audit/verify');say('#sec_vr',j.ok?'Audit log intact: '+j.checked+' records, hash chain verified.':'TAMPERING DETECTED at record #'+j.first_bad_id+': '+j.reason,!j.ok)}catch(e){say('#sec_vr',e.message,1)}};
const dl=(path,name)=>async()=>{try{const r=await fetch(path,{headers:{'X-API-Key':KEY}});if(!r.ok)throw new Error((await r.json().catch(()=>({}))).error||r.status);const u=URL.createObjectURL(await r.blob());const a=document.createElement('a');a.href=u;a.download=name;a.click();URL.revokeObjectURL(u)}catch(e){say('#sec_vr',e.message,1)}};
$('#sec_csv').onclick=dl('/api/v1/security/audit.csv','audit_log.csv');$('#sec_pdf').onclick=dl('/api/v1/security/audit.pdf','audit_log.pdf');$('#sec_inc').onclick=dl('/api/v1/security/incident-report.pdf','incident_report.pdf');
$('#sec_mkuser').onclick=async()=>{try{await call('POST','/api/v1/security/users',{email:$('#nu_email').value,password:$('#nu_pw').value,role:$('#nu_role').value,org_id:Number($('#nu_org').value)||null});say('#sec_err','User created');refresh()}catch(e){say('#sec_err',e.message,1)}};
$('#sec_mkorg').onclick=async()=>{try{await call('POST','/api/v1/security/orgs',{name:$('#no_name').value,ip_allowlist:$('#no_ip').value.split(',').map(s=>s.trim()).filter(Boolean)});say('#sec_err','Organisation created');refresh()}catch(e){say('#sec_err',e.message,1)}};
$('#sec_ref').onclick=refresh;
window.addEventListener('load',()=>{if(KEY){if(KEY.indexOf('tfs_')===0){$('#lg_out').style.display='';call('GET','/api/v1/auth/me').then(m=>{if(m.user){say('#lg_st','Logged in as '+m.user.email+' ('+m.user.role+')');$('#hwho').textContent=m.user.email+' ('+m.user.role+')'}}).catch(()=>{})}refresh();startPoll()}});
})();
