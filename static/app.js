async function saveRules(){const text=document.querySelector('#rules').value;const r=await fetch('/api/config/natural-language',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text})});const d=await r.json();document.querySelector('#config').textContent=r.ok?JSON.stringify(d.config,null,2):d.detail}
document.querySelector('#upload').addEventListener('submit',async e=>{e.preventDefault();const form=new FormData(e.target);const r=await fetch('/api/reconcile',{method:'POST',body:form});const d=await r.json();if(!r.ok){alert(d.detail);return}render(d)});
async function init(){const h=await fetch('/api/health');document.querySelector('#health').textContent=h.ok?'API healthy':'API unavailable';const c=await (await fetch('/api/config')).json();document.querySelector('#config').textContent=JSON.stringify(c,null,2)}
function escapeHtml(value){return String(value).replace(/[&<>"']/g,char=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[char]))}
function parseModelOutput(output){const text=String(output).trim().replace(/^```(?:json)?\s*/i,'').replace(/\s*```$/,'').trim();try{const value=JSON.parse(text);return value&&typeof value==='object'&&!Array.isArray(value)?value:null}catch{return null}}
function renderEvidence(items){if(!items.length)return '<p>No source evidence was available.</p>';return `<details><summary>Source evidence (${items.length})</summary><ul>${items.map(item=>{const value=item.observed_value===null?'unavailable':JSON.stringify(item.observed_value);const reference=item.reference_source?`; reference ${item.reference_source}.${item.field}=${JSON.stringify(item.reference_value)}`:'';const variance=item.variance!==undefined?`; variance=${item.variance}`:item.variance_hours!==undefined?`; difference=${item.variance_hours} hours`:'';const availability=item.availability?`; ${item.availability}`:'';const row=item.row_number?`; row ${item.row_number}`:'';return `<li><code>${escapeHtml(item.evidence_id||'')}</code> ${escapeHtml(item.source||'unknown')}.${escapeHtml(item.field||'unknown')}=${escapeHtml(value)}${escapeHtml(reference)}${escapeHtml(variance)}${escapeHtml(availability)}${escapeHtml(row)}</li>`}).join('')}</ul></details>`}
function renderConfidenceBasis(basis){if(!basis)return '';return `<details><summary>Confidence basis</summary><pre>${escapeHtml(JSON.stringify(basis,null,2))}</pre></details>`}
function render(d){
 document.querySelector('#total').textContent=d.summary.total;
 document.querySelector('#match').textContent=d.summary.match;
 document.querySelector('#unmatch').textContent=d.summary.unmatch;
 document.querySelector('#clusters').textContent=d.summary.clusters;
 let html='<table><thead><tr><th>URN</th><th>Status</th><th>Reasons</th><th>Variance</th></tr></thead><tbody>';
 for(const r of d.results){html+=`<tr><td>${escapeHtml(r.urn||'—')}</td><td class="${escapeHtml(r.status.toLowerCase())}">${escapeHtml(r.status)}</td><td>${escapeHtml(r.reasons.join('; ')||'—')}</td><td>${escapeHtml(JSON.stringify(r.variance))}</td></tr>`}
 document.querySelector('#results').innerHTML=html+'</tbody></table>';
 document.querySelector('#investigations').innerHTML=d.investigations.map(i=>{
  const model=parseModelOutput(i.llm_output||'');
  const evidence=model&&Array.isArray(model.evidence)?model.evidence:(i.evidence||[]);
  const actions=model&&Array.isArray(model.recommended_actions)?model.recommended_actions:(i.corrective_action_plan||[]);
  const modelHtml=model?`<p><b>Confirmed facts:</b></p><ul>${model.facts.map(fact=>`<li>${escapeHtml(fact.statement)}</li>`).join('')}</ul><p><b>Unverified root-cause hypothesis:</b> ${escapeHtml(model.root_cause_hypothesis)}</p><p><b>Recommended actions:</b></p><ul>${actions.map(action=>`<li>${escapeHtml(action)}</li>`).join('')}</ul><p><b>Verification steps:</b></p><ul>${model.verification_steps.map(step=>`<li>${escapeHtml(step)}</li>`).join('')}</ul><p><b>Human review required:</b> Yes</p>`:'';
  const fallback=`<p><b>${i.analysis_mode==='model_api'?'Deterministic baseline: ':''}</b>${escapeHtml(i.root_cause_hypothesis)}</p><p><b>Actions:</b> ${escapeHtml((i.corrective_action_plan||[]).join('; '))}</p>`;
  const baseline=i.analysis_mode==='model_api'?`<details><summary>Deterministic baseline</summary>${fallback}</details>`:fallback;
  const channelNotice=i.channel_availability&&i.channel_availability!=='available'?`<p><b>Channel:</b> Unknown or partially unavailable in source data; no channel was inferred.</p>`:'';
  const batch=i.batch_analysis?`<p><b>Batch-level assessment:</b> ${escapeHtml(i.batch_analysis.assessment)}</p>${i.batch_analysis.processing_window?`<p><b>Observed processing window:</b> ${escapeHtml(i.batch_analysis.processing_window.earliest)} to ${escapeHtml(i.batch_analysis.processing_window.latest)} (${escapeHtml(i.batch_analysis.processing_window.elapsed_hours)} hours)</p>`:''}`:'';
  const confidence=i.confidence_score===undefined?escapeHtml(i.confidence):`${escapeHtml(i.confidence)} (${escapeHtml(i.confidence_score)} evidence score)`;
  return `<div class="cluster"><strong>${escapeHtml(i.cluster_key)}</strong>${channelNotice}${modelHtml||fallback}${modelHtml?baseline:''}${batch}${renderEvidence(evidence)}<p><b>Evidence confidence:</b> ${confidence}</p>${renderConfidenceBasis(i.confidence_basis||model&&model.confidence_basis)}<small>Analysis: ${escapeHtml(i.analysis_mode)}${i.model?` (${escapeHtml(i.model)})`:''}. ${escapeHtml(i.grounding)}${i.llm_status?` Status: ${escapeHtml(i.llm_status)}.`:''}</small></div>`
 }).join('')||'<p>No unmatched clusters.</p>';
}
init();
