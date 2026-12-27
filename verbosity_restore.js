// Local restore of the same packet's exported annotations.
el('resume').onchange=async e=>{
 const file=e.target.files[0];if(!file)return;
 try{
  const incoming=JSON.parse(await file.text());
  if(incoming.run!==key||incoming.records.length!==records.length)throw Error();
  const clean=incoming.records.map((r,j)=>{
   const d=data[j], chars=Array.from(d.response);
   if(r.source_id!==d.source_id||typeof r.notes!=='string'||!['','Supported','Unsupported','Refusal','Unsure'].includes(r.label)||!Array.isArray(r.spans))throw Error();
   let last=0;
   for(const s of [...r.spans].sort((a,b)=>a.start-b.start)){
    if(!Number.isInteger(s.start)||!Number.isInteger(s.end)||s.start<last||s.end<=s.start||s.end>chars.length||chars.slice(s.start,s.end).join('')!==s.text)throw Error();
    last=s.end;
   }
   return r;
  });
  if(!confirm('Replace local progress for this packet with the selected export?'))return;
  records.splice(0,records.length,...clean);
  saved=Object.fromEntries(records.map(r=>[r.source_id,r]));
  show(Math.max(0,records.findIndex(r=>!done(r))));save();
 }catch{alert('Could not restore this file. Choose the JSON export for this exact reviewer packet.')}
 finally{e.target.value=''}
};
