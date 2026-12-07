import {FilesetResolver,FaceLandmarker,PoseLandmarker} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/+esm";
const WASM="https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const MODELS="https://storage.googleapis.com/mediapipe-models/";
const QS=["Perkenalkan dirimu dalam 30 detik.","Ceritakan pengalaman yang paling membanggakan buatmu.","Kenapa kami harus memilih kamu untuk posisi ini?","Apa kelemahan terbesarmu dan bagaimana kamu mengatasinya?","Jelaskan ide proyek atau usaha yang ingin kamu buat.","Bagaimana kamu menolak permintaan teman dengan sopan?"];
const DUR=45;
const FILL=/\b(ee+|eh+|em+|hm+|anu|apa ya|apa namanya|kayak|kayaknya|pokoknya)\b/gi;
const SR=window.SpeechRecognition||window.webkitSpeechRecognition;
const $=id=>document.getElementById(id);
const clamp=(x,a=0,b=100)=>Math.max(a,Math.min(b,x));
const esc=s=>s.replace(/[&<>]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));
let face,pose,stream,analyser,buf,recog,tmr,S=null,qi=-1,lastT=0,silent=0,paused=false,idle;

const show=id=>{document.querySelectorAll(".screen").forEach(e=>e.classList.toggle("on",e.id===id));window.scrollTo(0,0);clearTimeout(idle);idle=setTimeout(()=>{if(face)location.reload()},180000)};

async function make(C,fs,path,extra){
  for(const delegate of ["GPU","CPU"]){
    try{return await C.createFromOptions(fs,{baseOptions:{modelAssetPath:MODELS+path,delegate},runningMode:"VIDEO",...extra})}catch(e){console.warn(e)}
  }
  throw new Error("Model gagal dimuat");
}

async function init(){
  show("s-load");$("retry").hidden=true;$("scan").hidden=false;
  try{
    if(!face){
      const fs=await FilesetResolver.forVisionTasks(WASM);
      face=await make(FaceLandmarker,fs,"face_landmarker/face_landmarker/float16/1/face_landmarker.task",{outputFaceBlendshapes:true,numFaces:1});
      pose=await make(PoseLandmarker,fs,"pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",{numPoses:1});
    }
    if(!stream){
      stream=await navigator.mediaDevices.getUserMedia({video:{width:640,height:480,facingMode:"user"},audio:true});
      $("cam").srcObject=stream;await $("cam").play();
      const ctx=new AudioContext(),src=ctx.createMediaStreamSource(new MediaStream(stream.getAudioTracks()));
      analyser=ctx.createAnalyser();analyser.fftSize=1024;buf=new Uint8Array(analyser.fftSize);src.connect(analyser);
    }
    newQuestion();show("s-session");requestAnimationFrame(loop);
  }catch(e){
    console.error(e);
    $("loadmsg").textContent="Gagal: izinkan kamera dan mikrofon, pakai Chrome, dan pastikan terhubung internet.";
    $("scan").hidden=true;$("retry").hidden=false;
  }
}

function setChip(id,label,ok){const e=$(id);e.textContent=label;e.className="chip "+(ok===null?"":ok?"ok":"warn")}

function loop(t){
  requestAnimationFrame(loop);
  if(!$("s-session").classList.contains("on"))return;
  const v=$("cam");if(v.readyState<2||t-lastT<66)return;
  const dt=t-lastT;lastT=t;
  const ov=$("ov");if(ov.width!==v.videoWidth){ov.width=v.videoWidth;ov.height=v.videoHeight}
  const g=ov.getContext("2d"),w=ov.width,h=ov.height;g.clearRect(0,0,w,h);
  const ts=performance.now(),fr=face.detectForVideo(v,ts),po=pose.detectForVideo(v,ts);
  let eye=null,smile=0,tense=0,post=null;
  if(fr.faceLandmarks[0]){
    const L=fr.faceLandmarks[0],bs={};fr.faceBlendshapes[0].categories.forEach(k=>bs[k.categoryName]=k.score);
    const gz=Math.max(bs.eyeLookInLeft,bs.eyeLookOutLeft,bs.eyeLookUpLeft,bs.eyeLookDownLeft,bs.eyeLookInRight,bs.eyeLookOutRight,bs.eyeLookUpRight,bs.eyeLookDownRight);
    const yaw=(L[1].x-L[234].x)/(L[454].x-L[234].x);
    eye=gz<0.4&&yaw>0.36&&yaw<0.64;
    smile=(bs.mouthSmileLeft+bs.mouthSmileRight)/2;
    tense=clamp((bs.browDownLeft+bs.browDownRight+bs.mouthPressLeft+bs.mouthPressRight+bs.eyeSquintLeft+bs.eyeSquintRight)/6*2.5,0,1);
    g.fillStyle=eye?"#3ddc97":"#ff8a4c";
    [468,473].forEach(i=>{if(L[i]){g.beginPath();g.arc(L[i].x*w,L[i].y*h,5,0,7);g.fill()}});
    g.strokeStyle=g.fillStyle;g.lineWidth=3;g.beginPath();g.arc(L[1].x*w,L[1].y*h,26,0,7);g.stroke();
  }
  if(po.landmarks[0]){
    const P=po.landmarks[0],a=P[11],b=P[12],sw=Math.hypot(a.x-b.x,a.y-b.y)||1;
    const tilt=Math.abs(a.y-b.y)/sw,head=((a.y+b.y)/2-P[0].y)/sw;
    post=tilt<0.15&&head>0.4;
    g.strokeStyle=post?"#3ddc97":"#ff8a4c";g.lineWidth=5;g.beginPath();g.moveTo(a.x*w,a.y*h);g.lineTo(b.x*w,b.y*h);g.stroke();
  }
  setChip("m-eye",eye===null?"Eye contact: wajah tidak terlihat":eye?"Eye contact: bagus":"Eye contact: lihat kamera",eye===null?null:eye);
  setChip("m-post",post===null?"Postur: bahu tidak terlihat":post?"Postur: tegap":"Postur: luruskan bahu",post===null?null:post);
  setChip("m-tense","Ekspresi: "+(tense>0.45?"tegang, coba rileks":smile>0.25?"hangat":"netral"),tense>0.45?false:true);
  analyser.getByteTimeDomainData(buf);let s=0;for(const x of buf){const d=(x-128)/128;s+=d*d}
  const rms=Math.sqrt(s/buf.length);$("mic").style.width=clamp(rms*400)+"%";
  if(S&&S.on){
    if(eye!==null){S.f++;if(eye)S.eye++}
    if(post!==null){S.pf++;if(post)S.post++}
    S.smile+=smile;S.tense+=tense;S.n++;
    if(rms<0.015){silent+=dt;if(silent>1200&&!paused){S.pauses++;paused=true}}else{silent=0;paused=false;S.vol+=rms;S.vn++}
  }
}

function newQuestion(){let n;do{n=Math.floor(Math.random()*QS.length)}while(n===qi);qi=n;$("q").textContent=QS[qi];
  $("live").textContent="Tekan “Mulai menjawab”, lalu bicara. Teks akan muncul di sini.";$("timer").textContent=DUR+" dtk"}

function begin(){
  S={on:true,t0:performance.now(),text:"",f:0,eye:0,pf:0,post:0,smile:0,tense:0,n:0,pauses:0,vol:0,vn:0};
  $("rec").hidden=true;$("newq").hidden=true;$("fin").hidden=false;$("live").textContent=SR?"Mendengarkan…":"Pengenalan suara tidak tersedia di browser ini. Pakai Chrome.";
  document.querySelector(".camwrap").classList.add("rec");
  if(SR){
    recog=new SR();recog.lang="id-ID";recog.continuous=true;recog.interimResults=true;
    recog.onresult=e=>{let it="";for(let i=e.resultIndex;i<e.results.length;i++){const t=e.results[i][0].transcript;if(e.results[i].isFinal)S.text+=t+" ";else it+=t}
      $("live").textContent=(S.text+it)||"Mendengarkan…"};
    recog.onend=()=>{if(S&&S.on){try{recog.start()}catch(e){}}};
    try{recog.start()}catch(e){}
  }
  let left=DUR;$("timer").textContent=left+" dtk";
  tmr=setInterval(()=>{left--;$("timer").textContent=left+" dtk";if(left<=0)finish()},1000);
}

function finish(){
  if(!S||!S.on)return;S.on=false;clearInterval(tmr);try{recog&&recog.stop()}catch(e){}
  S.dur=(performance.now()-S.t0)/1000;
  document.querySelector(".camwrap").classList.remove("rec");
  $("rec").hidden=false;$("newq").hidden=false;$("fin").hidden=true;
  $("loadmsg").textContent="Menganalisis…";report();
}

function report(){
  const words=S.text.trim().split(/\s+/).filter(Boolean),wc=words.length,mins=S.dur/60;
  const speech=wc>=8,wpm=Math.round(wc/mins),fillers=(S.text.match(FILL)||[]).length,fpm=fillers/mins;
  const eyeP=S.f?S.eye/S.f*100:0,postP=S.pf?S.post/S.pf*100:0,tense=S.n?S.tense/S.n:0,smile=S.n?S.smile/S.n:0;
  const sc={
    "Eye contact":{v:clamp(eyeP/70*100),w:30,u:Math.round(eyeP)+"%"},
    "Postur":{v:postP,w:15,u:Math.round(postP)+"%"},
    "Ekspresi":{v:clamp(100-tense*70+smile*30),w:15,u:tense>0.45?"tegang":smile>0.25?"hangat":"netral"},
  };
  if(speech){
    sc["Filler words"]={v:clamp(100-fpm*8),w:20,u:fillers+"x"};
    sc["Kecepatan bicara"]={v:clamp(wpm>=110&&wpm<=160?100:100-Math.min(Math.abs(wpm-135)-25,60)*1.5),w:20,u:wpm+" kata/mnt"};
  }
  let tw=0,ts=0;for(const k in sc){tw+=sc[k].w;ts+=sc[k].v*sc[k].w}
  const total=Math.round(ts/tw),lbl=total>=80?"Siap tampil":total>=60?"Hampir siap":"Perlu latihan lagi";
  const TIP={"Eye contact":"Tatap lensa kamera, bukan layar, selama kalimat penting.","Postur":"Tegakkan bahu dan duduk sedikit lebih dekat ke kamera.","Ekspresi":"Tarik napas, turunkan bahu, dan beri senyum kecil di awal jawaban.","Filler words":"Ganti “eee” dengan jeda singkat satu detik.","Kecepatan bicara":wpm>160?"Bicara lebih pelan, beri jeda di akhir kalimat.":"Naikkan tempo sedikit agar terdengar yakin."};
  const tips=Object.keys(sc).sort((a,b)=>sc[a].v-sc[b].v).filter(k=>sc[k].v<85).slice(0,2).map(k=>TIP[k]);
  if(!tips.length)tips.push("Pertahankan! Coba pertanyaan lain dengan tingkat tekanan lebih tinggi.");
  let h='<h2>Communication Report</h2><svg class="ring" width="150" height="150" viewBox="0 0 120 120"><circle class="bg" cx="60" cy="60" r="52"/><circle class="fg" id="fg" cx="60" cy="60" r="52"/></svg><div class="score">'+total+'<small>'+lbl+'</small></div><div class="card"><b>Skor per aspek</b>';
  for(const k in sc)h+='<div class="row"><span>'+k+'</span><div class="bar"><i class="f" data-w="'+Math.round(sc[k].v)+'"></i></div><span>'+sc[k].u+'</span></div>';
  h+='</div>';
  h+=speech?'<div class="card"><b>Transkrip jawabanmu</b><p style="margin:8px 0 0">'+esc(S.text.trim()).replace(FILL,m=>"<mark>"+m+"</mark>")+'</p><p class="mute" style="font-size:.8rem;margin:8px 0 0">Kata yang ditandai adalah filler words. Jeda panjang: '+S.pauses+'x.</p></div>':'<div class="card"><b>Suara belum terbaca</b><p class="mute" style="margin:6px 0 0">Bicara lebih dekat ke mikrofon dan pakai Chrome. Skor di atas hanya dari kamera.</p></div>';
  h+='<div class="card"><b>Saran untukmu</b><ul style="margin:8px 0 0;padding-left:18px">'+tips.map(t=>"<li>"+t+"</li>").join("")+'</ul></div>';
  h+='<div class="cta"><b>Tunjukkan layar ini ke tim ConfYou</b><br><span class="mute">Skor ini perkiraan AI. Kami bantu kamu lanjut latihan di booth.</span></div><button class="btn" id="again">Coba pertanyaan lain</button>';
  $("rep").innerHTML=h;show("s-report");
  $("again").onclick=()=>{newQuestion();show("s-session")};
  setTimeout(()=>{$("fg").style.strokeDashoffset=326.7*(1-total/100);document.querySelectorAll(".f").forEach(e=>e.style.width=e.dataset.w+"%")},80);
}

$("start").onclick=init;$("retry").onclick=init;$("rec").onclick=begin;$("fin").onclick=finish;$("newq").onclick=newQuestion;

// Navigation and lightweight booth-demo interactions (no backend).
const goScreen=id=>show(id);
$("explore").addEventListener("click",()=>goScreen("s-dashboard"));
$("go-sim").addEventListener("click",()=>goScreen("s-sim"));
$("go-camera").addEventListener("click",init);
$("go-coach").addEventListener("click",()=>goScreen("s-coach"));
$("back-home").addEventListener("click",()=>goScreen("s-intro"));
$("sim-back").addEventListener("click",()=>goScreen("s-dashboard"));
$("coach-back").addEventListener("click",()=>goScreen("s-dashboard"));
$("sample-back").addEventListener("click",()=>goScreen("s-dashboard"));
$("dash-sim").addEventListener("click",()=>goScreen("s-sim"));
$("dash-camera").addEventListener("click",init);
$("dash-coach").addEventListener("click",()=>goScreen("s-coach"));
$("dash-report").addEventListener("click",()=>goScreen("s-sample"));

let demoScenario="interview",demoRound=0,demoScore=0;
const demoScripts={
 interview:{title:"AI Hiring Manager",qs:[
  ["Thanks for joining us. Could you briefly introduce yourself?",["I'm a media student who enjoys creative projects and teamwork. I've learned to turn ideas into clear stories through planning and collaboration.","I'm just looking for experience and I'm willing to do anything.","I have experience in several projects, and I enjoy solving problems with a team."],["Clear introduction. Add one specific project to make your answer more memorable.","Try highlighting a skill or experience instead of underselling yourself.","Good direction. Support your answer with a short example and result."]],
  ["What is one strength you would bring to our team?",["I'm adaptable. In a recent project, I learned a new editing workflow to help the team meet a deadline.","I'm hardworking and always do my best.","I communicate well and make sure everyone understands their role."],["A specific example makes your strength credible.","Positive, but quite general. Add an example that demonstrates this strength.","Good connection to teamwork. Mention a result if you can."]],
  ["Do you have any questions for us?",["What would success look like for someone in this role during the first three months?","No, I think that's all.","Could you tell me more about the team's current priorities?"],["Excellent question. It shows curiosity and preparation.","Use this moment to show interest. Ask about the role or team.","Thoughtful question that invites a useful conversation."]]
 ]},
 presentation:{title:"Audience Member",qs:[
  ["Can you summarize the main benefit of your idea?",["It makes the process simpler and helps the team save time.","There are many benefits and it depends.","It helps us focus resources on the tasks that create the most value."],["Concise and benefit-focused.","Lead with your strongest benefit before adding context.","Clear and purposeful. Add a supporting example."]],
  ["What makes you confident this approach will work?",["We identified the challenge and tested the idea on a small scale.","Because I believe it's a good idea.","We have a clear plan, milestones, and a way to review results."],["Good reasoning. Evidence strengthens your point.","Explain what led you to this conclusion.","Strong answer. A clear process builds credibility."]],
  ["What if the audience disagrees with your proposal?",["I'd listen to their concerns and adjust if the evidence supports it.","I'd explain again until they understand.","I'd ask which part concerns them most so we can discuss alternatives."],["Balanced and collaborative.","Acknowledge their perspective before explaining your reasoning.","Excellent. A focused question keeps discussion constructive."]]
 ]},
 networking:{title:"Event Attendee",qs:[
  ["Hi! What brings you to this event?",["I'm here to learn about the industry and meet people working on interesting projects.","Just looking around.","I'm exploring new opportunities and hoping to exchange ideas."],["Friendly and clear.","Share one specific interest to help the other person connect.","Good response. It gives the other person a way to continue."]],
  ["What kind of projects interest you?",["Creative projects where communication and teamwork are important.","A lot of different things.","Projects that turn ideas into something useful for people."],["Specific enough to create a connection.","Choose one interest to make your answer easier to respond to.","Thoughtful answer. Give an example if the conversation continues."]],
  ["Would you like to stay connected?",["Absolutely. I'd love to connect and continue exchanging ideas.","Sure, maybe sometime.","Yes, thank you. What's the best way to stay in touch?"],["Warm and confident.","Suggest a next step to make the connection intentional.","Polite and proactive."]]
 ]},
 conflict:{title:"Team Member",qs:[
  ["The project update was late. Can you explain what happened?",["I understand the delay affected the team. I had a challenge and should have communicated earlier.","It wasn't really my fault.","I ran into an issue. I should have flagged it sooner, and here's how I'll get back on track."],["You acknowledge the impact and take responsibility.","Focus on what you can clarify or improve rather than assigning blame.","Constructive and accountable."]],
  ["How can we prevent this from happening again?",["I'll share progress earlier and raise blockers as soon as I notice them.","I'll just try to work faster.","Could we agree on a short check-in before the deadline?"],["Good action point. Make the timing more specific.","Suggest a communication habit, not only a faster pace.","Collaborative and practical."]],
  ["Is there anything you need from me?",["A quick check-in on priorities would help me flag risks sooner.","No, everything is fine.","It would help to agree which task takes priority if timelines overlap."],["Clear request.","Ask for one specific thing that would help.","Specific and collaborative."]]
 ]}
};
document.querySelectorAll(".scenario").forEach(b=>b.addEventListener("click",()=>{
 document.querySelectorAll(".scenario").forEach(x=>x.classList.remove("selected"));b.classList.add("selected");demoScenario=b.dataset.scenario;
}));
function addDemoMessage(text,who){const d=document.createElement("div");d.className="message "+who;d.textContent=text;$("sim-messages").appendChild(d);$("sim-messages").scrollTop=$("sim-messages").scrollHeight}
function renderDemoQuestion(){
 const q=demoScripts[demoScenario].qs[demoRound];$("sim-round").textContent=`ROUND ${demoRound+1} / 3`;$("sim-progress").style.width=(demoRound/3*100)+"%";addDemoMessage(q[0],"ai");$("sim-answers").innerHTML="";
 q[1].forEach((a,i)=>{const b=document.createElement("button");b.className="answer";b.textContent=String.fromCharCode(65+i)+". "+a;b.addEventListener("click",()=>chooseDemoAnswer(i));$("sim-answers").appendChild(b)});
}
function chooseDemoAnswer(i){
 const q=demoScripts[demoScenario].qs[demoRound];addDemoMessage(q[1][i],"user");addDemoMessage(q[2][i],"ai");demoScore += [88,62,94][i];$("sim-answers").innerHTML="";
 const b=document.createElement("button");b.className="btn";b.textContent=demoRound<2?"Lanjut →":"Lihat hasil latihan →";
 b.addEventListener("click",()=>{demoRound++;if(demoRound<3)renderDemoQuestion();else renderDemoResult()});$("sim-answers").appendChild(b);
}
function renderDemoResult(){
 const score=Math.round(demoScore/3);$("sim-progress").style.width="100%";$("sim-play").hidden=true;
 $("sim-result").hidden=false;$("sim-result").innerHTML=`<div class="eyebrow">YOUR SIMULATION DEBRIEF</div><h2>Good job showing up.</h2><div class="sample-score">${score}<small>PRACTICE SCORE</small></div><p class="mute">Kamu menyelesaikan tiga ronde ${demoScripts[demoScenario].title.toLowerCase()}. Latih jawaban yang lebih spesifik dengan struktur: poin utama, contoh, dan hasil.</p><div class="cta"><b>Next step</b><p class="mute" style="margin:6px 0 0">Pertahankan jawaban yang jelas, gunakan contoh nyata, dan beri jeda sebelum merespons.</p></div><button class="btn" id="sim-again">Coba lagi</button> <button class="btn ghost" id="sim-home">Kembali ke fitur</button><p class="prototype-note mute">Skor demonstrasi berdasarkan pilihan jawaban, bukan penilaian AI live.</p>`;
 $("sim-again").onclick=resetDemo;$("sim-home").onclick=()=>goScreen("s-dashboard");
}
function resetDemo(){$("sim-result").hidden=true;$("sim-play").hidden=false;$("sim-messages").innerHTML="";demoRound=0;demoScore=0;renderDemoQuestion()}
$("sim-start").addEventListener("click",()=>{
 $("sim-setup").hidden=true;$("sim-play").hidden=false;$("sim-result").hidden=true;$("sim-messages").innerHTML="";$("sim-title").textContent=demoScripts[demoScenario].title+" · "+$("sim-persona").value;demoRound=0;demoScore=0;renderDemoQuestion();
});
function coachReply(t){
 const x=t.toLowerCase();
 if(x.includes("tolak")||x.includes("menolak"))return "Kamu bisa mengatakan: “Terima kasih sudah mengajak/percaya kepadaku. Aku menghargainya, tetapi saat ini aku belum bisa mengambil hal tersebut. Semoga kamu mengerti.” Sampaikan dengan hangat, jelas, dan tidak perlu terlalu banyak meminta maaf.";
 if(x.includes("perkenal")||x.includes("introduc"))return "Coba struktur singkat ini: “Halo, saya [Nama]. Saat ini saya [peran/kegiatan]. Saya tertarik pada [bidang] dan pernah mengerjakan [pengalaman/proyek]. Senang bisa berkenalan dengan Anda.” Usahakan sekitar 20–30 detik.";
 if(x.includes("feedback"))return "Kamu bisa bertanya: “Saya ingin meminta masukan mengenai [tugas/proyek]. Menurut Anda, bagian mana yang sudah berjalan baik dan apa satu hal yang bisa saya tingkatkan?” Pertanyaan spesifik akan memudahkan lawan bicara memberi masukan.";
 return "Mulailah dengan menyampaikan poin utama, berikan satu alasan atau contoh yang mendukung, lalu tutup dengan tujuan yang ingin kamu capai. Gunakan kalimat yang singkat, nada tenang, dan tetap menghargai lawan bicara.";
}
function sendCoachDemo(){
 const input=$("coach-input"),t=input.value.trim();if(!t)return;const box=$("coach-messages");
 const u=document.createElement("div");u.className="message user";u.textContent=t;box.appendChild(u);input.value="";
 const a=document.createElement("div");a.className="message ai";a.textContent=coachReply(t);box.appendChild(a);box.scrollTop=box.scrollHeight;
}
$("coach-send").addEventListener("click",sendCoachDemo);
$("coach-input").addEventListener("keydown",e=>{if(e.key==="Enter")sendCoachDemo()});
document.querySelectorAll(".prompt").forEach(b=>b.addEventListener("click",()=>{$("coach-input").value=b.dataset.prompt;sendCoachDemo()}));


// Schedule Prep Kit: weather lookup, H-3 to H-1 plan, and browser reminder.
const eventDateInput=$('event-date');
if(eventDateInput){
 const todayLocal=()=>{const d=new Date();return new Date(d.getTime()-d.getTimezoneOffset()*60000).toISOString().slice(0,10)};
 eventDateInput.min=todayLocal();
}
$('schedule-back').addEventListener('click',()=>goScreen('s-dashboard'));
$('dash-schedule').addEventListener('click',()=>goScreen('s-schedule'));
let scheduleReminderInterval=null;
const pad=n=>String(n).padStart(2,'0');
const dateAt=(date, time)=>new Date(`${date}T${time}:00`);
const prettyDate=d=>new Intl.DateTimeFormat('id-ID',{weekday:'long',day:'numeric',month:'long',year:'numeric'}).format(d);
const escapeHtml=s=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function checklist(items){return items.map((x,i)=>`<label class="prep-check"><input type="checkbox"><span>${x}</span></label>`).join('')}
function prepTimeline(eventDate,type){
 const labels={interview:[['Susun 3 cerita pengalaman dengan metode STAR.','Latih perkenalan diri 30–60 detik dan alasan melamar.'],['Lakukan simulasi tanya-jawab interview.','Riset perusahaan, posisi, dan siapkan 2 pertanyaan untuk interviewer.'],['Review poin utama tanpa menghafal kata per kata.','Siapkan outfit, dokumen, rute, dan tidur cukup.']],presentation:[['Tentukan pesan utama dan susun alur pembukaan–isi–penutup.','Pastikan materi dan tujuan presentasi jelas.'],['Latihan presentasi dengan timer.','Simulasikan 3 pertanyaan audiens dan cek perangkat.'],['Review slide dan transisi.','Latihan pembukaan serta penutup, lalu istirahat.']],networking:[['Siapkan perkenalan singkat dan 2 topik obrolan.','Tentukan tujuan hadir dan profil orang yang ingin ditemui.'],['Latih membuka percakapan dan active listening.','Siapkan pertanyaan terbuka dan cara bertukar kontak.'],['Review perkenalan, cek detail acara, dan siapkan outfit.','Istirahat agar hadir dengan energi yang baik.']],meeting:[['Tentukan tujuan meeting dan 3 poin yang ingin disampaikan.','Baca ulang konteks dan dokumen pendukung.'],['Latih menyampaikan pendapat secara ringkas.','Antisipasi pertanyaan dan siapkan data penting.'],['Review agenda dan action points.','Cek perangkat, lokasi, dan waktu keberangkatan.']],other:[['Tentukan tujuan acara dan hal yang ingin kamu capai.','Siapkan perkenalan atau pesan utama yang relevan.'],['Latih skenario percakapan yang mungkin terjadi.','Siapkan kebutuhan dan konfirmasi detail acara.'],['Review persiapan, outfit, dan logistik.','Sisakan waktu untuk istirahat dan datang lebih awal.']]};
 const tasks=labels[type]||labels.other;let out='';
 for(let h=3;h>=1;h--){const d=new Date(eventDate);d.setDate(d.getDate()-h);out+=`<div class="timeline-item"><div class="timeline-day">H-${h}<small style="display:block;color:var(--mute);font-weight:500">${prettyDate(d)}</small></div><div><b>${h===3?'Build your foundation':h===2?'Practice & refine':'Final preparation'}</b><p>${tasks[3-h].join('<br>')}</p></div></div>`}
 return out;
}
async function getWeather(city,date){
 const geo=await fetch(`https://geocoding-api.open-meteo.com/v1/search?name=${encodeURIComponent(city)}&count=1&language=id&format=json`);
 if(!geo.ok)throw new Error('Layanan pencarian kota tidak dapat diakses.');
 const gj=await geo.json();if(!gj.results?.length)throw new Error('Kota tidak ditemukan. Coba masukkan nama kota yang lebih spesifik.');
 const place=gj.results[0],target=date.toISOString().slice(0,10),today=todayLocal();
 const wx=await fetch(`https://api.open-meteo.com/v1/forecast?latitude=${place.latitude}&longitude=${place.longitude}&daily=weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max,wind_speed_10m_max&timezone=auto&forecast_days=16`);
 if(!wx.ok)throw new Error('Prakiraan cuaca belum dapat dimuat.');
 const w=await wx.json(),idx=w.daily.time.indexOf(target);
 if(idx<0)return {place:`${place.name}${place.admin1?', '+place.admin1:''}`,available:false};
 const code=w.daily.weather_code[idx],rain=w.daily.precipitation_probability_max?.[idx]??0,max=w.daily.temperature_2m_max[idx],min=w.daily.temperature_2m_min[idx],wind=w.daily.wind_speed_10m_max?.[idx]??0;
 let desc='Cerah / berawan',icon='🌤️';if(code>=95){desc='Potensi badai petir';icon='⛈️'}else if(code>=80){desc='Hujan';icon='🌧️'}else if(code>=71){desc='Salju';icon='🌨️'}else if(code>=51){desc='Gerimis';icon='🌦️'}else if(code>=45){desc='Berkabut';icon='🌫️'}else if(code>=3){desc='Berawan';icon='☁️'}
 const outfit=[];
 if(max>=30)outfit.push('Pilih kemeja/blus atau bahan yang breathable agar tetap nyaman saat cuaca panas.');
 else if(min<=21)outfit.push('Bawa outer atau blazer ringan untuk suhu yang lebih sejuk.');
 else outfit.push('Pilih outfit berlapis ringan agar mudah menyesuaikan suhu.');
 if(rain>=40||code>=51)outfit.push('Siapkan payung lipat dan alas kaki yang tidak licin; pilih tas atau map tahan percikan air.');
 else outfit.push('Tetap siapkan opsi outer ringan jika berada di ruangan ber-AC.');
 if(wind>=25)outfit.push('Rapikan aksesori dan pilih outer yang tidak mudah tertiup angin.');
 outfit.push('Pastikan pakaian rapi, nyaman bergerak, dan sesuai tingkat formalitas acara.');
 return {place:`${place.name}${place.admin1?', '+place.admin1:''}`,available:true,desc,icon,min,max,rain,wind,outfit};
}
function reminderCheck(){
 const raw=localStorage.getItem('confyouSchedule');if(!raw)return;
 const data=JSON.parse(raw),event=dateAt(data.date,data.time),remind=new Date(event.getTime()-30*60000),now=new Date();
 if(now>=remind&&now<event&&!data.reminded){
  data.reminded=true;localStorage.setItem('confyouSchedule',JSON.stringify(data));
  $('quick-reset').hidden=false;
  if('Notification' in window&&Notification.permission==='granted')new Notification('ConfYou · Quick Reset',{body:`${data.name}: waktunya menyiapkan napas, postur, dan ekspresi. Acara dimulai 30 menit lagi.`});
  else alert(`ConfYou Quick Reset\n${data.name} dimulai 30 menit lagi. Yuk, lakukan napas, postur, dan ekspresi reset!`);
 }
 if(now>=event&&scheduleReminderInterval){clearInterval(scheduleReminderInterval);scheduleReminderInterval=null;}
}
function startReminder(){if(scheduleReminderInterval)clearInterval(scheduleReminderInterval);reminderCheck();scheduleReminderInterval=setInterval(reminderCheck,15000)}
$('schedule-form').addEventListener('submit',async e=>{
 e.preventDefault();const name=$('event-name').value.trim(),type=$('event-type').value,date=$('event-date').value,time=$('event-time').value,city=$('event-city').value.trim();
 const event=dateAt(date,time);if(Number.isNaN(event.getTime())||event<=new Date()){alert('Pilih tanggal dan waktu acara yang masih akan datang.');return;}
 const result=$('schedule-result');result.hidden=false;result.innerHTML='<div class="card"><b>Menyusun paket persiapan…</b><p class="mute">Sedang mengambil prakiraan cuaca untuk lokasi acara.</p><div class="scan"><i></i></div></div>';
 let weather;try{weather=await getWeather(city,event)}catch(err){weather={available:false,error:err.message,place:city}}
 const eventLabel=prettyDate(event);
 let weatherHtml=weather.available?`<div class="weather-summary"><span class="weather-icon">${weather.icon}</span><div><strong>${weather.min}°–${weather.max}°C · ${weather.desc}</strong><div class="mute" style="font-size:.82rem">${weather.place} · Peluang hujan ${weather.rain}% · Angin ${weather.wind} km/jam</div></div></div><h3>Outfit checklist</h3>${checklist(weather.outfit)}`:`<div class="schedule-notice">${weather.error||'Prakiraan untuk tanggal ini belum tersedia (prakiraan tersedia hingga 16 hari ke depan).'} Rekomendasi outfit umum: pilih pakaian sesuai formalitas acara, bawa outer ringan, dan siapkan payung lipat sebagai antisipasi.</div><h3>Outfit checklist</h3>${checklist(['Pilih outfit sesuai formalitas acara dan dress code.','Siapkan outer ringan untuk ruangan ber-AC.','Pilih alas kaki yang nyaman dan rapi.','Siapkan payung lipat dan tas untuk dokumen.','Setrika pakaian dan siapkan cadangan aksesori.'])}`;
 result.innerHTML=`<div class="card"><div class="schedule-result-head"><div><div class="eyebrow">YOUR PERSONAL PREP PLAN</div><h2>${escapeHtml(name)}</h2><p class="mute">${eventLabel} · ${time} · ${escapeHtml(city)}</p></div><span class="schedule-tag">${escapeHtml($('event-type').selectedOptions[0].text)}</span></div><div class="prep-section"><h3>01 · Outfit & weather</h3>${weatherHtml}</div><div class="prep-section"><h3>02 · Practice timeline</h3><div class="timeline">${prepTimeline(event,type)}</div></div><div class="prep-section"><h3>03 · Reminder 30 menit sebelumnya</h3><p class="mute">${prettyDate(new Date(event.getTime()-30*60000))} · ${pad(new Date(event.getTime()-30*60000).getHours())}:${pad(new Date(event.getTime()-30*60000).getMinutes())}</p><div class="schedule-notice" id="reminder-status">Pengingat akan muncul saat halaman ConfYou terbuka pada 30 menit sebelum acara. Izinkan notifikasi browser untuk mendapatkan notifikasi desktop.</div><button class="btn ghost" id="enable-notify">Aktifkan notifikasi browser</button></div><div class="schedule-actions"><button class="btn" id="show-reset">Coba Quick Reset sekarang</button><button class="btn ghost" id="new-schedule">Buat jadwal lain</button></div><p class="prototype-note mute">Jadwal disimpan di browser perangkat ini. Pengingat otomatis berjalan selama halaman ConfYou tetap terbuka; browser tidak dapat menjamin pengingat jika tab ditutup atau perangkat offline.</p></div>`;
 const stored={name,type,date,time,city,reminded:false};localStorage.setItem('confyouSchedule',JSON.stringify(stored));startReminder();
 $('enable-notify').onclick=async()=>{if(!('Notification'in window)){alert('Browser ini belum mendukung notifikasi.');return;}const perm=await Notification.requestPermission();$('reminder-status').textContent=perm==='granted'?'Notifikasi browser aktif. ConfYou akan mengirim pengingat saat halaman terbuka.':'Izin notifikasi belum diberikan. Pengingat tetap dapat muncul sebagai pesan di halaman saat halaman terbuka.'};
 $('show-reset').onclick=()=>{$('quick-reset').hidden=false;$('quick-reset').scrollIntoView({behavior:'smooth',block:'center'})};
 $('new-schedule').onclick=()=>{$('schedule-result').hidden=true;$('schedule-form').scrollIntoView({behavior:'smooth',block:'start'})};
});
$('reset-done').addEventListener('click',()=>{$('quick-reset').innerHTML='<div class="eyebrow">QUICK RESET COMPLETE</div><h2>You’ve got this. ✨</h2><p class="mute">Napas lebih tenang, postur siap, dan ekspresi lebih rileks. Saatnya tampil dengan percaya diri.</p>'});
// Resume the local reminder after a refresh while the event is still upcoming.
if(localStorage.getItem('confyouSchedule')){try{startReminder()}catch(e){console.warn('Reminder could not be restored',e)}}
