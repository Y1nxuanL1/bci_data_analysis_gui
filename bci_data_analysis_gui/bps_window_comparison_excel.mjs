import fs from 'node:fs/promises';
import {Workbook,SpreadsheetFile} from '@oai/artifact-tool';
const src=JSON.parse(await fs.readFile(process.argv[2],'utf8')),out=process.argv[3],wb=Workbook.create();let tableIndex=0;
function col(n){let s='';while(n){n--;s=String.fromCharCode(65+n%26)+s;n=Math.floor(n/26);}return s;}
function table(name,rows,width=19){const sh=wb.worksheets.add(name),n=rows.length,end=col(rows[0].length);sh.showGridLines=false;
 const a=sh.getRange(`A1:${end}${n}`);a.values=rows.map(r=>r.map(v=>v===null||v===undefined?'n.a.':v));a.format.font={name:'Microsoft YaHei',size:11,color:'#18232E'};a.format.rowHeight=26;a.format.columnWidth=width;
 const h=sh.getRange(`A1:${end}1`);h.format.fill='#24496B';h.format.font={bold:true,color:'#FFFFFF'};h.format.wrapText=true;h.format.rowHeight=64;h.format.horizontalAlignment='center';
 sh.freezePanes.freezeRows(1);sh.freezePanes.freezeColumns(5);sh.tables.add(`A1:${end}${n}`,true,'WindowCompare'+tableIndex++);return sh;}
const keys=['plot_id','date','task','run','control','metric','grid','dwell_s','nearby_assist','ttt_median_s',
 ...src.methods.flatMap(m=>['median','q1','q3','peak','windows'].map(k=>m.id+'_'+k)),
 ...src.methods.slice(1).map(m=>m.id+'_vs_M1'),'wall_span_seconds','active_seconds','run_status','config_key','run_folder','pooled_data'];
const labels=['图编号','日期','任务','Run','控制方式','BPS 口径','Grid','Dwell (s)','邻近目标辅助','TTT 中位数 (s)',
 ...src.methods.map(m=>({M1:'M1 60s有效',M2:'M2 60s自然',M3:'M3 30s有效',M4:'M4 60s acquire'})[m.id]).flatMap(m=>[m+' 中位数',m+' Q1',m+' Q3',m+' 峰值',m+' 窗口数']),
 ...src.methods.slice(1).map(m=>m.id+' 中位数相对 M1'),'自然观察时长 (s)','累计有效时长 (s)','数据状态','配置对应键','原始 run 目录','逐窗口数据目录'];
const sh=table('逐run比较',[labels,...src.rows.map(r=>keys.map(k=>r[k]))]);
for(let i=0;i<src.rows.length;i++){
 const row=i+2,r=src.rows[i],color=r.control==='BCI'?'#0072B2':r.control==='Joystick'?'#D55E00':'#777777';
 sh.getRange(`A${row}:E${row}`).format.font={bold:true,color};
 for(const [key,other] of src.methods.slice(1).map(m=>[m.id+'_vs_M1',m.id+'_median'])){
  const base=col(keys.indexOf('M1_median')+1),target=col(keys.indexOf(other)+1),cell=col(keys.indexOf(key)+1)+row;
  sh.getRange(cell).formulas=[[`=IF(AND(ISNUMBER(${base}${row}),ISNUMBER(${target}${row}),${base}${row}<>0),${target}${row}/${base}${row}-1,"n.a.")`]];
 }
}
for(let j=0;j<keys.length;j++){
 const k=keys[j],c=col(j+1),r=sh.getRange(`${c}2:${c}${src.rows.length+1}`);
 if(k==='run')r.setNumberFormat('000');else if(k==='plot_id')r.setNumberFormat('00');
 else if(k==='date'){r.values=src.rows.map(v=>[(Date.parse(v.date+'T00:00:00Z')-Date.UTC(1899,11,30))/86400000]);r.setNumberFormat('yyyy-mm-dd');}
 else if(k.includes('vs_M1'))r.setNumberFormat('0.0%');else if(/median|q1|q3|peak|seconds|dwell/.test(k))r.setNumberFormat('0.000');
 if(/folder|pooled|config_key/.test(k))sh.getRange(`${c}1:${c}${src.rows.length+1}`).format.columnWidth=70;
}
const m=table('方法与范围',[['项目','定义'],...src.methods.map(x=>[x.id,x.label]),
 ['范围',src.scope],['自然时间范围',src.wall_method],['短 run',src.methods.length>3?'M1/M2/M3：整run不足相应窗口时用完整观察时长折算。M4：整run不足60s时，每次acquire按当时累计有效时长折算。长run均跳过开头不足窗。':'只有整个已验证 run 不足相应窗口时，使用完整有效观察时长折算；长 run 从窗口长度开始，无开头不完整窗口。'],
 ['时间边界','窗口 (起点,终点]：只计已完成结果，不使用未来结果；不跨 run、缺失 trial 或无效时间段。'],
 ['TTT','各方法的原始 trial、TTT 和成功率相同。TTT 每 trial 计一次，含 dwell，不重复取滚动窗口。'],
 ['误差线','中位数与 IQR；星号为窗口峰值。窗口重叠，IQR 不表示置信区间。'],
 ['CO8 Fitts','Fitts 保留成功 trial 的 movement-time 分母，仅窗口成员随时间轴变化；不能解释成自然时间净输出率。'],
 ['比较说明','M2 同时改变观察分母和窗口采样点；各方法中位数的比值不等于固定的有效时间占比。M3窗口更短，峰值/波动可能更大，须看实际结果。'],
 ...(src.methods.length>3 ? [['M4 acquire 采样','每次成功 acquire 时向前60s有效尝试时间。长run只输出累计有效时间>=60s的成功事件；仅整run<60s时，每次acquire按当时实际累计有效时间折算。失败耗时保留，但失败不触发输出。不额外添加最后一次失败的采样点。事件采样的中位数不等于等时间采样的中位数。']] : []),
 ['生产默认','本次为独立试算，原报告默认仍为 M1。各 run 输入与窗口数据见逐run比较中的原始目录和缓存目录。']
 ],90);const n=13+(src.methods.length>3?2:0);m.getRange(`A1:A${n}`).format.columnWidth=26;m.getRange(`B1:B${n}`).format.columnWidth=120;m.getRange(`A2:B${n}`).format.wrapText=true;m.getRange(`A2:B${n}`).format.rowHeight=68;m.getRange(`A${src.methods.length+3}:B${src.methods.length+3}`).format.rowHeight=180;
await wb.recalculate();
for(const [sheetName,range,tag] of [['逐run比较','A1:O10','preview'],['方法与范围','A1:B9','methods_preview']]){
 const image=await wb.render({sheetName,range,scale:1,format:'png'});await fs.writeFile(out.replace(/\.xlsx$/,'_'+tag+'.png'),new Uint8Array(await image.arrayBuffer()));
}
console.log(JSON.stringify(await wb.inspect({kind:'table',range:"'逐run比较'!K2:AA4",include:'values',tableMaxRows:3,tableMaxCols:17})));
const file=await SpreadsheetFile.exportXlsx(wb);await file.save(out);
