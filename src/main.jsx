import React, { useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { HardHat, ScanLine, ScanEye, Layers3, Flame, Cloud, Upload, Image as ImageIcon, Video, Maximize2, Check, ShieldCheck, ShieldAlert, Clock3, ChevronRight, Eye, EyeOff, LoaderCircle, Monitor, Utensils, Droplet } from 'lucide-react';
import { detectFrame } from './detect';
import './style.css';

// 样例只提供媒体地址、标题和类型。检测框和计数均由当前帧的实际推理结果生成。
const helmetSamples = [
  ['workshop', '设备间巡检', '室内监控'],
  ['cutting', '切割作业', '工地现场'],
  ['street', '公交站街景', '街景对照'],
  ['reference', '工地示例合辑', '原图含英文标注'],
].map(([id, title, info]) => ({id, title, info, url: './samples/'+id+'.jpg', type:'image', sample:true}));
const fireSamples = [
  {id:'fire-frame',title:'车辆起火',info:'火焰与烟雾同帧',type:'image',url:'./samples/fire-frame.jpg',sample:true},
  {id:'vehicle-fire',title:'现场视频',info:'6 秒实拍片段',type:'video',url:'./samples/vehicle-fire.mp4',poster:'./samples/fire-frame.jpg',sample:true},
  {...helmetSamples[2], info:'无火场景对照'},
];
const plateSamples = [
  ['pasta','贝壳意面','训练样图 · 剩菜和酱汁'],
  ['red-sauce','红酱餐盘','新样图 · 未参与训练'],
  ['beans','豆类剩菜','验证样图 · 未参与训练'],
  ['salad','蔬菜沙拉','训练样图 · 固体剩菜'],
  ['traces','少量碎屑','训练样图 · 微小残渣'],
].map(([id,title,info])=>({id:'plate-'+id,title,info,url:'./samples/plate-'+id+'.jpg',type:'image',sample:true}));

const modes = {
  helmet: {title:'安全帽检测', description:'查看画面中的安全帽佩戴情况，复核疑似未佩戴的目标。', model:'YOLOv8s · PPE', samples:helmetSamples, classes:['hardhat','no-hardhat'], icons:[ShieldCheck,ShieldAlert]},
  fire: {title:'火焰与烟雾', description:'查看画面中疑似火焰和烟雾的位置，可播放视频逐帧复核。', model:'YOLOv8n · Fire / Smoke', samples:fireSamples, classes:['fire','smoke'], icons:[Flame,Cloud]},
  plate: {title:'光盘识别', description:'绿色标出固体剩菜，橙色标出酱汁。选择样图或上传餐盘俯拍图，可关闭标注对照原图。', model:'YOLOv8 · 餐盘双类微调', samples:plateSamples, classes:['leftover_food','sauce'], icons:[Utensils,Droplet]},
};
// 后端返回稳定的英文标签，界面在这里统一转换为中文和颜色。
const names = {hardhat:'已戴安全帽', 'no-hardhat':'疑似未戴', fire:'火焰', smoke:'烟雾', leftover_food:'固体剩菜', sauce:'酱汁'};
const tones = {hardhat:'green','no-hardhat':'red',fire:'flame',smoke:'smoke',leftover_food:'green',sauce:'flame'};
const modeFromURL=()=>{
  const mode=new URLSearchParams(location.search).get('mode');
  return Object.hasOwn(modes,mode)?mode:'helmet';
};
const percent = v => Math.round(v * 100) + '%';
const regionColors = {leftover_food:'#17af82', sauce:'#f68a32'};

function FoodOverlay({entries,chosen}) {
  return <svg className="food-overlay" viewBox="0 0 1000 1000" preserveAspectRatio="none" aria-hidden="true">
    {entries.map((entry,i)=>{
      const path=entry.rings.map(ring=>ring.map(([x,y],n)=>(n?'L':'M')+(x*1000).toFixed(2)+' '+(y*1000).toFixed(2)).join('')+'Z').join('');
      return <path key={i} d={path} fill={regionColors[entry.label]} fillOpacity={chosen === i ? 0.55 : 0.32} fillRule="evenodd"
        stroke={chosen===i?'white':regionColors[entry.label]} strokeWidth={chosen===i?3:1.7} vectorEffect="non-scaling-stroke"
        opacity={chosen !== null && chosen !== i ? 0.2 : 1}/>;
    })}
  </svg>;
}

function App() {
  const [mode,setMode] = useState(modeFromURL);
  const config=modes[mode], samples=config.samples;
  const [source,setSource] = useState(()=>modes[modeFromURL()].samples[0]);
  // 更新可分享的模式 URL。内置示例随任务切换，用户上传的文件可以留在原处，交给另一模型重新分析。
  function changeMode(next) {
    if (next===mode) return;
    const url=new URL(location.href);
    url.searchParams.set('mode',next); history.replaceState(null,'',url);
    setSource(current=>current.sample?modes[next].samples[0]:current);
    setMode(next);setFileError('');
  }
  useEffect(()=>{document.title=config.title+' · 视觉工作台';},[config]);
  const [fileError,setFileError] = useState('');
  const input = useRef(null);
  // 上传文件通过临时 blob URL 预览；离开素材时释放这个引用，使浏览器可以回收占用的内存。
  useEffect(() => () => { if (!source.sample) URL.revokeObjectURL(source.url); }, [source]);
  function upload(file) {
    if (!file) return;
    const type = file.type.split('/')[0];
    if (!['image','video'].includes(type)) { setFileError('请选择浏览器支持的图片或视频文件。'); return; }
    setFileError('');
    const url = URL.createObjectURL(file);
    setSource({id:url, title:file.name, info:'本地文件', url, type});
  }
  return <>
    <header className="top"><div className="top-inner">
      <div className="brand"><span className="brand-icon"><HardHat size={23}/></span>安全视觉<span className="brand-slash">/</span><span className="brand-sub">检测工作台</span></div>
      <div className="local"><i/> {['localhost', '127.0.0.1', '[::1]'].includes(location.hostname) ? '本地运行' : '服务器处理图像帧'}</div>
    </div></header>
    <main className="page">
      <nav className="modes" aria-label="检测模式">
        <button aria-pressed={mode==='helmet'} onClick={()=>changeMode('helmet')}><HardHat size={15}/>安全帽检测</button>
        <button aria-pressed={mode==='fire'} onClick={()=>changeMode('fire')}><Flame size={15}/>火焰与烟雾</button>
        <button aria-pressed={mode==='plate'} onClick={()=>changeMode('plate')}><Utensils size={15}/>光盘识别</button>
      </nav>
      <div className="intro"><div><h1>{config.title}</h1><p>{config.description}</p></div>
        <button className="upload" onClick={()=>input.current?.click()}><Upload size={17}/>上传图片或视频</button>
        <input className="sr" ref={input} type="file" accept="image/*,video/*" aria-label="选择图片或视频" onChange={e=>{upload(e.target.files?.[0]);e.target.value='';}}/>
      </div>
      {fileError && <p className="error" role="alert">{fileError}</p>}
      {/* 模式或素材变化时重新挂载工作区，清除上一轮的框、选中项和未完成的请求。 */}
      <Workspace key={mode+source.id} source={source} mode={mode}/>
      <section className="samples" aria-labelledby="sample-title"><h2 id="sample-title"><Layers3 size={18}/>示例素材</h2>
        <div className="sample-grid">{samples.map(s=><button key={s.id} aria-pressed={source.id===s.id} className={'sample '+(source.id===s.id?'active':'')} onClick={()=>{setFileError('');setSource(s);}}>
          <img src={s.poster || s.url} alt=""/><span><strong>{s.title}</strong><small>{s.info}</small></span>{source.id===s.id?<Check className="sample-end" size={16}/>:<ChevronRight className="sample-end muted" size={16}/>}
        </button>)}</div>
      </section>
    </main>
  </>;
}

/** 显示一份素材在一个模型下的检测会话。请求生命周期、播放器事件和选中框都属于这次会话。 */
function Workspace({source, mode}) {
  const config=modes[mode];
  const media=useRef(null), viewer=useRef(null);
  const [ready,setReady]=useState(false), [size,setSize]=useState([0,0]);
  const [result,setResult]=useState(null), [error,setError]=useState('');
  const [show,setShow]=useState(true), [chosen,setChosen]=useState(null);
  const isVideo=source.type==='video';
  const [enlarged,setEnlarged]=useState(false);
  useEffect(()=>{
    const sync=()=>setEnlarged(document.fullscreenElement===viewer.current);
    document.addEventListener('fullscreenchange',sync);
    return ()=>document.removeEventListener('fullscreenchange',sync);
  },[]);
  useEffect(()=>{
    if (!ready) return;
    const element=media.current, controller=new AbortController();
    // 每次最多等待一个检测请求。期间收到多个播放事件时，用 again 合并成一次补测。
    let running=false, again=false, timer;
    const run=async()=>{
      if (controller.signal.aborted) return;
      clearTimeout(timer);
      if (running) { again=true; return; }
      running=true;
      try {
        // 记录采样时刻。播放中展示最近完成的帧；暂停后仅接受与当前时间相差小于 0.1 秒的结果。
        const generationTime=element.currentTime;
        const data=await detectFrame(element,source,mode,controller.signal);
        if (data && !controller.signal.aborted && (!isVideo || !element.seeking && (!element.paused || Math.abs(element.currentTime-generationTime)<0.1))) {
          setResult(data); setError('');
          // 本页没有跨帧跟踪 ID；下一帧的第 i 个框可能换了目标，因此清除上一帧的选中项。
          if (isVideo) setChosen(null);
        }
      } catch(e) { if (!controller.signal.aborted) setError(e.message || '检测服务连接失败。'); }
      finally {
        running=false;
        if (!controller.signal.aborted && (again || (isVideo && !element.paused && !element.ended))) {
          // 普通播放在上一次检测结束后再等 180ms 抽取新帧；若已收到补测请求则立即执行。
          timer=setTimeout(run,again?0:180); again=false;
        }
      }
    };
    // 拖动时先清掉旧位置的框；seeked 再检测新位置。暂停和结束时也补测最终停留的帧。
    const seeking=()=>{setResult(null);setChosen(null);};
    run();
    if (isVideo) {
      for (const event of ['play','seeked','pause','ended']) element.addEventListener(event,run);
      element.addEventListener('seeking',seeking);
    }
    return ()=>{
      // 关闭会话时取消请求、定时器及事件监听，避免旧视频的结果更新新画面。
      controller.abort();clearTimeout(timer);
      for (const event of ['play','seeked','pause','ended']) element.removeEventListener(event,run);
      element.removeEventListener('seeking',seeking);
    };
  },[ready,source,isVideo,mode]);
  // 媒体就绪后用原始宽高布置画面与叠加层，使两者共享同一坐标系。
  function loaded() {
    const el=media.current;setSize([el.videoWidth||el.naturalWidth,el.videoHeight||el.naturalHeight]);setReady(true);
  }
  const entries=result?.detections || [];
  function select(i) { setShow(true);setChosen(chosen===i?null:i); }
  return <div className="workspace">
    <section className="panel preview" ref={viewer}>
      <div className="panel-head"><h2><ScanLine size={19}/>检测画面</h2>
        <div className="tools"><button className="toggle" aria-pressed={show} onClick={()=>setShow(!show)}>{show?<Eye size={15}/>:<EyeOff size={15}/>}显示标注</button>
        <button className="iconbtn" title={enlarged?'退出全屏':'全屏查看'} aria-label={enlarged?'退出全屏':'全屏查看'} onClick={async()=>{try { if(document.fullscreenElement) await document.exitFullscreen(); else await viewer.current.requestFullscreen(); } catch {setError('当前浏览器无法进入全屏。');}}}><Maximize2 size={16}/></button></div>
      </div>
      <div className="stage">
        <div className="fit" style={{'--ratio':size[0]?size[0]/size[1]:1}}>
          {isVideo?<video ref={media} src={source.url} controls playsInline onLoadedData={loaded} onError={()=>setError('浏览器无法播放此视频，请尝试 MP4（H.264）。')}/>:<img ref={media} src={source.url} onLoad={loaded} alt={source.title} onError={()=>setError('无法显示这张图片。')}/>}
          {show && mode==='plate' && <FoodOverlay entries={entries} chosen={chosen}/>}
          {show && mode!=='plate' && entries.map((d,i)=>{
            // box 为 [左, 上, 右, 下]，按画面宽高归一化。CSS 用左、上定位，用右减左、下减上计算框的尺寸。
            const [x,y,r,b]=d.box;
            return <div key={i} aria-hidden="true" className={'bbox '+tones[d.label]+(chosen===i?' picked':'')+(chosen!==null&&chosen!==i?' dim':'')} style={{left:percentRaw(x),top:percentRaw(y),width:percentRaw(r-x),height:percentRaw(b-y)}}>
              <span className={(y<0.1?'below ':'')+(x>.65?'right':'')}>{names[d.label]} {percent(d.score)}</span></div>;
          })}
        </div>
      </div>
      <div className="caption"><div>{isVideo?<Video size={16}/>:<ImageIcon size={16}/>}<strong>{source.title}</strong></div><span>{size[0]?size.join(' × '):'…'}</span></div>
    </section>
    <aside className="panel results">
      <div className="panel-head"><h2><ScanEye size={19}/>检测结果</h2></div>
      <div className="results-body">
        {/* 数量按当前帧、当前类别统计。等待检测显示破折号，已分析但没有匹配框才显示 0。 */}
        <div className="counts">{config.classes.map((label,i)=>{
          const Icon=config.icons[i];return <div key={label} className={'count '+tones[label]}><Icon size={17}/><b>{result?entries.filter(d=>d.label===label).length:'—'}</b><span>{names[label]}</span></div>;
        })}</div>
        {mode==='plate' && result && <p className="plate-verdict" role="status">{entries.length
          ? '标注区域合计占整幅画面 '+(result.frameCoverage*100).toFixed(1)+'%。'
          : '未检出明显剩菜或酱汁，细小残渣需看原图确认。'}</p>}
        <div className="list-title"><h3>{mode==='plate'?'餐盘区域':'画面目标'}</h3><span>{result?(mode==='plate'?'模型置信度':entries.length+' 个目标'):'等待检测'}</span></div>
        {error && <p className="error" role="alert">{error}</p>}
        {!error && !result && <p className="empty" role="status"><LoaderCircle size={16} className="spin"/>正在分析画面…</p>}
        {result && !entries.length && mode!=='plate' && <p className="empty">{mode==='fire'?'当前画面未检出火焰或烟雾。':'当前画面未检出可判断的头部。'}</p>}
        <div className="detections">{entries.map((d,i)=><button key={i} aria-pressed={chosen===i} aria-label={'目标 '+(i+1)+' '+names[d.label]} className={'row '+(chosen===i?'selected':'')} onClick={()=>select(i)}>
          <i className={'dot '+tones[d.label]+'-dot'} style={mode==='plate'?{backgroundColor:regionColors[d.label]}:undefined}/><span>{names[d.label]}</span><small>{percent(d.score)}</small>
        </button>)}</div>
      </div>
      <div className="meta"><span><Monitor size={14}/>模型<b>{config.model}</b></span><span><Clock3 size={14}/>单帧检测<b>{result?result.elapsedMs+' ms':'—'}</b></span></div>
    </aside>
  </div>;
}
const percentRaw=n=>(n*100)+'%';
createRoot(document.getElementById('root')).render(<App/>);
