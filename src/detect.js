/**
 * 图片检测与视频抽帧共用此入口。media 是已加载的 img 或 video 元素，
 * source 描述素材来源，mode 是用户选择的检测任务，signal 用于在切换素材时取消请求。
 * 成功返回本帧的 detections 和 elapsedMs。尚未取得有效像素尺寸时返回 null。
 */
export async function detectFrame(media, source, mode, signal) {
  let body;
  if (source.sample && source.type === 'image') {
    // 内置图片本身是 JPEG。直接发送源文件，可以避开浏览器的二次有损编码。
    const file = await fetch(source.url, { signal });
    if (!file.ok) throw Error('样例文件加载失败。');
    body = await file.blob();
  } else {
    // 视频读取当前帧的原生尺寸，图片读取解码后的尺寸，两者都与页面上的 CSS 显示尺寸无关。
    const w = media.videoWidth || media.naturalWidth;
    const h = media.videoHeight || media.naturalHeight;
    if (!w || !h) return null;
    const canvas = document.createElement('canvas');
    // 浏览器侧只限制传输长边（1440px），保持宽高比。服务端再按所选模型的要求补边、缩放。
    const scale = Math.min(1, 1440 / Math.max(w, h));
    canvas.width = Math.max(1, Math.round(w * scale));
    canvas.height = Math.max(1, Math.round(h * scale));
    // drawImage 对 video 截取此刻的画面。每次请求只发送这一帧，播放与文件读取都在浏览器内完成。
    canvas.getContext('2d').drawImage(media, 0, 0, canvas.width, canvas.height);
    body = await new Promise(resolve => canvas.toBlob(resolve, 'image/jpeg', 0.93));
    if (!body) throw Error('无法读取这一帧。');
  }
  // mode 通过查询参数指定权重，JPEG 二进制放在请求体里。服务端响应中每个框携带 label、score、box。
  const res = await fetch('./api/detect?mode=' + encodeURIComponent(mode), { method: 'POST', headers: { 'Content-Type': 'image/jpeg' }, signal, body });
  const data = await res.json();
  if (!res.ok) throw Error(data.error || '检测失败。');
  return data;
}
