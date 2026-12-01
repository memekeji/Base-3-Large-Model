import torch
import time
import os
import base64
import argparse
import json
import logging
import subprocess
from unicodedata import name as unicode_name
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

from fastapi import FastAPI, Query, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel, Field
import uvicorn

from trivita.api.video import OUTPUT_DIR, encode_mp4
from trivita.api.audio import AMBIENCE, dialogue_speed, mux_audio, scene_sound, synthesize_dialogue
from trivita.model.checkpoint import load_model as load_checkpoint

app = FastAPI(title="视频生成演示")
model = None
text_encoder = None
device_str = "cpu"
ROOT = Path(__file__).resolve().parent
STUDENT_RUNTIME = ROOT / "checkpoints_reference_ltx" / "runtime" / "Scripts" / "python.exe"
ltx_workbench_enabled = False
gpu_lock = Lock()

HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>视频生成工作台</title>
<link rel="icon" href="data:,">
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:'Segoe UI',system-ui,sans-serif;background:linear-gradient(135deg,#e8f0fe,#f0f4ff);min-height:100vh;display:flex;flex-direction:column;align-items:center;padding:20px}
.header{text-align:center;margin-bottom:24px}
.header h1{font-size:28px;color:#1a237e;font-weight:700}
.controls{background:#fff;border-radius:16px;padding:20px 28px;box-shadow:0 2px 16px rgba(26,35,126,0.08);display:flex;gap:16px;align-items:center;flex-wrap:wrap;justify-content:center;margin-bottom:20px}
.controls label{font-size:13px;color:#555;font-weight:600}
.controls input[type=range],.controls input[type=text],.controls textarea{padding:6px 10px;border:1.5px solid #c5cae9;border-radius:8px;font:inherit;color:#333;background:#fafbff;max-width:100%}
.controls textarea{display:block;width:260px;resize:vertical}
.controls :focus-visible{outline:2px solid #3949ab;outline-offset:2px}
.controls label{max-width:100%}
.mode-note{color:#3c4d88;font-size:14px;text-align:center;max-width:65ch;margin-bottom:16px}
.btn{background:linear-gradient(135deg,#3949ab,#5c6bc0);color:#fff;border:none;padding:10px 28px;border-radius:10px;font-size:15px;font-weight:600;cursor:pointer;transition:all 0.2s;box-shadow:0 4px 12px rgba(57,73,171,0.25)}
.btn:hover{transform:translateY(-1px);box-shadow:0 6px 18px rgba(57,73,171,0.35)}
.btn:active{transform:translateY(0)}
.btn:disabled{opacity:0.5;cursor:not-allowed;transform:none}
.status{margin:8px 0;font-size:13px;color:#666;min-height:20px}
.status.ok{color:#2e7d32}
.status.err{color:#c62828}
.viewer{width:min(100%,800px);background:#fff;border-radius:16px;padding:16px;box-shadow:0 2px 16px rgba(26,35,126,0.08);text-align:center}
.viewer canvas,.viewer video{width:100%;border-radius:8px}
.info-bar{display:flex;gap:8px;flex-wrap:wrap;justify-content:center;margin-top:12px;font-size:12px;color:#45537a}
.info-bar span{background:#f0f2ff;padding:4px 12px;border-radius:6px}
.result-prompt{margin-top:12px;color:#45537a;font-size:14px;text-align:left;overflow-wrap:anywhere}
</style>
</head>
<body>
<div class="header">
  <h1>视频生成工作台</h1>
</div>
<div class="controls">
  <label>英文提示词 <input type="text" id="prompt" maxlength="1000" style="width:260px"></label>
  <label>对白（可选，中英文）<textarea id="dialogue" rows="2" maxlength="160"></textarea></label>
  <label><input type="checkbox" id="ambience" checked> 自动环境音</label>
  <label>种子 <input type="range" id="seed" min="0" max="9999" value="42" style="width:100px"><span id="seed_val">42</span></label>
  <button class="btn" id="gen_btn" onclick="generate()" disabled>生成视频</button>
</div>
<p id="mode_note" class="mode-note">720P · 24 FPS · 10 秒 · LTX 浮点画质基线 · Kokoro 中英配音</p>
<div class="status" id="status" role="status"></div>
<div class="viewer">
  <canvas id="canvas" width="640" height="384"></canvas>
  <div class="info-bar">
    <span id="info_frames">帧: -</span>
    <span id="info_time">耗时: -</span>
    <span id="info_fps">FPS: -</span>
    <span id="info_device">设备: -</span>
    <span id="info_model">生成模型: -</span>
    <span id="info_audio">音轨: -</span>
  </div>
  <p id="result_prompt" class="result-prompt" hidden></p>
</div>

<script>
let timer=null,idx=0,frames=[],fps=8;
const canvas=document.getElementById('canvas');
const ctx=canvas.getContext('2d');

document.getElementById('seed').addEventListener('input',function(){
  document.getElementById('seed_val').textContent=this.value;
});
function setStatus(msg,cls){
  const el=document.getElementById('status');
  el.textContent=msg;el.className='status '+(cls||'');
}

function playCanvasFrames(frameData,width,height){
  canvas.style.display='block';
  canvas.width=width;
  canvas.height=height;
  frames=frameData||[];
  idx=0;
  if(timer){clearInterval(timer);timer=null;}
  if(frames.length===0){return;}
  Promise.all(frames.map(function(b64){
    return new Promise(function(resolve){
      const img=new Image();
      img.onload=function(){resolve(img);};
      img.src='data:image/jpeg;base64,'+b64;
    });
  })).then(function(loadedImgs){
    function draw(){
      const img=loadedImgs[idx];
      ctx.clearRect(0,0,canvas.width,canvas.height);
      ctx.drawImage(img,0,0,canvas.width,canvas.height);
      idx=(idx+1)%loadedImgs.length;
    }
    draw();
    timer=setInterval(draw,1000/fps);
  });
}

async function generate(){
  const gen_btn=document.getElementById('gen_btn');
  const rawPrompt=document.getElementById('prompt').value.trim();
  if(!rawPrompt){setStatus('请输入提示词。','err');document.getElementById('prompt').focus();return;}
  gen_btn.disabled=true;
  if(timer){clearInterval(timer);timer=null;}
  setStatus('正在生成 720P 视频，首次生成约需 1–2 分钟。','');
  
  const seed=parseInt(document.getElementById('seed').value);
  
  try{
    const start=performance.now();
    const dialogue=document.getElementById('dialogue').value;
    const ambience=document.getElementById('ambience').checked;
    const resp=await fetch('/generate/student',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({prompt:rawPrompt,seed,dialogue,ambience})});
    const data=await resp.json();
    if(!resp.ok||data.error){throw new Error(data.error||(typeof data.detail==='string'?data.detail:'请检查生成参数后重试。'));}
    
    const elapsed=((performance.now()-start)/1000).toFixed(1);
    if(data.video_url){
      if(timer){clearInterval(timer);timer=null;}
      canvas.style.display='none';
      let video=document.getElementById('generated_video');
      if(!video){
        video=document.createElement('video');
        video.id='generated_video';
        video.controls=true;
        video.loop=true;
        canvas.parentNode.insertBefore(video,canvas.nextSibling);
      }
      const videoUrl=data.video_url+'?t='+Date.now();
      video.src=videoUrl;
      video.dataset.fallbackFrames=JSON.stringify(data.frames||[]);
      video.style.display='block';
      video.onerror=function(){
        const fallback=JSON.parse(video.dataset.fallbackFrames||'[]');
        if(fallback.length>0){
          video.style.display='none';
          playCanvasFrames(fallback,data.width||640,data.height||384);
          setStatus('浏览器无法直接播放该 MP4，已切换为画布预览；可使用下方链接下载或新窗口打开。','ok');
        }else{
          setStatus('浏览器无法直接播放该 MP4，请使用下方链接下载或新窗口打开。','err');
        }
      };
      video.load();
      let link=document.getElementById('download_link');
      if(!link){
        link=document.createElement('a');
        link.id='download_link';
        link.style.display='block';
        link.style.marginTop='10px';
        video.parentNode.insertBefore(link,video.nextSibling);
      }
      link.href=videoUrl;
      link.download=data.filename||'generated.mp4';
      link.textContent='下载 MP4';
      let openLink=document.getElementById('open_link');
      if(!openLink){
        openLink=document.createElement('a');
        openLink.id='open_link';
        openLink.target='_blank';
        openLink.rel='noopener';
        openLink.style.display='block';
        openLink.style.marginTop='6px';
        link.parentNode.insertBefore(openLink,link.nextSibling);
      }
      openLink.href=videoUrl;
      openLink.textContent='新窗口打开 MP4';
      document.getElementById('info_frames').textContent='帧: '+data.count;
      document.getElementById('info_fps').textContent='FPS: '+(data.fps||8);
      document.getElementById('info_time').textContent='耗时: '+elapsed+'s';
      document.getElementById('info_device').textContent='设备: '+(data.device||'?');
      document.getElementById('info_model').textContent='生成模型: LTX 浮点画质基线';
      const audio=data.audio||{};
      const scene={water:'流水',forest:'林间风与鸟鸣',traffic:'街道环境',train:'列车',rain:'雨声'}[audio.scene];
      const tracks=[scene,audio.dialogue?'Kokoro 合成对白':null].filter(Boolean);
      document.getElementById('info_audio').textContent='音轨: '+(tracks.join(' + ')||(ambience?'未匹配环境音':'无'));
      const submitted=document.getElementById('result_prompt');
      submitted.textContent='本次提示词：'+data.prompt;
      submitted.hidden=false;
      setStatus('生成完成！耗时 '+elapsed+'s，种子 '+data.seed+'，文件: '+(data.filename||data.video_url),'ok');
      return;
    }
    canvas.style.display='block';
    const existingVideo=document.getElementById('generated_video');
    if(existingVideo){existingVideo.style.display='none';}
    const existingLink=document.getElementById('download_link');
    if(existingLink){existingLink.style.display='none';}
    frames=data.frames||[];idx=0;
    
    if(frames.length===0){setStatus('未生成任何帧','err');gen_btn.disabled=false;return;}
    
    canvas.width=data.width||640;
    canvas.height=data.height||384;
    
    const imgs=frames.map(function(b64){
      return new Promise(function(resolve){
        const img=new Image();
        img.onload=function(){resolve(img);};
        img.src='data:image/jpeg;base64,'+b64;
      });
    });
    const loadedImgs=await Promise.all(imgs);
    
    document.getElementById('info_frames').textContent='帧: '+frames.length;
    document.getElementById('info_time').textContent='耗时: '+elapsed+'s';
    document.getElementById('info_device').textContent='设备: '+(data.device||'?');
    
    setStatus('生成完成！共 '+frames.length+' 帧，耗时 '+elapsed+'s','ok');
    
    function draw(){
      const img=loadedImgs[idx];
      ctx.clearRect(0,0,canvas.width,canvas.height);
      ctx.drawImage(img,0,0,canvas.width,canvas.height);
      idx=(idx+1)%frames.length;
    }
    
    draw();
    timer=setInterval(draw,1000/fps);
    
  }catch(e){
    setStatus('错误: '+e.message,'err');
  }finally{
    gen_btn.disabled=false;
  }
}

fetch('/info').then(r=>r.json()).then(function(d){
  document.getElementById('info_device').textContent='设备: '+d.device;
  const ready=d.ltx_available&&d.has_cuda;
  document.getElementById('gen_btn').disabled=!ready;
  setStatus(ready?'就绪 - GPU 已就绪':'此服务未启用 LTX 工作台。',ready?'ok':'err');
}).catch(()=>setStatus('无法连接工作台，请重启服务后刷新。','err'));
</script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
async def index():
    return HTML


@app.get("/info")
async def info():
    device = torch.cuda.get_device_name(0) if ltx_workbench_enabled and torch.cuda.is_available() else device_str
    return {
        "device": device,
        "has_cuda": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A",
        "ltx_available": ltx_workbench_enabled,
    }


class StudentRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=1000)
    seed: int = Field(default=42, ge=0, le=99999)
    dialogue: str = Field(default="", max_length=160)
    ambience: bool = True


def run_student(prompt, seed):
    with TemporaryDirectory() as folder:
        result = Path(folder) / "result.json"
        command = [str(STUDENT_RUNTIME), "-B", str(ROOT / "reference_hd10.py"), "--ternary-blocks", "0",
                   f"--prompt={prompt}", "--seed", str(seed), "--result-json", str(result)]
        process = subprocess.run(command, cwd=ROOT, env=os.environ | {"OMP_NUM_THREADS": "4", "PYTHONIOENCODING": "utf-8"},
                                 capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if process.returncode:
            raise RuntimeError((process.stderr or process.stdout)[-4000:])
        video = json.loads(result.read_text(encoding="utf-8"))
        name = video["filename"]
        if Path(name).name != name or not name.endswith(".mp4") or not (OUTPUT_DIR / name).is_file():
            raise RuntimeError("Student did not produce a valid MP4")
        return video | {"video_url": f"/outputs/{name}", "device": torch.cuda.get_device_name(0)}


@app.post("/generate/student")
def generate_student(options: StudentRequest):
    prompt = options.prompt.strip()
    if not prompt or "\0" in prompt:
        raise HTTPException(422, "请输入有效的提示词。")
    # ponytail: reject ideographs known to lose semantics; use tokenizer-level validation if more languages are enabled.
    if any(unicode_name(char, "").startswith("CJK ") for char in prompt):
        raise HTTPException(422, "当前文本编码器不支持中文提示词，请改用英文描述。")
    dialogue = options.dialogue.strip()
    if "\0" in dialogue or (dialogue and not any(char.isalnum() for char in dialogue)):
        raise HTTPException(422, "请输入有效的对白。")
    if not ltx_workbench_enabled:
        raise HTTPException(503, "未启用 LTX 720P 工作台。")
    if not gpu_lock.acquire(blocking=False):
        raise HTTPException(409, "显卡正在生成其他视频，请稍后重试。")
    try:
        scene = scene_sound(prompt) if options.ambience else None
        ambient = AMBIENCE / f"{scene}.ogg" if scene else None
        if ambient is not None and not ambient.is_file():
            scene = ambient = None
        with TemporaryDirectory() as folder:
            voice = Path(folder) / "dialogue.wav" if dialogue else None
            if voice is not None:
                synthesize_dialogue(dialogue, voice)
                try:
                    dialogue_speed(voice, 10)
                except ValueError as exc:
                    raise HTTPException(422, "这句对白无法在 10 秒内自然读完，请缩短台词。") from exc
            video = run_student(prompt, options.seed)
            if ambient or voice:
                mux_audio(OUTPUT_DIR / video["filename"], ambient, voice, video["count"] / video["fps"])
        return video | {"prompt": prompt, "seed": options.seed, "audio": {"scene": scene, "dialogue": bool(dialogue)}}
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(504, "生成超时。请关闭占用显卡的程序后重试。") from exc
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.CalledProcessError) as exc:
        logging.getLogger("uvicorn.error").exception("Video or audio generation failed")
        raise HTTPException(503, "视频或音频生成失败。请检查本机模型、语音包和 FFmpeg。") from exc
    finally:
        gpu_lock.release()


@app.get("/outputs/{filename}")
async def download_output(filename: str):
    safe_name = os.path.basename(filename)
    if safe_name != filename or not safe_name.lower().endswith(".mp4"):
        raise HTTPException(status_code=404, detail="文件不存在")
    path = os.path.join(OUTPUT_DIR, safe_name)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="文件不存在")
    headers = {
        "Cache-Control": "no-store",
        "Content-Disposition": f'inline; filename="{safe_name}"',
        "Accept-Ranges": "bytes",
    }
    return FileResponse(path, media_type="video/mp4", headers=headers)


@app.get("/generate")
def generate(
    frames: int = Query(16, ge=4, le=48),
    w: int = Query(640, ge=64, le=1280),
    h: int = Query(384, ge=64, le=720),
    steps: int = Query(50, ge=2, le=100),
    seed: int = Query(42, ge=0, le=99999),
    prompt: str = Query("a cinematic shot of a person walking"),
    guidance: float = Query(7.0, ge=1.0, le=20.0),
    guidance_rescale: float = Query(0.7, ge=0.0, le=1.0),
    dynamic_threshold: float = Query(0.0, ge=0.0, le=0.999),
):
    global model, text_encoder, device_str
    if ltx_workbench_enabled:
        raise HTTPException(410, "此工作台不提供 Trivita 实验生成，请刷新页面。")
    if model is None:
        return {"error": "模型未加载，请等待服务器完全启动后再试"}
    if not gpu_lock.acquire(blocking=False):
        raise HTTPException(409, "显卡正在生成其他视频，请稍后重试。")

    try:
        start = time.perf_counter()
        device = next(model.parameters()).device

        generator = torch.Generator(device=device).manual_seed(seed)

        with torch.inference_mode():
            prompt_embeds = text_encoder.encode([prompt], device=device)

        output = model.generate(
            prompt_embeds=prompt_embeds,
            height=h, width=w, num_frames=frames,
            num_inference_steps=steps,
            guidance_scale=guidance,
            guidance_rescale=guidance_rescale,
            dynamic_threshold_percentile=dynamic_threshold,
            generator=generator,
            progress_bar=False,
        )

        import cv2

        filename = encode_mp4(output.frames, 8).name
        video = output.frames[0].mul(255).round().to(torch.uint8).permute(0, 2, 3, 1).numpy()

        preview_frames = []
        for frame_rgb in video:
            frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            ok, encoded = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            if ok:
                preview_frames.append(base64.b64encode(encoded.tobytes()).decode("ascii"))
        elapsed = time.perf_counter() - start

        return {
            "video_url": f"/outputs/{filename}",
            "filename": filename,
            "width": w, "height": h,
            "count": int(video.shape[0]),
            "frames": preview_frames,
            "time": round(elapsed, 1),
            "device": device_str,
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"error": str(e)}
    finally:
        gpu_lock.release()


DEFAULT_CHECKPOINT = ROOT / "checkpoints_production" / "video_model_ternary.pt"


def load_model(checkpoint=DEFAULT_CHECKPOINT, device="auto", fp16=True):
    global model, text_encoder, device_str
    model, text_encoder = load_checkpoint(checkpoint, device, fp16)
    device_str = torch.cuda.get_device_name(model.device) if model.device.type == "cuda" else "CPU"
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Trivita local demo")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--ltx-workbench", action="store_true", help="Enable the local LTX 720p/10s floating-point quality baseline")
    parser.add_argument("--student", type=Path, help="Deprecated alias for --ltx-workbench; the student weights are not used")
    parser.add_argument("--port", type=int, default=8899)
    args = parser.parse_args()
    if args.ltx_workbench or args.student is not None:
        if (args.student is not None and not args.student.is_file()) or not STUDENT_RUNTIME.is_file() or not torch.cuda.is_available():
            parser.error("--ltx-workbench requires the local LTX runtime and CUDA; --student is an optional legacy alias")
        ltx_workbench_enabled = True
    if not ltx_workbench_enabled:
        load_model(args.checkpoint, args.device, fp16=not args.fp32)
    uvicorn.run(app, host="127.0.0.1", port=args.port)
