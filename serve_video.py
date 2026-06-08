import torch
import time
import warnings
import numpy as np
import os
import base64

warnings.filterwarnings("ignore")

from fastapi import FastAPI, Query, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
import uvicorn

app = FastAPI(title="视频生成演示")
model = None
text_encoder = None
device_str = "cpu"
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")

HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>GPU 视频生成演示</title>
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:'Segoe UI',system-ui,sans-serif;background:linear-gradient(135deg,#e8f0fe,#f0f4ff);min-height:100vh;display:flex;flex-direction:column;align-items:center;padding:20px}
.header{text-align:center;margin-bottom:24px}
.header h1{font-size:28px;color:#1a237e;font-weight:700;letter-spacing:-0.5px}
.header p{color:#5c6bc0;font-size:14px;margin-top:6px}
.controls{background:#fff;border-radius:16px;padding:20px 28px;box-shadow:0 2px 16px rgba(26,35,126,0.08);display:flex;gap:16px;align-items:center;flex-wrap:wrap;justify-content:center;margin-bottom:20px}
.controls label{font-size:13px;color:#555;font-weight:600}
.controls select,.controls input[type=range]{padding:6px 10px;border:1.5px solid #c5cae9;border-radius:8px;font-size:13px;color:#333;background:#fafbff;outline:none}
.controls select:focus,.controls input:focus{border-color:#5c6bc0}
.btn{background:linear-gradient(135deg,#3949ab,#5c6bc0);color:#fff;border:none;padding:10px 28px;border-radius:10px;font-size:15px;font-weight:600;cursor:pointer;transition:all 0.2s;box-shadow:0 4px 12px rgba(57,73,171,0.25)}
.btn:hover{transform:translateY(-1px);box-shadow:0 6px 18px rgba(57,73,171,0.35)}
.btn:active{transform:translateY(0)}
.btn:disabled{opacity:0.5;cursor:not-allowed;transform:none}
.status{margin:8px 0;font-size:13px;color:#666;min-height:20px}
.status.ok{color:#2e7d32}
.status.err{color:#c62828}
.viewer{background:#fff;border-radius:16px;padding:16px;box-shadow:0 2px 16px rgba(26,35,126,0.08);text-align:center}
.viewer canvas{max-width:100%;border-radius:8px;display:block}
.info-bar{display:flex;gap:20px;justify-content:center;margin-top:12px;font-size:12px;color:#888}
.info-bar span{background:#f0f2ff;padding:4px 12px;border-radius:6px}
</style>
</head>
<body>
<div class="header">
  <h1>视频生成大模型演示</h1>
  <p>三进制权重大模型 | 纯 GPU 生成 | 12GB VRAM 适配</p>
</div>
<div class="controls">
  <label>帧数 <select id="frames"><option value="8">8</option><option value="16" selected>16</option><option value="24">24</option></select></label>
  <label>推理步数 <select id="steps"><option value="20">20</option><option value="50" selected>50</option><option value="80">80（佳）</option></select></label>
  <label>提示词 <input id="prompt" value="a cinematic shot of a person walking" style="width:260px"></label>
  <label>CFG <input type="range" id="guidance" min="1" max="12" step="0.5" value="7"><span id="guidance_val">7</span></label>
  <label>CFG 稳定 <input type="range" id="guidance_rescale" min="0" max="1" step="0.05" value="0.7"><span id="guidance_rescale_val">0.7</span></label>
  <label>种子 <input type="range" id="seed" min="0" max="9999" value="42" style="width:100px"><span id="seed_val">42</span></label>
  <button class="btn" id="gen_btn" onclick="generate()">生成视频</button>
</div>
<div class="status" id="status"></div>
<div class="viewer">
  <canvas id="canvas" width="640" height="384"></canvas>
  <div class="info-bar">
    <span id="info_frames">帧: -</span>
    <span id="info_time">耗时: -</span>
    <span id="info_fps">FPS: 8</span>
    <span id="info_device">设备: -</span>
  </div>
</div>

<script>
let timer=null,idx=0,frames=[],fps=8;
const canvas=document.getElementById('canvas');
const ctx=canvas.getContext('2d');

document.getElementById('seed').addEventListener('input',function(){
  document.getElementById('seed_val').textContent=this.value;
});
document.getElementById('guidance').addEventListener('input',function(){
  document.getElementById('guidance_val').textContent=this.value;
});
document.getElementById('guidance_rescale').addEventListener('input',function(){
  document.getElementById('guidance_rescale_val').textContent=this.value;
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
  gen_btn.disabled=true;
  if(timer){clearInterval(timer);timer=null;}
  setStatus('GPU 生成中，请耐心等待...','');
  
  const nf=parseInt(document.getElementById('frames').value);
  const steps=parseInt(document.getElementById('steps').value);
  const seed=parseInt(document.getElementById('seed').value);
  const prompt=encodeURIComponent(document.getElementById('prompt').value);
  const guidance=parseFloat(document.getElementById('guidance').value);
  const guidanceRescale=parseFloat(document.getElementById('guidance_rescale').value);
  
  try{
    const start=performance.now();
    const resp=await fetch('/generate?frames='+nf+'&w=640&h=384&steps='+steps+'&seed='+seed+'&guidance='+guidance+'&guidance_rescale='+guidanceRescale+'&prompt='+prompt);
    const data=await resp.json();
    if(data.error){setStatus(data.error,'err');gen_btn.disabled=false;return;}
    
    const elapsed=((performance.now()-start)/1000).toFixed(1);
    if(data.video_url){
      if(timer){clearInterval(timer);timer=null;}
      canvas.style.display='none';
      let video=document.getElementById('generated_video');
      if(!video){
        video=document.createElement('video');
        video.id='generated_video';
        video.controls=true;
        video.autoplay=true;
        video.loop=true;
        video.style.maxWidth='100%';
        video.style.borderRadius='8px';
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
      video.oncanplay=function(){
        video.play().catch(function(){setStatus('生成完成，但浏览器阻止自动播放，请点击视频播放按钮。','ok');});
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
      document.getElementById('info_frames').textContent='帧: '+(data.count||nf);
      document.getElementById('info_time').textContent='耗时: '+elapsed+'s';
      document.getElementById('info_device').textContent='设备: '+(data.device||'?');
      setStatus('生成完成！耗时 '+elapsed+'s，文件: '+(data.filename||data.video_url),'ok');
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
  }
  gen_btn.disabled=false;
}

fetch('/info').then(r=>r.json()).then(function(d){
  document.getElementById('info_device').textContent='设备: '+d.device;
  setStatus('就绪 - '+(d.has_cuda?'GPU 已就绪':'CPU 模式'),d.has_cuda?'ok':'');
});
</script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
async def index():
    return HTML


@app.get("/info")
async def info():
    return {
        "device": device_str,
        "has_cuda": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A",
    }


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
async def generate(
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
    if model is None:
        return {"error": "模型未加载，请等待服务器完全启动后再试"}

    try:
        start = time.perf_counter()
        device = next(model.parameters()).device

        generator = torch.Generator(device=device).manual_seed(seed)

        if text_encoder is not None:
            prompt_embeds = text_encoder.encode([prompt], device=device)
        else:
            cross_dim = model.unet.cross_attention_dim or model.unet.model_channels
            prompt_embeds = torch.zeros(1, 77, cross_dim, device=device)
        negative_prompt_embeds = torch.zeros_like(prompt_embeds)

        output = model.generate(
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            height=h, width=w, num_frames=frames,
            num_inference_steps=steps,
            guidance_scale=guidance,
            guidance_rescale=guidance_rescale,
            dynamic_threshold_percentile=dynamic_threshold,
            generator=generator,
            progress_bar=False,
        )

        video = output.frames[0]
        video = (video * 255).clamp(0, 255).cpu().numpy().astype(np.uint8)

        import cv2
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        filename = f"video_{int(time.time())}_{seed}_{frames}f.mp4"
        video_path = os.path.join(OUTPUT_DIR, filename)
        writer = cv2.VideoWriter(
            video_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            8,
            (w, h),
        )
        if not writer.isOpened():
            return {"error": "MP4 编码器初始化失败，请检查 OpenCV/系统编码器"}

        preview_frames = []
        for t in range(video.shape[0]):
            frame_rgb = video[t].transpose(1, 2, 0)
            frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            writer.write(frame_bgr)
            ok, encoded = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            if ok:
                preview_frames.append(base64.b64encode(encoded.tobytes()).decode("ascii"))
        writer.release()

        elapsed = time.perf_counter() - start

        if device.type == "cuda":
            torch.cuda.empty_cache()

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


def load_model():
    global model, text_encoder, device_str
    print("正在加载视频生成大模型...")

    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        device_str = f"CUDA: {gpu_name} ({gpu_mem:.1f}GB)"
        print(f"  GPU: {gpu_name} ({gpu_mem:.1f} GB)")
    else:
        device = torch.device("cpu")
        device_str = "CPU"
        print("  未检测到 GPU，使用 CPU 模式（将非常慢）")

    from trivita.model.diffusion import TernaryVideoDiffusion
    from trivita.model.scheduler import DDIMScheduler
    from trivita.model.unet import TernaryVideoUNet
    from trivita.model.vae import TernaryVAE

    loaded_checkpoint = False
    for root in ("checkpoints_production", "checkpoints_open_pretrain", "checkpoints_text", "checkpoints"):
        if loaded_checkpoint:
            break
        for name in ("video_model_ternary.pt", "legacy_ternary.pt"):
            ckpt_path = os.path.join(root, name)
            if not os.path.exists(ckpt_path):
                continue
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            ckpt_args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
            latent_channels = int(ckpt_args.get("latent_channels", 4))
            num_frames = int(ckpt_args.get("num_frames", 16))
            model_channels = int(ckpt_args.get("model_channels", 320))
            text_dim = int(ckpt_args.get("text_dim", ckpt_args.get("cross_attention_dim", 320)))
            vae_base = int(ckpt_args.get("vae_base_channels", 64))
            channel_mult = tuple(int(x.strip()) for x in str(ckpt_args.get("channel_mult", "1,2,4,4")).split(",") if x.strip())
            attention_levels = tuple(int(x.strip()) for x in str(ckpt_args.get("attention_levels", "1,2,3")).split(",") if x.strip())
            num_res_blocks = int(ckpt_args.get("num_res_blocks", 2))

            vae = TernaryVAE(in_channels=3, latent_channels=latent_channels, base_channels=vae_base)
            unet = TernaryVideoUNet(
                in_channels=latent_channels,
                out_channels=latent_channels,
                model_channels=model_channels,
                num_frames=num_frames,
                channel_mult=channel_mult,
                num_res_blocks=num_res_blocks,
                attention_levels=attention_levels,
                cross_attention_dim=text_dim,
            )
            model = TernaryVideoDiffusion(
                vae=vae,
                unet=unet,
                latent_channels=latent_channels,
                num_frames=num_frames,
                cross_attention_dim=text_dim,
            ).to(device).eval()
            model.vae_scale_factor = 16
            model.vae_scaling_factor = float(ckpt_args.get("latent_scaling_factor", 0.18215))
            state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
            incompatible = model.load_state_dict(state, strict=False)
            critical_missing = [k for k in incompatible.missing_keys if ".skip_proj." in k]
            if critical_missing:
                raise RuntimeError("检查点缺少跳连对齐权重，请使用修复后的检查点重新导出。")
            train_timesteps = int(ckpt_args.get("num_train_timesteps", ckpt_args.get("num_inference_steps", 1000)))
            prediction_type = ckpt_args.get("prediction_type", "v_prediction")
            model.scheduler = DDIMScheduler(
                num_train_timesteps=train_timesteps,
                beta_start=0.00085,
                beta_end=0.012,
                prediction_type=prediction_type,
            )
            print(f"  已加载检查点: {ckpt_path}")
            loaded_checkpoint = True
            break

    if not loaded_checkpoint:
        model = TernaryVideoDiffusion(cross_attention_dim=320).to(device).eval()

    text_encoder = None
    ckpt_args = ckpt.get("args", {}) if loaded_checkpoint and isinstance(ckpt, dict) else {}
    for root in ("checkpoints_production", "checkpoints_open_pretrain", "checkpoints_text", "checkpoints"):
        text_path = os.path.join(root, "text_encoder.pt")
        if not os.path.exists(text_path):
            continue
        try:
            from trivita.training.text_encoder import TextEncoderWithTokenizer
            text_encoder = TextEncoderWithTokenizer(
                max_length=int(ckpt_args.get("max_text_length", 77)),
                dim=int(ckpt_args.get("text_dim", 320)),
                num_layers=int(ckpt_args.get("text_layers", 4)),
                num_heads=int(ckpt_args.get("text_heads", 8)),
            ).to(device).eval()
            text_ckpt = torch.load(text_path, map_location=device, weights_only=False)
            text_encoder.load_state_dict(text_ckpt.get("model", text_ckpt) if isinstance(text_ckpt, dict) else text_ckpt, strict=False)
            print(f"  已加载文本编码器: {text_path}")
            break
        except Exception as exc:
            print(f"  文本编码器加载失败，使用零条件: {exc}")
            text_encoder = None

    print(f"  模型加载完成 - 设备: {device_str}")
    return model


if __name__ == "__main__":
    load_model()
    print(f"\n服务地址: http://127.0.0.1:8899")
    print(f"按 Ctrl+C 停止服务\n")
    uvicorn.run(app, host="0.0.0.0", port=8899, log_level="warning")
