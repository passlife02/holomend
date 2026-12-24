"""Self-contained offline studio viewer: inline three.js + binary vertex buffers + original UI."""
from __future__ import annotations

import base64
import html
import json
from pathlib import Path

import numpy as np

from .meshio import srgb_to_linear

_ASSET = Path(__file__).parent / "assets" / "three.min.js"


def _b64(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr).astype("<f4").tobytes()).decode("ascii")


def _b64_index(arr: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(arr).astype("<u4").tobytes()).decode("ascii")


def palette(colors: np.ndarray | None, k: int = 4) -> list[str]:
    """Return dominant display colours as CSS hexes for the rescued-palette chips."""
    if colors is None:
        return ["#C77855", "#E8B98A", "#6B9C9B", "#3C3554"]
    c = np.asarray(colors, dtype=np.float32)
    bins = (c // 32).astype(np.int32)
    keys = bins[:, 0] * 10000 + bins[:, 1] * 100 + bins[:, 2]
    uniq, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    sums = np.zeros((len(uniq), 3), dtype=np.float64)
    np.add.at(sums, inverse, c)
    means = sums / counts[:, None]
    candidates = []
    for mean, count in zip(means, counts):
        bright = float(mean.max())
        sat = float((mean.max() - mean.min()) / max(bright, 1.0))
        # Reject paper-white highlights and black outline samples; keep lively mid-tones.
        if bright < 85 or bright > 252 or sat < 0.16:
            continue
        candidates.append((float(count) * (sat + 0.25), mean))
    candidates.sort(key=lambda item: -item[0])
    picked: list[np.ndarray] = []
    for _, mean in candidates:
        if all(float(np.linalg.norm(mean - old)) > 58.0 for old in picked):
            picked.append(mean)
        if len(picked) == k:
            break
    if not picked:
        picked = [c.mean(axis=0)]
    return ["#%02X%02X%02X" % tuple(int(max(0, min(255, round(x)))) for x in mean) for mean in picked]


def generate_viewer(mesh: dict, out_path: str | Path, title: str = "灯守", title_en: str = "LANTERN KEEPER",
                    views: int = 24, stats: dict | None = None, badge: str = "RECONSTRUCTED") -> None:
    v = np.asarray(mesh["vertices"], dtype=np.float32)
    normals = mesh.get("normals")
    if normals is None:
        from .reconstruct import compute_normals
        normals = compute_normals(v, mesh["faces"])
    colors_lin = np.zeros((len(v), 3), dtype=np.float32)
    if mesh.get("colors") is not None:
        colors_lin = srgb_to_linear(np.asarray(mesh["colors"], dtype=np.uint8))
    else:
        colors_lin[:] = srgb_to_linear(np.array([[214, 144, 108]], dtype=np.uint8))[0]
    swatches = palette(mesh.get("colors"))
    dots = "".join(f'<i style="background:{c}" title="{c}"></i>' for c in swatches)
    n_v = f"{len(v):,}"
    n_f = f"{len(mesh['faces']):,}"
    three = _ASSET.read_text(encoding="utf-8")
    model_id = html.escape(title_en.lower().replace(" ", "-"))[:36] or "spirit"
    payload = {
        "pos": _b64(v), "nrm": _b64(normals), "col": _b64(colors_lin), "idx": _b64_index(mesh["faces"].reshape(-1)),
    }
    doc = (_TEMPLATE
           .replace("__TITLE__", html.escape(title))
           .replace("__TITLE_EN__", html.escape(title_en))
           .replace("__VERTS__", n_v)
           .replace("__TRIS__", n_f)
           .replace("__VIEWS__", f"{int(views):,}")
           .replace("__BADGE__", html.escape(badge))
           .replace("__SWATCHES__", dots)
           .replace("__MODEL_ID__", model_id)
           .replace("__POS__", payload["pos"]).replace("__NRM__", payload["nrm"])
           .replace("__COL__", payload["col"]).replace("__IDX__", payload["idx"])
           .replace("__THREE__", three))
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(doc, encoding="utf-8")


_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__ · holomend studio</title>
<style>
:root{--ink:#0c0d17;--paper:#f8f1e7;--muted:#aaa8bd;--dim:#77758d;--peach:#ffb381;--mint:#89e2cd;--violet:#b5a1ff;--line:rgba(255,255,255,.10);--serif:"Source Han Serif SC","Noto Serif SC","Songti SC","STSong","SimSun",Georgia,serif;--sans:"Avenir Next","Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;--mono:"JetBrains Mono","Cascadia Code",Consolas,monospace}
*{box-sizing:border-box}html,body{margin:0;padding:0}body{min-height:100vh;background:radial-gradient(ellipse 70% 60% at 16% 0%,rgba(119,92,255,.18),transparent 62%),radial-gradient(ellipse 55% 52% at 100% 85%,rgba(255,142,100,.13),transparent 65%),var(--ink);color:var(--paper);font-family:var(--sans);-webkit-font-smoothing:antialiased;overflow-x:hidden}
body:before{content:"";position:fixed;inset:0;pointer-events:none;opacity:.34;background-image:radial-gradient(rgba(255,255,255,.16) .65px,transparent .7px);background-size:5px 5px;mix-blend-mode:soft-light}
.shell{position:relative;max-width:1380px;min-height:100vh;margin:0 auto;padding:36px 46px 26px;display:flex;flex-direction:column}
header{display:flex;align-items:center;justify-content:space-between;padding:2px 0 26px;border-bottom:1px solid var(--line)}
.brand{display:flex;align-items:center;gap:15px}.sigil{width:46px;height:46px;filter:drop-shadow(0 6px 16px rgba(255,160,115,.28))}.word{font-family:var(--serif);font-size:35px;letter-spacing:-1.2px;font-weight:700;line-height:1}.word b{font-weight:700;background:linear-gradient(100deg,var(--paper) 8%,var(--peach) 48%,var(--violet));-webkit-background-clip:text;background-clip:text;color:transparent}
.brand-side{padding-left:18px;margin-left:2px;border-left:1px solid rgba(255,255,255,.17);font:10px/1.75 var(--mono);letter-spacing:2.6px;color:var(--muted);text-transform:uppercase}
.head-right{display:flex;align-items:center;gap:22px;font:10.5px var(--mono);letter-spacing:2px;color:var(--muted);text-transform:uppercase}.head-right .pulse{display:inline-block;width:6px;height:6px;border-radius:50%;background:var(--mint);margin-right:8px;box-shadow:0 0 0 4px rgba(137,226,205,.12)}.edition{border:1px solid var(--line);border-radius:99px;padding:8px 15px;color:#d8d2e4}
main{flex:1;width:100%;display:grid;grid-template-columns:minmax(0,.86fr) minmax(0,1.14fr);gap:66px;align-items:center;padding:40px 0 38px}
.intro{padding:8px 0 4px 2px;min-width:0}
.eyebrow{display:flex;align-items:center;gap:12px;font:10.5px var(--mono);letter-spacing:2.6px;color:var(--peach);margin-bottom:25px}.eyebrow:before{content:"";width:31px;height:1px;background:linear-gradient(90deg,var(--peach),transparent)}
h1{font-family:var(--serif);font-weight:700;font-size:clamp(42px,3.92vw,57px);line-height:1.23;letter-spacing:-1.0px;margin:0 0 26px;color:#fbf3e9}
h1 em{font-style:normal;background:linear-gradient(105deg,#ffb889 0%,#ffcf9c 32%,#e8bdff 70%,#b5a1ff 100%);-webkit-background-clip:text;background-clip:text;color:transparent}
.lede{font-size:15.5px;line-height:1.95;color:#b8b5c7;max-width:492px;margin:0 0 31px;font-weight:400}.lede strong{color:var(--paper);font-weight:600}
.specs{display:flex;gap:0;margin:0 0 33px;padding:18px 0;border-top:1px solid var(--line);border-bottom:1px solid var(--line);max-width:490px}
.spec{flex:1;padding-left:21px;border-left:1px solid var(--line)}.spec:first-child{padding-left:0;border-left:0}.spec small{display:block;font:9.5px var(--mono);letter-spacing:2.2px;color:var(--dim);margin-bottom:8px}.spec strong{display:block;color:#f2ecf0;font:500 23px/1.1 var(--mono);letter-spacing:-.6px}.spec span{display:block;font:8.5px var(--mono);letter-spacing:1.7px;color:var(--muted);margin-top:7px}
.controls{display:flex;gap:11px;flex-wrap:wrap;align-items:center}
button{font-family:var(--sans);cursor:pointer;border:1px solid var(--line);background:rgba(255,255,255,.035);color:#d8d5e2;border-radius:99px;padding:12px 18px;font-size:12.5px;letter-spacing:.4px;display:inline-flex;align-items:center;gap:9px;transition:background .2s,border-color .2s,transform .2s,color .2s}
button:hover{background:rgba(255,255,255,.09);border-color:rgba(255,255,255,.22);transform:translateY(-1px)}button:focus-visible{outline:2px solid var(--mint);outline-offset:3px}
button.primary{background:linear-gradient(105deg,#ffb585,#ffd7a6);border-color:transparent;color:#301e26;font-weight:650;box-shadow:0 8px 30px rgba(255,162,112,.16)}button.primary:hover{background:linear-gradient(105deg,#ffc395,#ffe2b5)}
button .bi{font:10px var(--mono);opacity:.85}.hint{display:flex;gap:8px;align-items:center;margin:24px 0 0;color:var(--dim);font-size:11.5px;letter-spacing:.3px}.hint i{display:inline-block;width:4px;height:4px;border-radius:50%;background:var(--peach);margin:0 3px}
.stage-wrap{min-width:0}.stage{position:relative;padding:0 0 0;border-radius:31px;background:linear-gradient(155deg,rgba(41,47,78,.9),rgba(18,22,42,.94) 46%,rgba(20,17,39,.96));border:1px solid rgba(255,255,255,.13);box-shadow:0 36px 80px rgba(0,0,0,.4),inset 0 1px 0 rgba(255,255,255,.08);overflow:hidden}
.stage:before{content:"";position:absolute;inset:0;border-radius:inherit;pointer-events:none;background:radial-gradient(ellipse 54% 65% at 61% 40%,rgba(255,188,132,.13),transparent 70%),radial-gradient(ellipse 48% 52% at 21% 95%,rgba(144,116,255,.15),transparent 72%)}
.stage-bar{position:relative;display:flex;align-items:center;justify-content:space-between;padding:19px 26px 14px;font:9.5px var(--mono);letter-spacing:2px;color:#9693b0}.stage-bar .live{color:#ddd8e9}.stage-bar .live b{font-weight:500;color:var(--mint);margin-left:6px}.dot{display:inline-block;width:5px;height:5px;border-radius:50%;background:var(--mint);margin-right:8px;box-shadow:0 0 9px rgba(137,226,205,.8)}
.viewport{position:relative;height:545px;min-height:300px;margin:0 2px;touch-action:none;overflow:hidden}
.viewport canvas{position:relative;z-index:2;display:block;width:100%;height:100%;cursor:grab;outline:none;touch-action:none}.viewport canvas.grabbing{cursor:grabbing}.viewport canvas:focus-visible{outline:1px dashed rgba(255,255,255,.4);outline-offset:-8px}
.aura{position:absolute;z-index:0;left:50%;top:47%;width:73%;aspect-ratio:1.1;transform:translate(-50%,-50%);background:radial-gradient(closest-side,rgba(255,175,122,.24),rgba(176,145,255,.07) 52%,transparent 74%);filter:blur(13px);pointer-events:none}
.orbit{position:absolute;z-index:1;left:50%;top:50%;border-radius:50%;border:1px solid rgba(255,255,255,.06);transform:translate(-50%,-50%);pointer-events:none}.orbit.one{width:78%;aspect-ratio:1}.orbit.two{width:92%;aspect-ratio:1;border-color:rgba(255,255,255,.035)}
.floor-shadow{position:absolute;z-index:1;left:50%;bottom:52px;width:43%;height:22px;transform:translateX(-50%);border-radius:50%;background:radial-gradient(closest-side,rgba(3,3,12,.64),rgba(3,3,12,.28) 52%,transparent 80%);filter:blur(8px);pointer-events:none}
.viewport .dragnote{position:absolute;z-index:3;bottom:16px;right:19px;font:8.5px var(--mono);letter-spacing:1.8px;color:rgba(255,255,255,.35);pointer-events:none}
.stage-foot{position:relative;display:flex;justify-content:space-between;gap:12px;align-items:center;padding:13px 27px 20px;font:9px var(--mono);letter-spacing:1.65px;color:#8e8ba6}.stage-foot b{font-weight:500;color:var(--peach)}.stage-foot .right{color:#9b98b3}
.stage:after{content:"";position:absolute;left:0;right:0;bottom:0;height:2px;background:linear-gradient(90deg,transparent,var(--peach) 25%,var(--violet) 70%,transparent);opacity:.7}
.under{display:flex;align-items:center;justify-content:space-between;gap:15px;padding:17px 9px 0;font:9px var(--mono);letter-spacing:1.7px;color:var(--dim)}.under .left{display:flex;align-items:center;gap:12px}.under .left span{color:#928fa8}.swatches{display:flex;gap:5px;align-items:center}.swatches i{display:block;width:11px;height:11px;border-radius:50%;box-shadow:inset 0 0 0 1px rgba(255,255,255,.12)}
footer{display:flex;justify-content:space-between;gap:20px;align-items:center;border-top:1px solid var(--line);padding-top:19px;font:9px var(--mono);letter-spacing:1.9px;color:#66647a}footer .warm{color:#8c879d}footer b{font-weight:500;color:#a9a4b8}
.error{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;padding:30px;text-align:center;color:#d8d2e4;font-size:14px;line-height:1.8;z-index:4;background:#111426}
@media(max-width:1000px){.shell{padding:26px 25px 22px}main{grid-template-columns:1fr;gap:37px;padding:42px 0 30px}.intro{max-width:640px}.lede{max-width:550px}.viewport{height:500px}.stage{margin:0 auto}.head-right{gap:12px}.brand-side{padding-left:13px;letter-spacing:2px}}
@media(max-width:560px){.shell{padding:20px 16px 20px}header{padding-bottom:19px}.sigil{width:38px;height:38px}.word{font-size:29px}.brand-side{display:none}.head-right .session{display:none}.edition{font-size:8.5px;padding:6px 10px}.head-right{font-size:8.5px}main{padding:33px 0 28px;gap:29px}h1{font-size:39px;letter-spacing:-.8px;line-height:1.22;margin-bottom:20px}.eyebrow{font-size:8.5px;letter-spacing:1.9px;margin-bottom:19px}.lede{font-size:13.5px;line-height:1.9;margin-bottom:23px}.specs{padding:15px 0;margin-bottom:25px}.spec{padding-left:13px}.spec strong{font-size:18px}.spec span{font-size:7px;letter-spacing:1.15px}.spec small{font-size:8px;letter-spacing:1.5px}.controls{gap:8px}button{padding:11px 14px;font-size:11.5px}.hint{font-size:10.5px;margin-top:18px}.stage{border-radius:23px}.stage-bar{padding:15px 16px 9px;font-size:8px;letter-spacing:1.3px}.viewport{height:385px}.stage-foot{padding:10px 17px 16px;font-size:7.5px;letter-spacing:1.1px}.floor-shadow{bottom:36px}.under{font-size:7.5px;letter-spacing:1.2px;flex-wrap:wrap;padding:13px 4px 0}footer{font-size:7px;letter-spacing:1.1px;flex-wrap:wrap;gap:7px;padding-top:15px}}
@media(prefers-reduced-motion:reduce){button{transition:none}}
</style>
</head>
<body>
<div class="shell">
<header>
  <div class="brand">
    <svg class="sigil" viewBox="0 0 48 48" aria-hidden="true"><defs><linearGradient id="sg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#ffb285"/><stop offset=".52" stop-color="#ffd2a2"/><stop offset="1" stop-color="#aa98ff"/></linearGradient></defs><rect x="1" y="1" width="46" height="46" rx="14" fill="url(#sg)"/><path d="M24 8c1.6 8.1 6.4 13 14.5 14.6C30.4 24.2 25.6 29.1 24 37.2 22.4 29.1 17.6 24.2 9.5 22.6 17.6 21 22.4 16.1 24 8Z" fill="#fff7ed"/><circle cx="24" cy="23.2" r="3.1" fill="#ffb285"/></svg>
    <div class="word">holo<b>mend</b></div>
    <div class="brand-side">A LITTLE PHOTO ALCHEMY<br>FOR THE THIRD DIMENSION</div>
  </div>
  <div class="head-right"><span class="session"><i class="pulse"></i>__BADGE__ · 001</span><span class="edition">STUDIO EDITION</span></div>
</header>
<main>
  <section class="intro">
    <div class="eyebrow">REUNITED IN 360° &nbsp;/&nbsp; VOL. 01</div>
    <h1>让转瞬的画面，<br><em>落成掌心的小精灵。</em></h1>
    <p class="lede"><strong>__TITLE__</strong>，从 __VIEWS__ 帧环绕影像里醒来。先把每一圈剪影叠成骨架，再把原片里的颜色一针一线投回它身上。<br>拖一拖，看看它藏在背后的那一面。</p>
    <div class="specs">
      <div class="spec"><small>VERTICES</small><strong>__VERTS__</strong><span>小骨点</span></div>
      <div class="spec"><small>TRIANGLES</small><strong>__TRIS__</strong><span>小鳞片</span></div>
      <div class="spec"><small>VIEWS FUSED</small><strong>__VIEWS__</strong><span>圈圈剪影</span></div>
    </div>
    <div class="controls">
      <button class="primary" id="playBtn" type="button" aria-pressed="true"><span class="bi" id="playGlyph">Ⅱ</span><span id="playLabel">让它转个圈</span></button>
      <button id="wireBtn" type="button" aria-pressed="false"><span>看它的骨相</span></button>
      <button id="resetBtn" type="button" aria-label="回到最初的角度">↺ 回到初见</button>
    </div>
    <p class="hint"><span>拖动旋转</span><i></i><span>滚轮缩放</span><i></i><span>双击复位</span><i></i><span>方向键也可以</span></p>
  </section>
  <section class="stage-wrap">
    <div class="stage">
      <div class="stage-bar"><span class="live"><i class="dot"></i><span id="statusText">LIVE SPIRIT</span><b>· __MODEL_ID__</b></span><span>OBJ / PLY / GLB &nbsp;·&nbsp; 360°</span></div>
      <div class="viewport" id="viewport">
        <div class="aura"></div><div class="orbit one"></div><div class="orbit two"></div><div class="floor-shadow"></div>
        <canvas id="spirit" tabindex="0" aria-label="可拖拽旋转的 __TITLE__ 三维模型"></canvas>
        <div class="dragnote">DRAG TO TURN</div>
      </div>
      <div class="stage-foot"><span><b>FIG. 01</b> &nbsp;/&nbsp; __TITLE_EN__ · __BADGE__</span><span class="right">SILHOUETTE → STRUCTURE → SOUL</span></div>
    </div>
    <div class="under"><div class="left"><span>RESCUED PALETTE</span><div class="swatches">__SWATCHES__</div></div><span>单文件 · 离线可转 · 无外部请求</span></div>
  </section>
</main>
<footer><span>HOLOMEND <b>v0.1.0</b> &nbsp;·&nbsp; PURE NUMPY &nbsp;·&nbsp; ONE PILLOW &nbsp;·&nbsp; ZERO NETWORK</span><span class="warm">MADE SLOWLY &nbsp;·&nbsp; KEPT TENDERLY</span></footer>
</div>
<script>
__THREE__
</script>
<script>
(function(){
"use strict";
const $=id=>document.getElementById(id), viewport=$("viewport"), canvas=$("spirit");
const showError=msg=>{const d=document.createElement("div");d.className="error";d.textContent=msg;viewport.appendChild(d);};
function decode(b64,Type){const s=atob(b64),u=new Uint8Array(s.length);for(let i=0;i<s.length;i++)u[i]=s.charCodeAt(i);return new Type(u.buffer);}
let renderer,scene,camera,mesh,group,material;
try{
  renderer=new THREE.WebGLRenderer({canvas:canvas,antialias:true,alpha:true,preserveDrawingBuffer:true,powerPreference:"high-performance"});
}catch(err){showError("这台设备暂时画不出 WebGL 的三维画面。你仍可以用 Blender / MeshLab 打开同目录的 model.glb 或 model.obj，看看这只小精灵。");return;}
renderer.setPixelRatio(Math.min(window.devicePixelRatio||1,2));
renderer.outputEncoding=THREE.sRGBEncoding;
renderer.setClearColor(0x000000,0);
scene=new THREE.Scene();
camera=new THREE.PerspectiveCamera(34,1,0.01,100);
const pos=decode("__POS__",Float32Array),nrm=decode("__NRM__",Float32Array),col=decode("__COL__",Float32Array),idx=decode("__IDX__",Uint32Array);
const geo=new THREE.BufferGeometry();
geo.setAttribute("position",new THREE.BufferAttribute(pos,3));
geo.setAttribute("normal",new THREE.BufferAttribute(nrm,3));
geo.setAttribute("color",new THREE.BufferAttribute(col,3));
geo.setIndex(new THREE.BufferAttribute(idx,1));
geo.computeBoundingBox();geo.computeBoundingSphere();
const center=geo.boundingBox.getCenter(new THREE.Vector3()),radius=geo.boundingSphere.radius;
material=new THREE.MeshStandardMaterial({vertexColors:true,roughness:0.76,metalness:0.0,flatShading:false});
mesh=new THREE.Mesh(geo,material);
group=new THREE.Group();group.add(mesh);group.rotation.order="YXZ";
const offset=center.clone().multiplyScalar(-1);mesh.position.copy(offset);group.position.set(0,0.02,0);scene.add(group);
const baseDist=radius/Math.sin(THREE.MathUtils.degToRad(17))*1.035;
camera.position.set(0,0.05,baseDist);camera.lookAt(0,0.0,0);
scene.add(new THREE.HemisphereLight(0xfff2e4,0x2d2548,0.62));
const key=new THREE.DirectionalLight(0xfff1dd,0.82);key.position.set(-1.9,3.1,3.5);scene.add(key);
const fill=new THREE.DirectionalLight(0x86d9ff,0.28);fill.position.set(3.4,0.6,2.0);scene.add(fill);
const rim=new THREE.PointLight(0xffa17a,0.9,9,2);rim.position.set(-2.4,1.0,-2.5);scene.add(rim);
const coolRim=new THREE.PointLight(0x9484ff,0.8,9,2);coolRim.position.set(2.5,0.8,-2.1);scene.add(coolRim);
const reduce=window.matchMedia&&window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const initialYaw=0.16;
const state={yaw:initialYaw,tilt:0.0,auto:!reduce,dragging:false,lastX:0,lastY:0,dist:baseDist,targetDist:baseDist,wire:false};
function resize(){const w=Math.max(1,viewport.clientWidth),h=Math.max(1,viewport.clientHeight);renderer.setSize(w,h,false);camera.aspect=w/h;camera.updateProjectionMatrix();renderer.render(scene,camera);}
if(window.ResizeObserver)new ResizeObserver(resize).observe(viewport);window.addEventListener("resize",resize);
function syncButtons(){
  $("playBtn").setAttribute("aria-pressed",String(state.auto));$("playGlyph").textContent=state.auto?"Ⅱ":"▶";$("playLabel").textContent=state.auto?"让它歇一会儿":"让它转个圈";$("statusText").textContent=state.auto?"LIVE SPIRIT":"AT REST";
  $("wireBtn").setAttribute("aria-pressed",String(state.wire));
}
function setAuto(v){state.auto=!!v;syncButtons();}
function setYaw(a){state.yaw=Number(a)||0;group.rotation.y=state.yaw;renderer.render(scene,camera);}
function setTilt(a){state.tilt=Math.max(-0.7,Math.min(0.7,Number(a)||0));group.rotation.x=state.tilt;renderer.render(scene,camera);}
function setWire(v){state.wire=!!v;material.wireframe=state.wire;material.needsUpdate=true;syncButtons();renderer.render(scene,camera);}
function reset(){state.tilt=0;state.yaw=initialYaw;state.dist=baseDist;state.targetDist=baseDist;camera.position.set(0,0.05,baseDist);group.rotation.x=0;group.rotation.y=initialYaw;renderer.render(scene,camera);}
$("playBtn").addEventListener("click",()=>setAuto(!state.auto));
$("wireBtn").addEventListener("click",()=>setWire(!state.wire));
$("resetBtn").addEventListener("click",reset);
canvas.addEventListener("pointerdown",e=>{state.dragging=true;state.lastX=e.clientX;state.lastY=e.clientY;canvas.classList.add("grabbing");try{canvas.setPointerCapture(e.pointerId);}catch(_){}});
canvas.addEventListener("pointermove",e=>{if(!state.dragging)return;const dx=e.clientX-state.lastX,dy=e.clientY-state.lastY;state.lastX=e.clientX;state.lastY=e.clientY;state.yaw+=dx*0.0085;state.tilt=Math.max(-0.65,Math.min(0.65,state.tilt+dy*0.006));});
function endDrag(e){if(!state.dragging)return;state.dragging=false;canvas.classList.remove("grabbing");try{canvas.releasePointerCapture(e.pointerId);}catch(_){}}
canvas.addEventListener("pointerup",endDrag);canvas.addEventListener("pointercancel",endDrag);canvas.addEventListener("lostpointercapture",()=>{state.dragging=false;canvas.classList.remove("grabbing");});
canvas.addEventListener("dblclick",reset);
canvas.addEventListener("wheel",e=>{e.preventDefault();state.targetDist=Math.max(baseDist*0.62,Math.min(baseDist*1.55,state.targetDist*Math.exp(e.deltaY*0.0009)));},{passive:false});
canvas.addEventListener("keydown",e=>{const k=e.key;if(k==="ArrowLeft"){state.yaw-=0.14;state.auto=false;syncButtons();e.preventDefault();}else if(k==="ArrowRight"){state.yaw+=0.14;state.auto=false;syncButtons();e.preventDefault();}else if(k==="ArrowUp"){state.tilt=Math.max(-.65,state.tilt-0.08);e.preventDefault();}else if(k==="ArrowDown"){state.tilt=Math.min(.65,state.tilt+0.08);e.preventDefault();}else if(k===" "||k==="Enter"){setAuto(!state.auto);e.preventDefault();}else if(k==="Home"||k==="0"){reset();e.preventDefault();}});
let last=performance.now();
function tick(now){
  const dt=Math.min(0.05,Math.max(0.001,(now-last)/1000));last=now;
  if(state.auto&&!state.dragging){state.yaw+=dt*0.36;state.tilt*=Math.exp(-dt*1.8);}
  group.rotation.y=state.yaw;group.rotation.x=state.tilt;
  state.dist+=(state.targetDist-state.dist)*Math.min(1,dt*9);camera.position.z=state.dist;
  renderer.render(scene,camera);requestAnimationFrame(tick);
}
window.holomendViewer={pause:()=>setAuto(false),play:()=>setAuto(true),setAuto:setAuto,setYaw:setYaw,setTilt:setTilt,setWire:setWire,reset:reset,getState:()=>({yaw:state.yaw,tilt:state.tilt,auto:state.auto,wire:state.wire,dist:state.dist,verts:pos.length/3,triangles:idx.length/3}),getRenderInfo:()=>({calls:renderer.info.render.calls,triangles:renderer.info.render.triangles}),renderOnce:()=>renderer.render(scene,camera)};
if(reduce)syncButtons();else{setAuto(true);}
resize();requestAnimationFrame(tick);
})();
</script>
</body>
</html>
"""
