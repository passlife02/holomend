<div align="center">
<img src="docs/banner.png" alt="holomend — 把一小段环绕影像，缝成掌心的小精灵。" width="100%">

# holomend

**把一小段环绕影像，缝成掌心大小的三维小精灵。**

一段转圈拍摄的短视频 → 剪影雕刻 → 曲面成网 → 原片颜色回投 → **GLB / OBJ / PLY + 可离线把玩的单文件 3D 展台**。
纯 NumPy + Pillow，CPU 可跑；不调用云端、不需要 GPU、不需要 API Key。

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![NumPy + Pillow](https://img.shields.io/badge/NumPy%20%2B%20Pillow-only-4B8BBE)](pyproject.toml)
[![CPU friendly](https://img.shields.io/badge/GPU-not%20needed-2E9E8F)](#它是怎么做的)
[![Offline studio](https://img.shields.io/badge/studio-100%25%20offline-F08A72)](#-先看成品)
[![Tests](https://img.shields.io/badge/tests-8%20passed-3FB950)](tests/test_holomend.py)
[![License MIT](https://img.shields.io/badge/license-MIT-CDA8FF)](LICENSE)

*holomend is a tiny photo-alchemy kit: a plain-background 360° turntable clip goes in, a pocket-sized, vertex-coloured 3D spirit comes out. Zero cloud, zero GPU, zero external requests at view time.*

</div>

---

## 先看成品

> 下面这张不是概念图，而是本仓库的 `docs/studio.html` 实际运行截图（Chromium + WebGL，1440×1120）。

<div align="center">
<img src="docs/studio.png" alt="holomend 离线展台：78,366 个顶点、156,800 个三角面组成的灯守" width="100%">
</div>

<p align="center"><sub>🐰 <b>灯守 · Lantern Keeper</b> — 由 <code>docs/demo.mp4</code> 的 24 帧环绕画面重建。拖一拖，它真的会转圈。</sub></p>

<details>
<summary><b>再看看它转过去之后，背后藏着的那盏灯 →</b></summary>
<br>
<div align="center">
<img src="docs/studio-back.png" alt="灯守背面：围巾、背包和挂着的小灯笼都被保留下来" width="100%">
</div>
</details>

**想亲手转一下？** 克隆仓库后直接双击 [`docs/studio.html`](docs/studio.html) —— 单文件、约 6.9 MB，three.js 与模型都内联在里面，断网也能打开。

| 操作 | 会发生什么 |
| :--- | :--- |
| 按住拖动 / 方向键 | 360° 旋转，上下看裙摆和发顶 |
| 滚轮 / 双指 | 拉近、推远 |
| **让它转个圈** | 开始 / 暂停自动旋转 |
| **看它的骨相** | 关掉顶点颜色与灯光，只看单色 sculpt 曲面 |
| **回到初见** | 复位镜头与材质 |
| 双击画布 | 同样可以回到初始视角 |

---

## 它是怎么做的

<div align="center">
<img src="docs/pipeline.png" alt="holomend 管线：剪影雕刻 → 织成表面 → 原片回投 → 装进掌心" width="100%">
</div>

```text
 docs/demo.mp4  (24 张环绕帧)
        │
        ▼
 ① 抠像      key_frame()      自动估计纯色背景 → 软剪影 alpha
        │
        ▼
 ② 剪影雕刻  carve()          每个角度的 alpha 投影进体素格，逐刀取交集
        │
        ▼
 ③ 织成表面  surface_nets()   体素交界面生成双网格 → 四边面切成三角面
        │                    Taubin 平滑 12 轮（不缩水）
        ▼
 ④ 原片回投  paint_vertices() 把顶点投回最面向它的原片，按点积^4 混色
        │
        ├─► model.glb   5.0 MB   网页 / 引擎 / Blender
        ├─► model.obj  13.1 MB   DCC / 雕刻软件
        ├─► model.ply   3.2 MB   带顶点色，最忠实的交换格式
        ├─► studio.html 6.9 MB   离线展台（原片调色板也一起“抢救”出来）
        └─► report.json          每一步的数字病历
```

### 不是空壳，这些是 demo 实测数字

| 项目 | 实测结果 |
| :--- | :--- |
| 输入视频 | `docs/demo.mp4` · 480×600 · 12 fps · 24 帧完整 360° |
| 抠像质量 | 每帧前景占比 19.95% – 26.66%，背景估计 `rgb(242, 232, 222)` |
| 体素雕刻 | 614,340 个体素参与成网 · 格宽 0.01129 |
| 成品网格 | **78,366 个顶点 · 156,800 个三角面 · 235,156 条边** |
| 拓扑体检 | 开放边界 **0** 条 · 带符号体积 0.8839 · 水密 ✅ |
| 颜色 | 对 156,800 个面的每个顶点做多视角投影，回投出原片颜色 |
| 展台 | WebGL 实际绘制 156,800 个三角面，1 次 draw call，0 个 JS 错误 |
| 自动测试 | **8 passed**（修复、网格往返、GLB 结构、真实重建管线） |

全部数字都写在本仓库的 [`docs/report.json`](docs/report.json) 里，可以逐项对照。

---

## 三分钟上手

**前置条件**：Python ≥ 3.10；处理视频还需要 PATH 里有 `ffmpeg` 和 `ffprobe`（Windows 可 `winget install Gyan.FFmpeg`，macOS `brew install ffmpeg`）。没有 ffmpeg 也能玩：把透明 PNG 帧放进一个文件夹，直接喂给 `mend`。

```powershell
git clone https://github.com/passlife02/holomend.git
cd holomend
python -m venv .venv
.venv\Scripts\Activate.ps1        # macOS / Linux: source .venv/bin/activate
pip install -e ".[dev]"
pytest                             # 应该看到 8 passed

# 一行召唤一只属于你的小精灵：
holomend mend docs/demo.mp4 --out my-spirit
```

完成后打开 `my-spirit/studio.html`。你在终端会看到类似：

```text
◆ holomend · video → 24 帧 · 480×600 · 旋转方向 +1
◆ 规划体素：132×163×136 · 单元 0.01129 · 锚点 u=239.5
  ◆ 剪影雕刻  24/24 · 体素  614,340
◆ 表面成网：78,366 个顶点 · 156,800 个三角面 · 破边 0
◆ 颜色回投完成：24.8s（雕刻 17.8s）
◆ 已装进 docs
  模型  model.glb · model.obj · model.ply
  展台  studio.html  ← 双击，拖动它转圈圈
  体检  report.json · 用时 57.2s
```

> 时间取决于 CPU，这台测试机约 1 分钟。先用 `--resolution 96` 快速预览，满意再上 `160`；`192` 更细但更慢。源码也可以直接 `python -m holomend` 运行。

### 三种玩法，按需选择

<details open>
<summary><b>① 视频直出：一行变成 3D 模型 + 展台</b></summary>

```powershell
holomend mend path\to\turntable.mp4 --out my-spirit --resolution 160
```
</details>

<details>
<summary><b>② 想先看看抠得像不像？让 snap 把剪影摆出来</b></summary>

```powershell
holomend snap path\to\turntable.mp4 --out frames
```
你会得到 `frames/cutouts/frame_000.png …`（透明背景）、`frames/mattes/`（灰度蒙版）、一张深色底的 `frames/contact-sheet.png` 联络表和 `frames/snap-report.json`。确认边缘之后：

```powershell
holomend mend frames\cutouts --out my-spirit
```

RGBA 帧目录直接信任自身的 alpha，不再二次抠像。帧数至少 6 张，建议 16–48 张覆盖完整一圈。
</details>

<details>
<summary><b>③ 给破损的三角网格缝洞：repair 模式</b></summary>

```powershell
holomend repair examples\damaged.ply --out repaired
```
输出 `repaired.glb / .obj / .ply` 和一份修补报告。仓库里的 [`examples/damaged.ply`](examples/damaged.ply) 是从成品故意挖掉 1,155 个面得到的研究样本：

| 体检项 | 修补前 | 修补后 |
| :--- | ---: | ---: |
| 开放边界边 | 111 | **0** |
| 破洞环 | 1 个（111 条边） | **0** |
| 三角面 | 155,645 | 155,756 |
| 顶点 | 78,366 → 压紧为 77,844 | **77,845**（+1 个补丁骨点） |
| 封闭 closed | ❌ | ✅ |

算法：按无向边计数找只属于一个面的有向边界 → 串成闭合环 → 三边小洞直接反向补一面；更大的洞取边界顶点质心，按与原网格一致的绕序生成扇形三角面，新顶点继承洞沿平均色。`docs/repair-report.json` 是这次真实运行的记录。雕刻面自带的少量非流形接触边不会被强行抹掉，报告里的 `nonmanifold_edges` / `two_manifold` 会如实标出。
</details>

---

## 命令速查

```text
holomend snap   <video> --out frames
holomend mend   <video | RGBA帧目录> --out holomend-out
holomend repair <broken.obj | broken.ply> --out repaired
```

| `mend` 参数 | 默认 | 说明 |
| :--- | :--- | :--- |
| `--out DIR` | `holomend-out` | 模型、展台、报告都写到这里 |
| `--resolution N` | `160` | 体素格长边。64 很快但像手工软陶；192 更细更慢 |
| `--threshold T` | `0.5` | 剪影 alpha 的硬度阈值 |
| `--direction ±1` | `+1` | 原片里物体的旋转方向。颜色贴错半张脸时换成 `-1` |
| `--smooth N` | `12` | Taubin 平滑轮数，保体积、不把五官磨平 |
| `--matte key \| alpha \| rembg` | `key` | 纯色背景用 `key`；带透明通道的源用 `alpha`；任意真实背景可装 `.[ai]` 用 `rembg` |
| `--tolerance F` | 自动 | 背景色差阈值；默认由边框噪声自适应 |
| `--max-frames N` | `60` | 长视频会均匀采样到不超过 N 帧，不会傻傻算完整条 |
| `--max-edge N` | `640` | 解码长边上限，控制内存 |
| `--title` / `--title-en` / `--badge` | `灯守` / `LANTERN KEEPER` / `RECONSTRUCTED` | 展台上的名字和小徽标 |
| `--no-viewer` | 关 | 只要模型，不生成 `studio.html` |

其他可选能力：`--matte rembg` 需要额外安装 `pip install -e ".[ai]"`（rembg + onnxruntime，首次使用会下载分割模型）；也可以用自己的工具抠好图，直接喂 RGBA 帧目录，完全绕开视频依赖。

---

## 你的视频要怎么拍

- **一个纯色背景**（浅墙、背景纸、床单都行），颜色尽量均匀，主体不要贴着画面边缘。
- **主体完整入镜**，转满 360°，至少 8 个明显不同的角度；手办、玩偶、毛绒、杯子、手作小物都适合。
- 相机稳稳绕主体转，或者主体放转盘上转；保持同一高度、同一焦段、亮度别忽明忽暗。
- 正面朝镜头站好开始转，转完一整圈回到起点。拖影、运动模糊会直接变成毛边。

> 小建议：给视频起个名字，比如 `我的小狐狸.mp4`，然后用 `--title "小狐狸" --title-en "FOX" --badge "MENDED"`，展台就是它的了。

## 不想只是“复刻”：它和传统重建哪里不一样

- **剪影即雕塑**：没有特征点匹配、没有相机标定、没有神经网络，靠每个角度的轮廓一起向内削。逻辑简单到一张图就能讲清，所以也特别适合当作 3D 重建入门项目来读。
- **颜色不是贴图烘焙**：传统视觉外壳常常只有灰模，holomend 把每个顶点投回多张原片，用点积的 4 次方做锐化加权，让围巾的珊瑚红、外套的青绿自然过渡；背面的背包和黄灯笼也不会串成前脸的肤色。
- **展台不是通用 viewer 皮肤**：原片里的主色会被统计成 `RESCUED PALETTE` 四个小色点，展台的强调色、按钮、光晕随模型原片换色——给一只紫色小怪物，它就会长成紫色的房间。
- **修破洞也认真写进主流程**：`repair` 不依赖 trimesh/Open3D，纯数组实现有向边界环追踪与定向补面，并有单元测试盯着绕序、颜色和封闭性。

### 目录速览

```text
holomend/
├─ holomend/
│  ├─ video.py        ffmpeg/ffprobe 管道，解码为 RGBA 数组
│  ├─ matte.py        纯色背景估计、泛洪抠像、软蒙版；可选 rembg
│  ├─ reconstruct.py  转台规划、剪影雕刻、Surface Nets、Taubin、颜色回投
│  ├─ meshio.py       手写 OBJ / PLY / GLB(2.0) 读写
│  ├─ viewer.py       生成单文件 Three.js 离线展台（内联 three r128）
│  ├─ repair.py       破洞检测、定向扇形补面、压紧顶点
│  └─ cli.py          snap / mend / repair 命令行
├─ examples/
│  ├─ lantern_keeper.py     用纯 Python + Blender 造出原创 demo 角色并渲染
│  ├─ build_demo_video.py   把 24 张渲染拼成 docs/demo.gif 和 demo.mp4
│  └─ damaged.ply           成品挖洞后的修复练习样本
├─ docs/               离线展台、三套成品模型、渲染图、报告
├─ tests/              8 项 fast tests
└─ pyproject.toml      安装即用，依赖只有 numpy + Pillow
```

### 它是好玩的，不是全自动摄影测量

- 这是 **visual hull（视觉外壳）**：从所有轮廓推体积，能忠实还原“转一圈能看到的形状”，但两侧都凹进去、轮廓里看不出的区域会被外壳填满；细长镂空（比如灯笼提手的小孔）可能被糊上。
- 表面纹理会比原片柔和，像手捏的绒面软陶而不是 4K 扫描。想要更多细节，提高 `--resolution`、确保抠像干净，并给它均匀的柔光。
- `--direction` 决定把哪张原片贴到哪一侧。默认 `+1` 在本仓库 demo 上验证过；遇到左右颠倒就传 `-1`。
- demo 视频来自 [`examples/lantern_keeper.py`](examples/lantern_keeper.py) 的原创程序化手办，不是第三方素材；没有附带任何真人或商业 IP 模型。

---

## 致谢与来源

holomend 是一次 **灵感上的改编**：上游项目 [Hayato1031/asobi](https://github.com/Hayato1031/asobi)（MIT，Ruby，零依赖的创意编程小宝石：把物体变成艺术，把艺术变成可保存、可循环、可互动的对象）启发了这个项目的核心想法——把日常里一个转瞬的片段，认真做成一个可以被保存、旋转、反复把玩的小东西。

holomend 没有直接搬用 asobi 的 Ruby 代码，而是把这个想法带去了另一个方向：**从“把对象画成画”转向“把一段影像缝成真正的三维对象”**，用 Python + NumPy 从零实现了一套 CPU 视觉外壳重建、顶点着色、GLB/OBJ/PLY 导出、离线 WebGL 展台和网格修复工具。原项目的 MIT 版权与许可仍保留在 [`LICENSE`](LICENSE) 中；展台内联的 three.js r128 版权见 [`holomend/assets/THREE-LICENSE.txt`](holomend/assets/THREE-LICENSE.txt)。

<div align="center">
<sub>Designed & woven with care · passlife02 · 2026 · MIT</sub><br>
<sub><i>把一小段影像，缝成掌心的小精灵。</i></sub>
</div>
