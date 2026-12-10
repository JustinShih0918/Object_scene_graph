"""MD-SG (code: OSG) in three parts -- perception, scene graph, memory -- with
navigation condensed to one strip. The final arms as they run on feat/model-slim
(5402b34): `mfv2_osg_slim` (Benchmark v2) and `dualmap_osg_slim` (DualMap).

Every label was read off the composed presets, the code they select and the
runs that measured them (outputs/mfv2_slim, outputs/dmv2/dmSlim_*,
outputs/fps_clean, outputs/prior_v2, outputs/dmv2/pass1_runs); the ms tags are
the clean one-sim-per-card means in outputs/fps_clean. It is a transcription,
not a query of the config: when a final arm changes, edit the labels.

    python3 scripts/render_architecture_zh.py               # -> docs/figures/architecture_zh.{png,pdf,svg}
    python3 scripts/render_architecture_zh.py --docs        # also docs/assets/architecture_zh.png

The labels are Chinese, so it needs Noto Sans TC (OFL; Regular, Medium, Bold) in
`data/fonts/` or `$OSG_FONT_DIR`:

    mkdir -p data/fonts && cd data/fonts
    curl -s "https://fonts.googleapis.com/css2?family=Noto+Sans+TC:wght@400;500;700" \\
      | grep -o 'https://[^)]*\\.ttf' | paste - - - \\
      | { read r m b; curl -so NotoSansTC-Regular.ttf $r; curl -so NotoSansTC-Medium.ttf $m;
          curl -so NotoSansTC-Bold.ttf $b; }

It refuses to save a figure with text spilling out of its box.
"""
import argparse
import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyBboxPatch, Polygon

ROOT = Path(__file__).resolve().parents[1]
ARGS = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ARGS.add_argument("--out", type=Path, default=ROOT / "docs" / "figures")
ARGS.add_argument("--docs", action="store_true",
                  help="also write the PNG that docs/ARCHITECTURE.md embeds (docs/assets/)")
ARGS = ARGS.parse_args()
FONTS = Path(os.environ.get("OSG_FONT_DIR", ROOT / "data" / "fonts"))
for weight in ("Regular", "Medium", "Bold"):
    if not (FONTS / f"NotoSansTC-{weight}.ttf").exists():
        raise SystemExit(f"missing {FONTS}/NotoSansTC-{weight}.ttf -- see this script's docstring")
F_REG = FontProperties(fname=str(FONTS / "NotoSansTC-Regular.ttf"))
F_MED = FontProperties(fname=str(FONTS / "NotoSansTC-Medium.ttf"))
F_BOLD = FontProperties(fname=str(FONTS / "NotoSansTC-Bold.ttf"))
MONO = FontProperties(family="DejaVu Sans Mono")

W, H = 1500, 790
INK, INK2, MUTED = "#1f2a30", "#46555d", "#7a888f"
BAND, EDGE, ARROW = "#eef1f3", "#9aa7ae", "#5d6b72"
CORE, CORE_FILL = "#0f7c6e", "#e3f4f0"      # beliefs that evidence revises
V2, DM = "#2f63b8", "#c2620c"

fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(H, 0)
ax.axis("off")
fig.patch.set_facecolor("white")
fig.canvas.draw()
REN = fig.canvas.get_renderer()
INV = ax.transData.inverted()
_texts = []      # (artist, box) pairs for the overflow check


def rect(x, y, w, h, fill, edge, lw=1.2, ls="-", r=7, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fill, ec=edge, lw=lw, ls=ls, zorder=z))


def width(t):
    bb = t.get_window_extent(REN)
    (x0, _), (x1, _) = INV.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
    return x1 - x0


def text(x, y, s, size=8.4, font=F_REG, color=INK, ha="left", va="top", box=None, z=5):
    t = ax.text(x, y, s, fontproperties=font, fontsize=size, color=color,
                ha=ha, va=va, zorder=z, linespacing=1.38)
    if box is not None:
        _texts.append((t, box))
    return t


def chip(x, y, tag):
    """A filled `v2` / `DM` label: what follows runs on that arm only."""
    color = V2 if tag == "v2" else DM
    w = 20 if tag == "v2" else 23
    rect(x, y + 1.5, w, 13, color, color, lw=0, r=3, z=6)
    ax.text(x + w / 2, y + 8.2, tag, fontproperties=F_BOLD, fontsize=7.0,
            color="white", ha="center", va="center", zorder=7)
    return w + 5


def rich(x, y, s, size=8.0, color=INK2, font=F_REG, box=None):
    """One line with `{v2}` / `{DM}` chips anywhere in it."""
    cx = x
    for part in re.split(r"(\{v2\}|\{DM\})", s):
        if not part:
            continue
        if part in ("{v2}", "{DM}"):
            cx += chip(cx, y, part[1:-1])
        else:
            cx += width(text(cx, y, part, size=size, color=color, font=font, box=box))
    return cx


def node(x, y, w, h, title, lines=(), *, mono=None, core=False, tsize=9.8, bsize=8.1, ms=None):
    fill, edge, lw, tcol = (CORE_FILL, CORE, 1.5, CORE) if core else ("white", EDGE, 1.1, INK)
    rect(x, y, w, h, fill, edge, lw=lw)
    box = (x, y, w, h)
    rich(x + 11, y + 8, title, size=tsize, color=tcol, font=F_BOLD, box=box)
    if ms:
        text(x + w - 9, y + 10, ms, size=7.0, font=MONO, color=MUTED, ha="right", box=box)
    cy = y + 11 + tsize * 1.39 + 3
    if mono:
        text(x + 11, cy, mono, size=7.7, font=MONO, color=INK2, box=box)
        cy += 15
    for line in lines:
        rich(x + 11, cy, line, size=bsize, box=box)
        cy += bsize * 1.39 * 1.36
    return box


def arrow(pts, color=ARROW, lw=1.4, ls="-", z=3):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=z, solid_capstyle="butt",
            solid_joinstyle="miter")
    (x0, y0), (x1, y1) = pts[-2], pts[-1]
    d = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5 or 1.0
    ux, uy = (x1 - x0) / d, (y1 - y0) / d
    L, Wd = 9, 4.4
    bx, by_ = x1 - ux * L, y1 - uy * L
    ax.add_patch(Polygon([(x1, y1), (bx - uy * Wd, by_ + ux * Wd), (bx + uy * Wd, by_ - ux * Wd)],
                         closed=True, fc=color, ec=color, zorder=z))


def panel(x, y, w, h, zh, en, sub):
    rect(x, y, w, h, BAND, "none", r=12, z=0)
    t = text(x + 16, y + 12, zh, size=14, font=F_BOLD)
    text(x + 22 + width(t), y + 17, en, size=10.5, font=F_MED, color=MUTED)
    text(x + 16, y + 40, sub, size=8.4, color=INK2)


# ------------------------------------------------------------------ title
t = text(20, 14, "MD-SG（程式碼：OSG）", size=11.5, font=F_BOLD)
text(30 + width(t), 16.5, "感知把每張 keyframe 變成偵測；場景圖把偵測放進每一層的地圖；"
                "記憶讓這張圖跨時間可以是錯的、被發現、被修正。導航只查記憶決定下一步。",
     size=9.0, color=INK2)

PY, PH = 46, 474                      # the three panels
PW = 440
X1 = 20
X2 = X1 + PW + (W - 40 - 3 * PW) / 2
X3 = W - 20 - PW
IX, IW = 14, PW - 28                  # node inset inside a panel

# ------------------------------------------------------------------ perception
panel(X1, PY, PW, PH, "感知", "Perception", "每張 keyframe：移動 ≥ 0.25 m 或轉 ≥ 30°（幾乎每一步）")
x, w = X1 + IX, IW
y = PY + 66
p_in = node(x, y, w, 58, "輸入：RGB-D ＋ 位姿", ["相機位姿由模擬器給"],
            mono="1280×960 · HFOV 79° · depth 0.5–5 m · cam h 0.88 m")
y += 58 + 11
p_det = node(x, y, w, 58, "YOLOE-11L-seg @1280",
             ["固定詞彙 47 類 ＋ 目標名稱 → 框、遮罩、分數"], ms="49 ms")
y += 58 + 11
p_rp = node(x, y, w, 118, "FastSAM-s ＋ MobileCLIP-S2",
            ["① 區域提案：目標一直沒被叫出名字時，切出所有區塊，",
             "　 最像目標文字的（cos ≥ 0.24）當成目標偵測",
             "② 外觀比對：截圖 vs「目標 ／ 常見干擾類」，由記憶呼叫",
             "　 {v2}審舊 track、STOP 閘門　{DM}候選排序",
             "同一個 MobileCLIP-S2，不是另一個模型"], ms="53 ms")
y += 118 + 11
p_st = node(x, y, w, 72, "樓梯與樓層",
            ["YOLOE「stairs」遮罩 → 上樓梯；深度低於地板 → 下樓梯",
             "站立高度 → 現在在第幾層"])

# ------------------------------------------------------------------ scene graph
panel(X2, PY, PW, PH, "場景圖", "Scene graph", "每一層一份，每張 keyframe 更新")
x, w = X2 + IX, IW
y = PY + 66
g_occ = node(x, y, w, 72, "佔據格 ＋ frontier",
             ["0.05 m 一格，障礙物高 0.15–1.5 m，每一幀用深度更新",
              "已知與未知的邊界 = frontier"], ms="24 ms")
y += 72 + 11
g_obj = node(x, y, w, 72, "物件層",
             ["偵測的遮罩 → 3D 點 → 關聯成 track",
              "橢球 ＋ 融合點雲　{v2}V0 設定　{DM}R2 設定"], ms="59 / 191 ms")
y += 72 + 11
g_h = node(x, y, w, 90, "階層：樓層 → 房間 → 容器 → 物件",
           ["房間：佔據格分割，每 10 張 keyframe 一次",
            "容器：可以放東西的表面（桌、床、櫃）",
            "物件掛在支撐它的容器上"], ms="21 ms")
y += 90 + 11
g_st = node(x, y, w, 90, "樓梯與層間連通",
            ["樓梯格聚成樓梯段，標成可走",
             "兩層的高度圖 → 可以逐階走的樓梯路徑",
             "舊地圖裡走過的樓梯優先"])

# ------------------------------------------------------------------ memory
panel(X3, PY, PW, PH, "記憶", "Memory", "跨時間保留：存檔、信念、證據修正")
x, w = X3 + IX, IW
y = PY + 66
m_snap = node(x, y, w, 104, "pass 1 存檔 → pass 2 每集讀回",
              ["pass 1 在靜態佈局建圖：{v2}ASCENT 開車、OSG 同步建",
               "　　{DM}nav_agent 自己走，再用 R2 設定重播",
               "讀回時存在信念上限 p = 0.82，之後物件被移走",
               "{v2}舊的目標 track 先審一次　{DM}被壓低的拉回 0.5"])
y += 104 + 8
m_pres = node(x, y, w, 88, "物件：存在 p 與身分",
              ["看到 +；該看到卻沒看到 −；被擋住或沒看 → 不動",
               "p ≥ 0.45 且被否定 < 2 次，才可以當候選",
               "{v2}外觀比對說不是 → 讀一次負值、身分 +1"], core=True)
y += 88 + 8
m_srch = node(x, y, w, 56, "容器：搜尋信念 b",
              ["親和先驗 × 同房間 ×4；看過沒找到 b ← b·(1−d)"], core=True)
y += 56 + 8
m_floor = node(x, y, w, 56, "樓層：樓層信念 P_k",
               ["P_k ∝ (w·a_k + (1−w)/K)·(1−d·c_k)，a_k 來自該層目標的 p"], core=True)
y += 56 + 8
m_att = node(x, y, w, 56, "attempt：最多 3 次",
             ["STOP 沒成功 → 那個 track 讀負值、身分 +1，地圖保留"], core=True)

# ------------------------------------------------------------------ between the panels
gx1 = (X1 + PW, X2)
gx2 = (X2 + PW, X3)
arrow([(gx1[0], 250), (gx1[1], 250)])
text(sum(gx1) / 2, 214, "偵測、遮罩\n深度點、樓層", size=7.6, color=MUTED, ha="center")
arrow([(gx2[0], 300), (gx2[1], 300)])
text(sum(gx2) / 2, 264, "track、容器\n樓層", size=7.6, color=MUTED, ha="center")
arrow([(gx2[1], 150), (gx2[0], 150)], color=CORE)
text(sum(gx2) / 2, 114, "開場載入\n舊地圖", size=7.6, color=CORE, ha="center")

# ------------------------------------------------------------------ navigation, condensed
NY, NH = 558, 168
rect(20, NY, W - 40, NH, BAND, "none", r=12, z=0)
t = text(36, NY + 12, "導航", size=14, font=F_BOLD)
text(42 + width(t), NY + 17, "Navigation（濃縮）", size=10.5, font=F_MED, color=MUTED)
text(36, NY + 40, "查記憶決定去哪；看到的回寫成證據", size=8.4, color=INK2)

n_mov = node(36, NY + 66, 300, 88, "移動",
             ["A* 路徑 → PointNav（深度 ＋ 目標 ρ, θ）",
              "前進 0.25 m · 轉 30° · 抬頭／低頭 · STOP"])
DX = 400
rect(DX, NY + 10, W - 36 - DX, NH - 20, "none", "#b9c4ca", lw=1.0, ls=(0, (4, 3)), r=10, z=0.5)
text(DX + 12, NY + 18, "決定去哪（三選一）", size=8.6, font=F_MED, color=INK2)
bw = (W - 36 - DX - 24 - 2 * 12) / 3
n1 = node(DX + 12, NY + 44, bw, 110, "有候選 → 接近 → STOP",
          ["走到看得到它的觀察點（0.35–2.0 m）",
           "{v2}STOP 前 MobileCLIP-S2 閘門",
           "{DM}0.9 m 內看到就停，差一點再補幾步",
           "到了沒看到 → 近看一圈 → 缺席證據"])
n2 = node(DX + 24 + bw, NY + 44, bw, 110, "沒候選 → 搜尋",
          ["可能放它的容器表面與 frontier",
           "一起依 b·d / c 排序（d 看到機率、c 路程）",
           "都沒有 → 原地轉，等地圖長大"])
n3 = node(DX + 36 + 2 * bw, NY + 44, bw, 110, "別層 ≥ 1.8 倍 → 換樓層",
          ["走到樓梯口，沿樓梯路徑逐階爬",
           "到新的一層，換那一層的地圖"])
arrow([(DX, NY + 110), (336, NY + 110)])
text(368, NY + 92, "目標點", size=7.6, color=MUTED, ha="center")

# memory <-> navigation, navigation -> perception
arrow([(X3 + 250, PY + PH), (X3 + 250, NY + 10)], color=CORE)
text(X3 + 258, PY + PH + 9, "查：候選、搜尋點、要去的樓層", size=7.6, color=CORE)
arrow([(X3 + 70, NY + 10), (X3 + 70, PY + PH)], color=CORE)
text(X3 + 62, PY + PH + 9, "回寫：看到／沒看到、attempt 失敗", size=7.6, color=CORE, ha="right")
arrow([(318, NY + 66), (318, PY + PH)])
text(326, PY + PH + 9, "動作 → 模擬器 → 下一幀", size=7.6, color=MUTED)

# ------------------------------------------------------------------ legend, footer
lx = 20
ly = H - 46
rect(lx, ly, 14, 14, CORE_FILL, CORE, lw=1.4, r=3)
text(lx + 20, ly - 0.5, "會被證據修正的信念", size=8.0, color=INK2)
chip(lx + 150, ly - 1, "v2")
text(lx + 175, ly - 0.5, "只在 Benchmark v2（mfv2_osg_slim）", size=8.0, color=INK2)
chip(lx + 400, ly - 1, "DM")
text(lx + 428, ly - 0.5, "只在 DualMap（dualmap_osg_slim）", size=8.0, color=INK2)
text(W - 20, ly - 0.5, "pass 2 不呼叫 LLM、VLM，也不連任何模型伺服器", size=8.0, color=INK2, ha="right")
text(20, H - 10, "Benchmark v2 135 / 219（seeds 42–44）· DualMap 236 / 372（seeds 12–13）· "
                 "一張卡只跑一個 sim、含模擬器：v2 3.7、DualMap 2.3 步/秒 · ms 為每次呼叫的實測（物件層 v2 / DualMap）",
     size=7.6, color=MUTED, va="bottom")
text(W - 20, H - 10, "feat/model-slim 5402b34", size=7.4, color=MUTED, va="bottom", ha="right", font=MONO)


# ------------------------------------------------------------------ check, save
def overflow():
    fig.canvas.draw()
    bad = []
    for t, (x, y, w, h) in _texts:
        bb = t.get_window_extent(REN)
        (x0, y1), (x1, y0) = INV.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
        if x0 < x - 0.5 or x1 > x + w - 4 or y0 < y - 0.5 or y1 > y + h - 2:
            bad.append((t.get_text(), round(x1 - (x + w), 1), round(y1 - (y + h), 1)))
    return bad


bad = overflow()
for b in bad:
    print("OVERFLOW", b)
if bad:
    raise SystemExit(1)
ARGS.out.mkdir(parents=True, exist_ok=True)
for ext in ("png", "pdf", "svg"):
    fig.savefig(ARGS.out / f"architecture_zh.{ext}", dpi=200 if ext == "png" else 100,
                facecolor="white")
if ARGS.docs:
    fig.savefig(ROOT / "docs" / "assets" / "architecture_zh.png", dpi=150, facecolor="white")
print("wrote", ARGS.out / "architecture_zh.{png,pdf,svg}")
