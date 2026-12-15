"""Generate Ridha project assets (architecture diagram, social banner, promo video frames).

Rendered locally with Pillow so text is exact and no cloud/balance is needed.
Run:  python docs/generate_assets.py   (from the project root)
Then ffmpeg is invoked to assemble docs/media/demo-promo.mp4.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "docs" / "images"
MEDIA = ROOT / "docs" / "media"
IMAGES.mkdir(parents=True, exist_ok=True)
MEDIA.mkdir(parents=True, exist_ok=True)

GREEN = (4, 106, 56)
GREEN_D = (3, 85, 48)
GREEN_L = (231, 239, 233)
GOLD = (166, 128, 43)
INK = (15, 36, 25)
GREY = (90, 110, 100)
WHITE = (255, 255, 255)
CREAM = (250, 248, 240)

ARIAL = "/System/Library/Fonts/Supplemental/Arial.ttf"
ARIAL_B = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"


def font(size, bold=False):
    return ImageFont.truetype(ARIAL_B if bold else ARIAL, size)


def wrap(draw, text, fnt, max_w):
    words, lines, cur = text.split(), [], ""
    for w in words:
        trial = f"{cur} {w}".strip()
        if draw.textlength(trial, font=fnt) <= max_w:
            cur = trial
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def box(draw, x, y, w, h, title, subtitle="", fill=WHITE, border=GREEN, tcolor=INK):
    draw.rounded_rectangle([x, y, x + w, y + h], radius=14, fill=fill, outline=border, width=3)
    tf = font(21, bold=True)
    draw.text((x + w / 2, y + h / 2 - (14 if subtitle else 0)), title, font=tf, fill=tcolor, anchor="mm")
    if subtitle:
        sf = font(14)
        draw.text((x + w / 2, y + h / 2 + 18), subtitle, font=sf, fill=GREY, anchor="mm")


def arrow(draw, p1, p2, color=GREEN, dashed=False, width=3):
    import math

    x1, y1 = p1
    x2, y2 = p2
    if dashed:
        total = math.hypot(x2 - x1, y2 - y1)
        steps = max(int(total // 14), 1)
        for i in range(steps):
            if i % 2:
                continue
            sx = x1 + (x2 - x1) * i / steps
            sy = y1 + (y2 - y1) * i / steps
            ex = x1 + (x2 - x1) * (i + 1) / steps
            ey = y1 + (y2 - y1) * (i + 1) / steps
            draw.line([sx, sy, ex, ey], fill=color, width=width)
    else:
        draw.line([x1, y1, x2, y2], fill=color, width=width)
    ang = math.atan2(y2 - y1, x2 - x1)
    h = 12
    for da in (math.radians(150), math.radians(-150)):
        draw.line([x2, y2, x2 + h * math.cos(ang + da), y2 + h * math.sin(ang + da)], fill=color, width=width)


# ---------------------------------------------------------------- architecture
def architecture():
    W, H = 1600, 900
    img = Image.new("RGB", (W, H), WHITE)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 8], fill=GREEN)

    d.text((60, 40), "Ridha — AI Customer Support for Nakhla Retail", font=font(34, True), fill=GREEN)
    d.text((60, 86), "LangGraph multi-agent workflow · DeepSeek V4.1 Flash (TokenHarbor) · Qdrant RAG · human approval gate",
           font=font(17), fill=GREY)

    bw, bh = 240, 96
    console = (60, 340)
    guard = (340, 340)
    sup = (620, 340)
    order = (900, 170)
    policy = (900, 340)
    refund = (900, 510)
    answer = (1180, 340)
    human = (1180, 540)

    box(d, *console, bw, bh, "Support console", "FastAPI + Jinja · SAR", fill=GREEN_L)
    box(d, *guard, bw, bh, "Guard", "rules + NeMo rails", fill=CREAM, border=GOLD)
    box(d, *sup, bw, bh, "Supervisor", "classify · route · facts")
    box(d, *order, bw, bh, "Order agent", "PostgreSQL lookup")
    box(d, *policy, bw, bh, "Policy agent", "Qdrant RAG")
    box(d, *refund, bw, bh, "Refund agent", "eligibility + interrupt", fill=CREAM, border=GOLD)
    box(d, *answer, bw, bh, "Answer agent", "DeepSeek V4.1 Flash", fill=CREAM, border=GOLD)
    box(d, *human, bw, bh, "Human reviewer", "approve / reject", fill=(238, 242, 255), border=(99, 102, 241))

    def right(b):
        return (b[0] + bw, b[1] + bh / 2)

    def left(b):
        return (b[0], b[1] + bh / 2)

    def bottom(b):
        return (b[0] + bw / 2, b[1] + bh)

    def top(b):
        return (b[0] + bw / 2, b[1])

    arrow(d, right(console), left(guard))
    arrow(d, right(guard), left(sup))
    arrow(d, right(sup), left(order))
    arrow(d, right(sup), left(policy))
    arrow(d, right(sup), left(refund))
    arrow(d, right(order), left(answer))
    arrow(d, right(policy), left(answer))
    arrow(d, right(refund), left(answer))
    arrow(d, bottom(refund), top(human))
    arrow(d, right(human), (answer[0] + bw / 2, human[1] + bh / 2))
    d.line([answer[0] + bw / 2, human[1] + bh / 2, answer[0] + bw / 2, answer[1] + bh], fill=GREEN, width=3)

    # datastores (referenced by the agents above)
    pg = (300, 660)
    qd = (620, 660)
    box(d, *pg, bw, bh, "PostgreSQL", "orders · events · checkpoints", fill=(238, 244, 240))
    box(d, *qd, bw, bh, "Qdrant", "company-policy · memory", fill=(238, 244, 240))
    d.text((300, 780), "Order agent reads / Refund agent writes PostgreSQL  ·  Policy agent reads Qdrant",
           font=font(16), fill=GREY)

    # legend
    ly = 830
    d.text((60, ly), "LLM — read/draft only", font=font(16, True), fill=GOLD)
    d.text((360, ly), "deterministic", font=font(16, True), fill=GREEN_D)
    d.text((600, ly), "human approval before any write", font=font(16, True), fill=(79, 70, 229))
    d.text((60, ly + 30), "Fictional Saudi retailer · synthetic data · amounts in SAR · 15% VAT",
           font=font(15), fill=GREY)

    out = IMAGES / "architecture.png"
    img.save(out)
    return out


# ---------------------------------------------------------------- social banner
def gradient_bg(w, h, top=GREEN_D, bottom=GREEN):
    img = Image.new("RGB", (w, h))
    for y in range(h):
        t = y / max(h - 1, 1)
        img.paste(tuple(int(top[i] + (bottom[i] - top[i]) * t) for i in range(3)), (0, y, w, y + 1))
    return img


def social():
    W, H = 1200, 630
    img = gradient_bg(W, H)
    d = ImageDraw.Draw(img, "RGBA")
    # subtle geometric motif
    for i in range(0, W + 60, 60):
        d.line([i, 0, i - 200, H], fill=(255, 255, 255, 14), width=2)
    d.ellipse([W - 320, -140, W + 120, 300], outline=(255, 255, 255, 26), width=3)
    d.ellipse([W - 250, -70, W + 60, 240], outline=(255, 255, 255, 20), width=3)

    # chat bubble motif
    bx, by = 80, 300
    d.rounded_rectangle([bx, by, bx + 150, by + 110], radius=24, fill=(255, 255, 255, 235))
    d.polygon([(bx + 30, by + 108), (bx + 60, by + 108), (bx + 30, by + 150)], fill=(255, 255, 255, 235))
    d.ellipse([bx + 96, by + 40, bx + 128, by + 72], fill=GREEN)  # check dot
    d.line([bx + 102, by + 56, bx + 110, by + 66], fill=WHITE, width=6)
    d.line([bx + 110, by + 66, bx + 124, by + 48], fill=WHITE, width=6)

    d.text((260, 150), "Ridha", font=font(96, True), fill=WHITE)
    d.text((266, 255), "AI Customer Support for Nakhla Retail", font=font(30, True), fill=(226, 240, 232))
    d.text((266, 305), "Saudi Arabia · Riyadh · Jeddah · Dammam · SAR", font=font(22), fill=(200, 224, 210))
    d.text((266, 360), "LangGraph · DeepSeek · Qdrant · Human approval", font=font(22, True), fill=(255, 255, 255))
    d.text((80, 540), "An independent Forward Deployed Engineering case study · synthetic data",
           font=font(18), fill=(200, 224, 210))

    out = IMAGES / "social-preview.png"
    img.save(out)
    return out


# ---------------------------------------------------------------- video frames
def title_frame():
    W, H = 1280, 720
    img = gradient_bg(W, H)
    d = ImageDraw.Draw(img, "RGBA")
    for i in range(0, W + 60, 64):
        d.line([i, 0, i - 220, H], fill=(255, 255, 255, 12), width=2)
    d.text((W / 2, 300), "Ridha", font=font(120, True), fill=WHITE, anchor="mm")
    d.text((W / 2, 400), "AI Customer Support for Nakhla Retail", font=font(34, True), fill=(226, 240, 232), anchor="mm")
    d.text((W / 2, 460), "LangGraph · DeepSeek · Qdrant · Human approval", font=font(24), fill=(210, 230, 220), anchor="mm")
    return img


def feature_frame():
    W, H = 1280, 720
    img = Image.new("RGB", (W, H), WHITE)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 10], fill=GREEN)
    d.text((W / 2, 90), "What it does", font=font(46, True), fill=GREEN, anchor="mm")
    items = [
        ("🧠", "Multi-agent routing", "Supervisor sends each message to order / policy / refund"),
        ("📚", "Grounded answers", "RAG over Qdrant policy retrieval"),
        ("🔒", "Human approval gate", "Refunds pause until a reviewer approves — audited"),
        ("🛡️", "Guardrails", "Blocks prompt-injection and secret exfiltration"),
    ]
    y = 200
    for icon, title, sub in items:
        d.rounded_rectangle([120, y, W - 120, y + 100], radius=16, fill=GREEN_L)
        d.text((170, y + 50), icon, font=font(40), anchor="mm")
        d.text((240, y + 32), title, font=font(26, True), fill=INK, anchor="lm")
        d.text((240, y + 68), sub, font=font(19), fill=GREY, anchor="lm")
        y += 120
    return img


def frame_with_image(bg_title, src_path):
    W, H = 1280, 720
    img = Image.new("RGB", (W, H), WHITE)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 70], fill=GREEN)
    d.text((40, 35), bg_title, font=font(26, True), fill=WHITE, anchor="lm")
    src = Image.open(src_path).convert("RGB")
    avail_w, avail_h = W - 80, H - 130
    scale = min(avail_w / src.width, avail_h / src.height)
    src = src.resize((int(src.width * scale), int(src.height * scale)))
    img.paste(src, ((W - src.width) // 2, 90 + (avail_h - src.height) // 2))
    return img


def video(arch_png, social_png):
    frames = [
        ("title", title_frame()),
        ("arch", frame_with_image("Architecture", arch_png)),
        ("features", feature_frame()),
        ("social", frame_with_image("Ridha — AI Customer Support", social_png)),
    ]
    tmp = MEDIA / "_frames"
    tmp.mkdir(exist_ok=True)
    concat = []
    durations = {"title": 3, "arch": 4, "features": 5, "social": 3}
    for name, im in frames:
        p = tmp / f"{name}.png"
        im.save(p)
        concat.append(f"file '{p}'\nduration {durations[name]}")
    concat.append(f"file '{tmp / 'social.png'}'\nduration 1")
    listfile = tmp / "concat.txt"
    listfile.write_text("\n".join(concat) + "\n")
    out = MEDIA / "demo-promo.mp4"
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(listfile),
         "-vf", "fps=30,format=yuv420p", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out)],
        check=True, capture_output=True,
    )
    return out


if __name__ == "__main__":
    a = architecture()
    s = social()
    v = video(a, s)
    print("architecture:", a)
    print("social:      ", s)
    print("video:       ", v)
