import os
import tempfile
from collections import Counter

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from ultralytics import YOLO

NAMES = {"D00": "Longitudinal crack", "D10": "Transverse crack",
         "D20": "Alligator crack", "D40": "Pothole"}
NUMBERS = {code: str(i) for i, code in enumerate(NAMES, start=1)}  # short labels drawn on frames
# box colour (RGB) and the label text colour that reads on it
COLORS = {"D00": ((230, 25, 75), (255, 255, 255)),   # red
          "D10": ((0, 130, 200), (255, 255, 255)),   # blue
          "D20": ((255, 225, 25), (0, 0, 0)),        # yellow
          "D40": ((60, 180, 75), (0, 0, 0))}         # green
IMG_EXT = {".jpg", ".jpeg", ".png"}
VID_EXT = {".mp4", ".avi", ".mov", ".mkv"}
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "best.pt")

st.set_page_config(page_title="Road Distress Detector", page_icon="🛣️", layout="wide")

def set_theme():
    # theme is a server-wide option: change it only on a real click, never on rerun
    st._config.set_option("theme.base", "dark" if st.session_state.dark else "light")
    st.session_state.theme_changed = True


if st.session_state.pop("theme_changed", False):
    st.rerun()  # the run after the click sends the new theme to the browser

st.session_state.dark = st.get_option("theme.base") != "light"
with st.sidebar:
    st.toggle("Dark theme", key="dark", on_change=set_theme)
st.markdown(
    """
    <style>
    .block-container {padding-top: 2.5rem; max-width: 1200px;}
    [data-testid="stMetric"] {background: rgba(128, 128, 128, 0.06);
                              border: 1px solid rgba(128, 128, 128, 0.2);
                              border-radius: 0.6rem; padding: 0.8rem 1rem;}
    [data-testid="stFileUploaderDropzone"] {min-height: 7rem;}
    [data-testid="stImageCaption"] {font-size: 0.8rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Pavement Distress Detection")
st.caption("Detects longitudinal, transverse and alligator cracks and potholes in road photos and videos.")


@st.cache_resource
def load_model(path):
    return YOLO(path)


def analyse(model, frame_bgr, conf):
    r = model.predict(frame_bgr, conf=conf, verbose=False)[0]
    labels = [model.names[int(c)] for c in r.boxes.cls]
    boxes = [(model.names[int(c)], float(p), *map(float, b))
             for c, p, b in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxyn)]
    return labels, boxes, draw(frame_bgr, r.boxes.xyxy.tolist(), labels)


def draw(frame_bgr, xyxy, labels):
    """Draw each box in its type's colour, tagged with the type's number only."""
    img = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    lw = max(2, round(sum(img.shape[:2]) / 600))
    scale = lw / 3
    for (x1, y1, x2, y2), name in zip(xyxy, labels):
        box, fg = COLORS.get(name, ((255, 255, 255), (0, 0, 0)))
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(img, p1, p2, box, lw, cv2.LINE_AA)
        text = NUMBERS.get(name, name)
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, lw)
        pad = lw * 2
        top = p1[1] - th - 2 * pad if p1[1] - th - 2 * pad >= 0 else p1[1]
        cv2.rectangle(img, (p1[0], top), (p1[0] + tw + 2 * pad, top + th + 2 * pad), box, -1)
        cv2.putText(img, text, (p1[0] + pad, top + th + pad), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, fg, lw, cv2.LINE_AA)
    return img


def where(x1, y1, x2, y2):
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    h = "left" if cx < 1 / 3 else "right" if cx > 2 / 3 else "centre"
    v = "far" if cy < 1 / 3 else "near" if cy > 2 / 3 else "mid"
    return f"{v} {h}"


def describe(boxes):
    """Plain-language description of one frame, built from its detections."""
    by_type = {}
    for name, p, *b in boxes:
        by_type.setdefault(NAMES.get(name, name), []).append((p, b))
    parts = []
    for name, dets in sorted(by_type.items(), key=lambda kv: -len(kv[1])):
        best = max(p for p, _ in dets)
        area = max((b[2] - b[0]) * (b[3] - b[1]) for _, b in dets)
        size = "large" if area > 0.10 else "medium" if area > 0.02 else "small"
        spots = sorted({where(*b) for _, b in dets})
        n = len(dets)
        parts.append(f"{n} {name.lower()}{'s' if n > 1 else ''} ({size}, "
                     f"{', '.join(spots)}; up to {best:.0%} confidence)")
    total = sum(len(d) for d in by_type.values())
    return f"{total} distress area{'s' if total > 1 else ''} found: " + "; ".join(parts) + "."


def sample_video(path, interval, max_frames):
    """Yield (time_in_seconds, frame) once every `interval` seconds."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(1, int(round(fps * interval)))
    idx, taken = 0, 0
    while taken < max_frames:
        if not cap.grab():
            break
        if idx % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            yield idx / fps, frame
            taken += 1
        idx += 1
    cap.release()


def run(files, model, conf, interval, max_frames):
    records = []  # one entry per analysed image / frame
    bar = st.progress(0.0, text="Starting...")

    for n, f in enumerate(files, start=1):
        ext = os.path.splitext(f.name)[1].lower()
        bar.progress((n - 1) / len(files), text=f"Processing {f.name} ({n}/{len(files)})")

        if ext in IMG_EXT:
            frame = cv2.imdecode(np.frombuffer(f.getvalue(), np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                st.warning(f"Could not read {f.name}")
                continue
            labels, boxes, img = analyse(model, frame, conf)
            records.append({"source": f.name, "time": None, "labels": labels, "boxes": boxes, "img": img})

        elif ext in VID_EXT:
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=ext)
            tmp.write(f.getvalue())
            tmp.close()
            try:
                for t, frame in sample_video(tmp.name, interval, max_frames):
                    labels, boxes, img = analyse(model, frame, conf)
                    records.append({"source": f.name, "time": t, "labels": labels, "boxes": boxes, "img": img})
            finally:
                os.remove(tmp.name)

    bar.empty()
    return records


with st.sidebar:
    st.header("Settings")
    conf = st.slider("Confidence threshold", 0.10, 0.90, 0.25, 0.05,
                     help="Detections below this confidence are ignored.")
    st.subheader("Video sampling")
    interval = st.number_input("Take one frame every (seconds)", 0.2, 30.0, 1.0, 0.1)
    max_frames = st.number_input("Max frames per video", 10, 1000, 300, 10)

up, act = st.columns([4, 1], vertical_alignment="center")
files = up.file_uploader(
    "Upload photos and/or videos",
    type=[e.strip(".") for e in IMG_EXT | VID_EXT],
    accept_multiple_files=True,
    label_visibility="collapsed",
)
go = act.button("Run detection", type="primary", disabled=not files, width="stretch", icon="▶️")
if st.session_state.get("records") is not None and act.button("Clear results", width="stretch"):
    del st.session_state.records
    st.rerun()

if go:
    if not os.path.exists(MODEL_PATH):
        st.error("Model file best.pt not found next to app.py.")
        st.stop()
    st.session_state.records = run(files, load_model(MODEL_PATH), conf, interval, int(max_frames))

records = st.session_state.get("records")
if records is None:
    st.info("Upload at least one photo or video, then click **Run detection**.")
    st.stop()

with st.sidebar:
    st.subheader("Legend")
    st.markdown("  \n".join(
        f"<span style='display:inline-block;width:0.8em;height:0.8em;border-radius:2px;"
        f"background:rgb{COLORS[code][0]}'></span> **{NUMBERS[code]}** = {name}"
        for code, name in NAMES.items()), unsafe_allow_html=True)

# ---------- summary ----------
total = len(records)
if total == 0:
    st.warning("Nothing could be analysed.")
    st.stop()

with_distress = [r for r in records if r["labels"]]
counts = Counter(NAMES.get(l, l) for r in records for l in r["labels"])
share = len(with_distress) / total

st.divider()
st.subheader("Road summary")

# indicative thresholds only, not from any standard
if not with_distress:
    st.success("No distress detected.", icon="✅")
elif share < 0.10:
    st.info("Minor distress", icon="ℹ️")
elif share < 0.40:
    st.warning("Moderate distress", icon="⚠️")
else:
    st.error("Significant distress, needs attention", icon="🚧")

if counts:
    kinds = [f"{n} {k.lower()}{'s' if n > 1 else ''}" for k, n in counts.most_common()]
    worst = Counter(r["source"] for r in with_distress).most_common(1)[0]
    confs = [p for r in records for _, p, *_ in r["boxes"]]
    text = (f"Distress was found in {len(with_distress)} of {total} images/frames ({share:.0%}). "
            f"Detected: {', '.join(kinds)}. The most common type is "
            f"**{counts.most_common(1)[0][0].lower()}**. ")
    if len({r['source'] for r in records}) > 1:
        text += f"**{worst[0]}** has the most affected images/frames ({worst[1]}). "
    times = [r["time"] for r in with_distress if r["time"] is not None]
    if len(times) == 1:
        text += f"In the videos, distress appears at {times[0]:.1f}s. "
    elif times:
        text += f"In the videos, distress appears between {min(times):.1f}s and {max(times):.1f}s. "
    text += f"Average detection confidence is {np.mean(confs):.0%}."
    st.markdown(text)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Images / frames analysed", total)
c2.metric("With distress", len(with_distress))
c3.metric("Share with distress", f"{share:.0%}")
c4.metric("Total detections", sum(counts.values()))

if not counts:
    st.stop()

overview, frames, table = st.tabs(["Overview", f"Frames with distress ({len(with_distress)})", "Data"])

with overview:
    df = pd.DataFrame({"Distress type": list(counts), "Detections": list(counts.values())})
    df = df.sort_values("Detections", ascending=False)
    left, right = st.columns([2, 3])
    left.dataframe(df, hide_index=True, width="stretch")
    right.bar_chart(df.set_index("Distress type"), horizontal=True, height=220)
    st.caption("A distress visible in consecutive frames is counted in each of them.")

with frames:
    pick = st.pills("Filter by type", sorted(counts), selection_mode="multi",
                    label_visibility="collapsed")
    shown = [r for r in with_distress
             if not pick or {NAMES.get(l, l) for l in r["labels"]} & set(pick)]
    limit = 24
    cols = st.columns(3)
    for i, r in enumerate(shown[:limit]):
        when = "" if r["time"] is None else f" @ {r['time']:.1f}s"
        with cols[i % 3]:
            st.image(r["img"])
            st.markdown(f"**{r['source']}{when}**  \n{describe(r['boxes'])}")
    if len(shown) > limit:
        st.caption(f"Showing {limit} of {len(shown)} frames.")

with table:
    rows = pd.DataFrame([{
        "Source": r["source"],
        "Time (s)": None if r["time"] is None else round(r["time"], 1),
        **{name: sum(NAMES.get(l, l) == name for l in r["labels"]) for name in NAMES.values()},
    } for r in records])
    _, dl = st.columns([4, 1])
    dl.download_button("Download CSV", rows.to_csv(index=False), "distress_results.csv",
                       "text/csv", width="stretch", icon="⬇️")
    st.dataframe(rows, hide_index=True, width="stretch")
