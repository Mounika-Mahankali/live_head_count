import streamlit as st
from ultralytics import YOLO
import cv2
import os
import time
from datetime import datetime
import pandas as pd

# ── folders ──────────────────────────────────────────────────────────────────
os.makedirs("live_frames", exist_ok=True)
os.makedirs("live_results", exist_ok=True)


# ── model ─────────────────────────────────────────────────────────────────────
try:
    model = YOLO(r"C:\Users\MOUNIKA\Desktop\Training\video_processing\head_count(improvized )\best (6).pt")
except Exception as e:
    st.error(f"❌ Failed to load model: {e}")
    st.stop()

# ── helpers ───────────────────────────────────────────────────────────────────
def detect_heads(image):
    try:
        results = model(image, conf=0.15, imgsz=1280)
    except Exception as e:
        raise RuntimeError(f"Model inference failed: {e}")
    boxes = results[0].boxes.xyxy.cpu().numpy()

    filtered = []
    for box in boxes:
        x1, y1, x2, y2 = box
        keep = True
        for fb in filtered:
            fx1, fy1, fx2, fy2 = fb
            inter = max(0, min(x2, fx2) - max(x1, fx1)) * max(0, min(y2, fy2) - max(y1, fy1))
            union = (x2-x1)*(y2-y1) + (fx2-fx1)*(fy2-fy1) - inter
            if union > 0 and inter / union > 0.4:
                keep = False
                break
        if keep:
            filtered.append(box)

    annotated = image.copy()
    for box in filtered:
        x1, y1, x2, y2 = map(int, box)
        cx, cy = (x1+x2)//2, (y1+y2)//2
        cv2.circle(annotated, (cx, cy), 6, (0, 255, 0), -1)

    count = len(filtered)
    cv2.putText(annotated, f"Head Count: {count}", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    return annotated, count


def open_stream(url: str):
    try:
        src = int(url) if url.strip().isdigit() else url
        cap = cv2.VideoCapture(src)
        return cap if cap.isOpened() else None
    except Exception as e:
        st.error(f"❌ Error opening stream: {e}")
        return None


# ── UI ────────────────────────────────────────────────────────────────────────
st.title("📷 Head Count — IP Webcam")

# ── sidebar config ────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")
    stream_url = st.text_input(
        "Stream URL",
        value="http://192.168.137.55:8080/video",
        help="IP Webcam URL  |  or enter 0 for laptop webcam"
    )
    interval = st.slider("Capture every (seconds)", 10, 120, 60)
    st.markdown("---")
    st.info("💡 Tip: append `/video` to the IP Webcam URL for the MJPEG stream")

# ── session state ─────────────────────────────────────────────────────────────
if "running" not in st.session_state:
    st.session_state.running = False
if "log" not in st.session_state:
    st.session_state.log = []          # list of {time, count, frame_path}

col1, col2 = st.columns(2)
if col1.button("▶ Start Monitoring", disabled=st.session_state.running):
    st.session_state.running = True
if col2.button("⏹ Stop", disabled=not st.session_state.running):
    st.session_state.running = False

# ── live display placeholders ─────────────────────────────────────────────────
frame_placeholder = st.empty()
status_placeholder = st.empty()
table_placeholder  = st.empty()

# ── main loop ─────────────────────────────────────────────────────────────────
if st.session_state.running:
    cap = open_stream(stream_url)

    if cap is None:
        st.error("❌ Cannot connect to stream. Check the URL and Wi-Fi.")
        st.session_state.running = False
    else:
        last_capture = time.time() - interval   # capture immediately on start
        status_placeholder.info("🟢 Stream connected — monitoring…")

        while st.session_state.running:
            try:
                ret, frame = cap.read()
            except Exception as e:
                status_placeholder.warning(f"⚠️ Frame read error: {e} — retrying…")
                time.sleep(1)
                continue

            if not ret:
                status_placeholder.warning("⚠️ Frame read failed — retrying…")
                time.sleep(1)
                continue

            now = time.time()

            # ── show live preview (every loop iteration) ──────────────────
            frame_placeholder.image(
                cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                caption="Live Feed",
                use_container_width=True
            )

            # ── capture + detect every `interval` seconds ─────────────────
            if now - last_capture >= interval:
                last_capture = now
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

                # save raw frame
                frame_path = os.path.join("live_frames", f"frame_{timestamp}.jpg")
                try:
                    cv2.imwrite(frame_path, frame)
                except Exception as e:
                    status_placeholder.warning(f"⚠️ Failed to save frame: {e}")

                # detect
                try:
                    annotated, count = detect_heads(frame)
                except RuntimeError as e:
                    status_placeholder.error(f"❌ {e}")
                    time.sleep(1)
                    continue

                # save result
                result_path = os.path.join("live_results", f"result_{timestamp}.jpg")
                try:
                    cv2.imwrite(result_path, annotated)
                except Exception as e:
                    status_placeholder.warning(f"⚠️ Failed to save result: {e}")

                # log entry
                st.session_state.log.append({
                    "Time": timestamp,
                    "Head Count": count,
                    "Frame": frame_path,
                    "Result": result_path
                })

                status_placeholder.success(f"✅ [{timestamp}]  Head Count: **{count}**")

                # show latest annotated result
                frame_placeholder.image(
                    cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                    caption=f"Detection at {timestamp} — Count: {count}",
                    use_container_width=True
                )

            # ── update log table ──────────────────────────────────────────
            if st.session_state.log:
                df = pd.DataFrame(st.session_state.log)[["Time", "Head Count"]]
                table_placeholder.dataframe(df[::-1], use_container_width=True)

            time.sleep(0.03)   # ~30 fps preview

        cap.release()
        status_placeholder.info("⏹ Monitoring stopped.")

# ── history table when not running ───────────────────────────────────────────
if not st.session_state.running and st.session_state.log:
    st.subheader("📊 Session Log")
    df = pd.DataFrame(st.session_state.log)[["Time", "Head Count"]]
    st.dataframe(df[::-1], use_container_width=True)

    csv = df.to_csv(index=False).encode()
    st.download_button("⬇ Download CSV", csv, "headcount_log.csv", "text/csv")
