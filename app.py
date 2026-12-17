"""
🐶 강아지 품종 분류 웹앱 (Orange3 모델 기반)

Orange3에서 만든 모델 구조
  Import Images → Image Embedding(Inception v3) → Logistic Regression

이 앱은 같은 과정을 그대로 재현합니다.
  1) 업로드한 이미지를 Orange와 동일하게 전처리 (RGB, 299x299, JPEG)
  2) Orange의 임베딩 서버(api.garaza.io)에서 Inception v3 특징 2048개 추출
  3) Orange 모델에서 꺼낸 로지스틱 회귀 가중치(model_weights.npz)로 품종 예측
"""

import random
import uuid
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import streamlit as st
from PIL import Image, ImageOps

# ──────────────────────────────────────────────
# 기본 설정
# ──────────────────────────────────────────────
st.set_page_config(page_title="강아지 품종 분류기", page_icon="🐶", layout="centered")

APP_DIR = Path(__file__).parent
WEIGHTS_PATH = APP_DIR / "model_weights.npz"

EMBED_URL = "https://api.garaza.io/image/inception-v3"  # Orange Image Embedding 기본 서버
IMAGE_SIZE = (299, 299)                                   # Inception v3 입력 크기

KOREAN_NAMES = {
    "Beagle": "비글",
    "Boxer": "복서",
    "Bulldog": "불독",
    "Dachshund": "닥스훈트",
    "German_Shepherd": "저먼 셰퍼드",
    "Golden_Retriever": "골든 리트리버",
    "Labrador_Retriever": "래브라도 리트리버",
    "Poodle": "푸들",
    "Rottweiler": "로트와일러",
    "Yorkshire_Terrier": "요크셔 테리어",
}


# ──────────────────────────────────────────────
# 모델 불러오기
# ──────────────────────────────────────────────
@st.cache_resource
def load_model():
    w = np.load(WEIGHTS_PATH, allow_pickle=False)
    return w["coef"].astype(np.float64), w["intercept"].astype(np.float64), [str(c) for c in w["classes"]]


@st.cache_resource
def get_ids():
    # Orange 임베딩 서버가 요청에 붙이는 식별자 (machine / session)
    return uuid.uuid4().hex, str(random.randint(1, int(1e10)))


def predict_proba(embedding: np.ndarray) -> np.ndarray:
    coef, intercept, _ = load_model()
    z = embedding @ coef.T + intercept          # 로지스틱 회귀(다중 클래스) 점수
    z -= z.max()
    p = np.exp(z)
    return p / p.sum()                           # softmax → 확률


# ──────────────────────────────────────────────
# 이미지 → 임베딩
# ──────────────────────────────────────────────
def to_orange_jpeg(image: Image.Image) -> bytes:
    """Orange ImageEmbedder와 같은 방식으로 이미지를 전처리합니다."""
    image = ImageOps.exif_transpose(image)       # 휴대폰 사진 회전 보정
    if image.mode != "RGB":
        image = image.convert("RGB")
    image = image.resize(IMAGE_SIZE, Image.LANCZOS)
    buf = BytesIO()
    image.save(buf, format="JPEG")
    return buf.getvalue()


@st.cache_data(show_spinner=False, max_entries=200)
def get_embedding(jpeg_bytes: bytes) -> np.ndarray:
    machine_id, session_id = get_ids()
    last_error = None
    for retry in range(1, 4):
        try:
            r = requests.post(
                f"{EMBED_URL}?machine={machine_id}&session={session_id}&retry={retry}",
                data=jpeg_bytes,
                headers={"Content-Type": "image/jpeg"},
                timeout=60,
            )
            r.raise_for_status()
            emb = r.json().get("embedding")
            if emb is not None and len(emb) == 2048:
                return np.asarray(emb, dtype=np.float64)
            last_error = "서버 응답에 임베딩이 없습니다."
        except Exception as e:  # 네트워크 오류 등
            last_error = str(e)
    raise RuntimeError(f"이미지 임베딩에 실패했습니다: {last_error}")


# ──────────────────────────────────────────────
# 화면
# ──────────────────────────────────────────────
st.title("🐶 강아지 품종 분류기")
st.caption("Orange3에서 학습한 모델(Inception v3 임베딩 + 로지스틱 회귀)로 강아지 사진의 품종을 예측합니다.")

_, _, CLASSES = load_model()

with st.sidebar:
    st.header("ℹ️ 모델 정보")
    st.markdown(
        "- **임베딩**: Inception v3 (2048개 특징)\n"
        "- **분류기**: Logistic Regression\n"
        "- **학습 이미지**: 967장\n"
        f"- **분류 가능한 품종**: {len(CLASSES)}종"
    )
    st.markdown("\n".join(f"- {KOREAN_NAMES.get(c, c)} ({c.replace('_', ' ')})" for c in CLASSES))
    st.info("사진 속 강아지가 크고 선명하게 나올수록 정확도가 높아집니다.")

tab_upload, tab_camera = st.tabs(["📁 사진 올리기", "📷 카메라로 찍기"])
images = []
with tab_upload:
    files = st.file_uploader(
        "강아지 사진을 올려주세요 (여러 장 가능)",
        type=["jpg", "jpeg", "png", "webp", "bmp"],
        accept_multiple_files=True,
    )
    for f in files or []:
        images.append((f.name, f.getvalue()))
with tab_camera:
    shot = st.camera_input("카메라로 강아지를 찍어보세요")
    if shot is not None:
        images.append(("카메라 사진", shot.getvalue()))

if not images:
    st.write("👆 사진을 올리면 품종을 알려드려요.")
    st.stop()

for name, raw in images:
    st.divider()
    try:
        img = Image.open(BytesIO(raw))
        img.load()
    except Exception:
        st.error(f"'{name}' 파일을 이미지로 열 수 없습니다.")
        continue

    col_img, col_res = st.columns([1, 1.3])
    with col_img:
        st.image(ImageOps.exif_transpose(img), caption=name, width="stretch")

    with col_res:
        try:
            with st.spinner("분석 중..."):
                probs = predict_proba(get_embedding(to_orange_jpeg(img)))
        except RuntimeError as e:
            st.error(str(e))
            st.caption("잠시 후 다시 시도해 주세요. (Orange 임베딩 서버 연결 필요)")
            continue

        order = np.argsort(probs)[::-1]
        best = CLASSES[order[0]]
        st.subheader(f"🏆 {KOREAN_NAMES.get(best, best)}")
        st.metric("확신도", f"{probs[order[0]] * 100:.1f}%")
        if probs[order[0]] < 0.5:
            st.warning("확신도가 낮아요. 학습한 10개 품종이 아니거나 사진이 흐릿할 수 있어요.")

        st.markdown("**상위 3개 예측**")
        for i in order[:3]:
            st.progress(float(probs[i]), text=f"{KOREAN_NAMES.get(CLASSES[i], CLASSES[i])}  {probs[i] * 100:.1f}%")

    with st.expander("전체 품종별 확률 보기"):
        df = pd.DataFrame(
            {"품종": [KOREAN_NAMES.get(c, c) for c in CLASSES], "확률(%)": np.round(probs * 100, 2)}
        ).sort_values("확률(%)", ascending=False)
        st.bar_chart(df.set_index("품종"), horizontal=True)
