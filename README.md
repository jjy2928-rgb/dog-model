# 🐶 강아지 품종 분류기 (Orange3 + Streamlit)

Orange3에서 만든 이미지 분류 모델을 웹앱으로 만든 프로젝트입니다.
강아지 사진을 올리면 10개 품종 중 무엇인지 확률과 함께 알려줍니다.

비글 · 복서 · 불독 · 닥스훈트 · 저먼 셰퍼드 · 골든 리트리버 · 래브라도 리트리버 · 푸들 · 로트와일러 · 요크셔 테리어

## 작동 원리

Orange3 워크플로 `Import Images → Image Embedding (Inception v3) → Logistic Regression`을 그대로 재현합니다.

1. 사진을 Orange와 같은 방식으로 전처리합니다 (RGB 변환, 299×299 크기 조정, JPEG).
2. Orange가 쓰는 임베딩 서버(`api.garaza.io`)에서 Inception v3 특징 2048개를 받아옵니다.
3. Orange 모델에서 꺼낸 로지스틱 회귀 가중치(`model_weights.npz`)로 품종 확률을 계산합니다.

Orange3 전체를 설치하지 않아도 되도록 모델의 가중치만 `model_weights.npz`로 저장해 두었습니다.

## 파일 구성

| 파일 | 설명 |
|---|---|
| `app.py` | Streamlit 웹앱 |
| `model_weights.npz` | Orange 모델(.pkcls)에서 추출한 가중치 |
| `convert_model.py` | 모델을 다시 학습했을 때 .pkcls → .npz로 변환하는 스크립트 |
| `requirements.txt` | 필요한 패키지 목록 |

## 내 컴퓨터에서 실행

```bash
pip install -r requirements.txt
streamlit run app.py
```

## GitHub + Streamlit Community Cloud 배포

1. GitHub에서 새 저장소를 만들고 이 폴더의 파일을 모두 올립니다.
2. https://share.streamlit.io 에 GitHub 계정으로 로그인합니다.
3. **Create app** → 저장소 선택 → Main file path에 `app.py` 입력 → **Deploy**

## 모델을 다시 학습했다면

Orange3가 설치된 PC에서 아래 명령으로 가중치 파일을 새로 만들고 GitHub에 다시 올리세요.

```bash
python convert_model.py 오렌지_분류.pkcls
```

> 주의: 이 모델은 Orange의 **Inception v3** 임베딩으로 학습되었습니다.
> Orange에서 다른 임베더(VGG, SqueezeNet 등)로 바꿔 학습했다면 `app.py`의 `EMBED_URL`과 `IMAGE_SIZE`도 함께 바꿔야 합니다.
