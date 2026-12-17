"""
Orange3 모델(.pkcls) → model_weights.npz 변환 스크립트

웹앱은 Orange3 없이 가볍게 돌도록 로지스틱 회귀 가중치만 사용합니다.
Orange에서 모델을 다시 학습했다면, Orange가 설치된 PC에서 아래처럼 실행해
model_weights.npz를 새로 만든 뒤 GitHub에 다시 올리세요.

    python convert_model.py 오렌지_분류.pkcls
"""
import pickle
import sys

import numpy as np

path = sys.argv[1] if len(sys.argv) > 1 else "오렌지_분류.pkcls"
with open(path, "rb") as f:
    model = pickle.load(f)  # Orange3가 설치된 환경에서 실행해야 합니다

skl = model.skl_model
np.savez_compressed(
    "model_weights.npz",
    coef=skl.coef_.astype(np.float32),
    intercept=skl.intercept_.astype(np.float32),
    classes=np.array(model.domain.class_var.values),
    features=np.array([a.name for a in model.domain.attributes]),
)
print("저장 완료: model_weights.npz", skl.coef_.shape, list(model.domain.class_var.values))
