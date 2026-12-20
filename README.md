# Ballet Motion Classification (AIML Final Project)

**성예정 / 20246178 — 인공지능과 머신러닝**

MediaPipe BlazePose 3D world landmarks를 이용하여 Plié, Port de Bras, Développé 세 가지 발레 기본 동작을 분류하는 PyTorch MLP 프로젝트입니다. 기존 제공 MLP를 기준으로 전처리, 관절 각도, Dropout, 좌표 정규화 및 해부학적 운동 특징을 비교합니다. 최종 모델은 `body_motion`입니다.

## 1. 환경 설치

Python **3.10**, FFmpeg/FFprobe (PATH에서 실행 가능), MediaPipe 0.10.21 및 PyTorch가 필요합니다. 다음 명령은 README.md가 있는 프로젝트 루트(저장소 최상위 폴더)를 기준으로 합니다.

```bash
conda create -n ai_ml_final python=3.10 -y
conda activate ai_ml_final
conda install -c conda-forge ffmpeg -y
pip install -r requirements.txt
```

기존 동일 이름 가상환경이 있으면 새로 생성하지 않고 활성화합니다. FFmpeg와 FFprobe가 PATH에서 실행되는지 확인합니다.

## 2. 데이터 및 라벨

- `Ballet_Motion_Dataset.xlsx`: 후보 24개 영상의 출처, 선정된 17개 영상의 ID·세부 동작·촬영 구도·사용 시간.
- Plié (0): 6개, Port de Bras (1): 5개, Développé (2): 6개.
- 원본 영상 단위 Train 11개 / Val 3개 / 기존 Test 3개. 해당 윈도우 수는 231/85/43개입니다.
- 알려진 동일 제작자 PL_009/PB_002는 Train에 함께 배정합니다.
- 30fps 선형 보간, 30프레임 윈도우, stride 15프레임.
- `data/dataset_refined/labels.json`, `split_manifest.csv` 및 `window_index_*.csv`에 라벨 및 분할을 저장합니다.
- GitHub 저장소에 원본 영상, 자체 촬영 영상이나 데모 영상은 포함하지 않습니다. 출처에서 필요한 영상만 로컬에 다운로드할 수 있습니다.

## 3. 재현 순서

제출본에는 17개 클립의 3D 키포인트, 전처리 결과, 데이터셋, 라벨, 분할 및 모델 가중치가 포함되어 있습니다. 원본 영상 및 데모 영상은 제출 규정에 따라 제외했습니다.

### 빠른 재현 (저장된 데이터셋으로 학습 및 진단)

원본 영상을 다시 다운로드하지 않아도 아래 학습 명령으로 실험을 재현할 수 있습니다. 기존 학습 가중치와 결과를 보존하려면 저장소의 복사본에서 실행합니다.

```bash
python scripts/p3_train_mlp.py
python scripts/p3_2_joint_angle_experiment.py
python scripts/p3_3_dropout_experiment.py
python scripts/p3_4_normalization_experiment.py
python scripts/p3_5_visibility_motion_experiment.py
```

### 원본 영상 준비와 전처리 (처음부터 재현하는 경우)

공개 영상에 접근할 수 있는 네트워크 환경에서 실행합니다. 원본 링크 및 선정 타임스탬프는 Excel에 기록되어 있습니다.

```bash
python scripts/p1_create_raw_keypoints.py
python scripts/p1_1_extract_keypoints.py
python scripts/p1_3_motion_refinement.py
python scripts/p1_4_foot_stabilization.py
python scripts/p2_create_dataset.py
```

`p1_3_motion_refinement.py`는 원래 p1_2의 높이 보정과 adaptive temporal smoothing을 수행합니다. p1_4는 비교용 foot stabilization을 생성합니다. p2는 세 전처리 variant의 영상 단위 분할과 윈도우를 생성합니다. 기존 키포인트가 있더라도 p1_3은 영상의 FPS를 읽기 때문에 원본 출처에서 자른 영상이 로컬에 필요합니다.

### 학습 및 비교 실험

```bash
python scripts/p3_train_mlp.py
python scripts/p3_2_joint_angle_experiment.py
python scripts/p3_3_dropout_experiment.py
python scripts/p3_4_normalization_experiment.py
python scripts/p3_5_visibility_motion_experiment.py
```

기존 공개 영상에 대한 진단 결과 재현:

```bash
python scripts/p3_train_mlp.py --final-test target
python scripts/p3_train_mlp.py --final-test refined
python scripts/p3_train_mlp.py --final-test stabilized
python scripts/p3_2_joint_angle_experiment.py --final-test
python scripts/p3_3_dropout_experiment.py --final-test
python scripts/p3_4_normalization_experiment.py --diagnostic-test hip_centered
python scripts/p3_4_normalization_experiment.py --diagnostic-test hip_centered_scaled
```

기존 Test는 개발 과정에서 이미 확인한 영상이므로 결과는 독립 일반화 성능이 아니라 **진단 결과**로 해석합니다. 최종 외부 평가에 사용하는 새 영상으로 재학습하거나 정규화 통계를 다시 계산하지 않습니다.

## 4. 최종 학습 모델 및 데모 실행

최종 모델: `checkpoints/body_motion/best_mlp.pth`
특징 정의 및 훈련 통계: `results/mlp_preprocessing/body_motion/feature_config.json`

새 영상은 로컬 `data/external_test/self_test.mp4`에 놓습니다. 자동 분할은 제출용 자체 촬영본의 시간(6–12, 16–31, 33–52초) 기준입니다.

```bash
python scripts/p4_3_external_test.py
```

다른 영상은 `--video path/to/video.mp4 --times 시작1 끝1 시작2 끝2 시작3 끝3`로 구간을 지정하거나 Plié, Port de Bras, Développé 순서로 개별 MP4를 지정합니다. 입력 영상은 제출본에 포함되어 있지 않으므로 직접 준비해야 합니다.

```bash
python scripts/p4_3_external_test.py --clips pl.mp4 pb.mp4 dv.mp4
```

`results/external_test/<실행시간>/`에 clip_predictions.csv, window_predictions.csv, summary.json과 스켈레톤 및 예측 라벨이 표시된 MP4가 생성됩니다. 저장소에는 CSV/JSON을 보존하고 MP4는 올리지 않습니다.

UI 시각화는 외부 테스트 실행으로 생성된 결과 폴더를 지정하여 실행합니다. 아래 명령의 `RUN_ID`를 방금 실행한 결과 폴더명으로 변경합니다.

```bash
python scripts/p4_4_external_demo_original.py --run results/external_test/RUN_ID
```

`results/ballet_demo_body_motion_diagnostic.html`은 UI 생성 코드가 사용하는 템플릿이므로 삭제하지 않습니다. 템플릿에는 영상 파일이 내장되어 있지 않으며, 새 외부 테스트 영상으로 UI를 생성합니다. 실행 후 생성된 HTML을 브라우저에서 열어 원본 영상, 관절 오버레이, 예측 확률 및 윈도우별 결과를 확인합니다.

기존 제출용 자체 촬영 영상 결과의 CSV/JSON은 `results/external_test/20261220_233402/`에 보존되어 있습니다. 동일 영상 파일은 제출본에 포함하지 않았으므로 기존 촬영 결과를 영상과 함께 재생하려면 해당 영상이 별도로 필요합니다.

## 5. 결과 요약

| 모델 | Val window (85) | 기존 공개 영상 진단 window (43) | 기존 공개 영상 진단 clip (3) |
|---|---:|---:|---:|
| Baseline target | 91.76% | 18.60% | 2/3 |
| Refined | 95.29% | 18.60% | 2/3 |
| Stabilized | 92.94% | 18.60% | 2/3 |
| Joint angles | 85.88% | 18.60% | 2/3 |
| Joint angles + Dropout | 88.24% | 18.60% | 2/3 |
| Hip centered | 88.24% | 18.60% | 2/3 |
| Hip centered + scale | 88.24% | 18.60% | 2/3 |
| Body motion (최종) | 90.59% | 97.67% | 3/3 |
| Body visibility | 89.41% | 62.79% | 2/3 |

### 새로운 독립 자체 촬영 영상 (2026-12-20)

| 실제 클래스 | 예측 | 평균 Softmax 점수 | 윈도우 정답 |
|---|---|---:|---:|
| Plié | Plié | 75.47% | 9/11 |
| Port de Bras | Port de Bras | 93.96% | 28/29 |
| Développé | Développé | 99.15% | 37/37 |

- 클립 정확도: 3/3 (100%)
- 윈도우 정확도: 74/77 (96.10%)
- 포즈 검출 성공률: 1200/1200 프레임 (100%)
- 한 사람의 한 촬영 세션에서 얻은 3개 클립이며, 겹치는 윈도우는 독립 표본이 아닙니다.
- 정지 및 동작 전환 구간에서 총 3개 윈도우 오분류가 남습니다.
