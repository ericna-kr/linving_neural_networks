# 살아 움직이는 신경망 (Living Neural Networks) — 실습 코드 저장소

『살아 움직이는 신경망 — 스파이크에서 미분방정식까지』의 실습 코드를 담은 저장소입니다.
전체 코드는 원래 하나의 Google Colab 노트북(`living_neural_networks.ipynb`)으로 작성·실행되었으며,
이 저장소에서는 **장(챕터)마다 독립적으로 열어 바로 실행할 수 있도록** 노트북을 장별로 분리했습니다.

## 폴더 구조

```
linving_neural_networks/
├── README.md
├── ch00/  ch00.ipynb   0장. 공통 환경 설정 (참고용 원본 — 각 장 노트북에 이미 포함되어 있어 별도 실행 불필요)
├── ch01/  ch01.ipynb   1장. 신경망은 시간을 어떻게 잃어버렸는가
├── ch02/  ch02.ipynb   2장. 동적 시스템과 미분방정식의 언어
├── ch04/  ch04.ipynb   4장. 스파이킹 뉴런의 내부 — LIF에서 Hodgkin–Huxley까지
├── ch05/  ch05.ipynb   5장. 스파이크에 정보를 담는 방법 — 부호화 (+ 5장 보충: 실제 MNIST)
├── ch06/  ch06.ipynb   6장. SNN은 어떻게 학습하는가 (+ 6장 보충: 실제 MNIST 28x28)
├── ch07/  ch07.ipynb   7장. 뉴로모픽 컴퓨팅 (+ 7장 보충: 실제 MNIST 에너지 대리 지표)
├── ch08/  ch08.ipynb   8장. 잔차 신경망에서 미분방정식으로
├── ch09/  ch09.ipynb   9장. Neural ODE의 학습 — Adjoint와 그 대가
├── ch10/  ch10.ipynb   10장. Neural ODE의 확장 — CDE, SDE, Latent ODE, 연속 정규화 흐름
├── ch11/  ch11.ipynb   11장. Liquid Neural Network의 직관과 LTC
├── ch12/  ch12.ipynb   12장. CfC와 Neural Circuit Policy
├── ch13/  ch13.ipynb   13장. Reservoir·상태공간 모델과 Liquid Foundation Model
├── ch14/  ch14.ipynb   14장. 데이터만으로는 부족한 이유 — 과학적 머신러닝의 등장
├── ch15/  ch15.ipynb   15장. Physics-Informed Neural Network의 원리
├── ch16/  ch16.ipynb   16장. PINN으로 미분방정식 풀기
├── ch17/  ch17.ipynb   17장. PINN의 잔존 문제
├── ch18/  ch18.ipynb   18장. PINN의 확장 — PIKAN·자기적응 가중·Causal PINN·연산자 학습
├── ch19/  ch19.ipynb   19장. Universal Differential Equation
├── ch20/  ch20.ipynb   20장. 보존법칙을 학습하는 신경망 — Hamiltonian·Lagrangian
├── ch21/  ch21.ipynb   21장. Neural Operator — 함수에서 함수로
├── ch22/  ch22.ipynb   22장. 미분 가능한 시뮬레이션
└── ch23/  ch23.ipynb   23장. SNN·Neural ODE·Liquid NN·PINN 비교
```

> 3·24·25장은 개념·비교·전망을 다루는 장으로 실습 코드가 없어 별도 노트북이 없습니다.

## 각 노트북이 "단독 실행 가능"한 이유

원래 한 개의 Colab 노트북을 위에서 아래로 순서대로 실행하면, 이전 셀에서 만든 함수·변수가
이후 장에서도 메모리에 남아있어 그대로 재사용되었습니다. 이 저장소처럼 장별로 파일을 나누면
그 상태가 사라지므로, 아래 두 가지를 모든 장 노트북 맨 앞부분에 **그대로 다시 포함**했습니다.

1. **공통 환경 설정 (0장)** — 모든 노트북에 예외 없이 포함됩니다.
   - 실행 환경/디바이스 확인, 나눔글꼴 설치 및 `matplotlib` 한글 폰트 설정(그래프의 한글이 깨지지 않도록),
     `snntorch`·`torchdiffeq`·`torchcde`·`ncps`·`deepxde`·`torchvision` 설치, 결과 저장 폴더 생성,
     공통 색상 팔레트와 그래프 헬퍼 함수(`new_fig`, `fix_log_ticks`) 정의.
2. **이전 장에서 정의된, 이 장이 실제로 필요로 하는 코드** — 정적 분석으로 각 장의 코드가 실제로 참조하는
   이전 장의 함수·변수를 추적해, 필요한 장에만 그 정의 셀을 다시 포함했습니다.
   - **6장**: 5장에서 정의한 `load_real_mnist()`(실제 MNIST 로더)를 재사용 → 6장 노트북에 포함.
   - **7장**: 5장의 `load_real_mnist()`와, 6장 보충에서 학습한 실제 MNIST용 SNN 모델(`mnist_model`)·평가
     데이터(`Xte_m_t`, `yte_m_t`, `mnist_device`)를 재사용 → 7장 노트북에 두 장의 코드를 모두 포함했습니다.
     (즉 7장 노트북을 실행하면 6장 보충의 학습이 내부적으로 한 번 더 실행됩니다.)
   - 그 밖의 장들은 공통 설정(색상 팔레트, `new_fig` 등) 외에 다른 장의 코드를 필요로 하지 않습니다.

이 매핑은 노트북 전체를 AST(추상 구문 트리)로 정적 분석해 "정의된 적 없는 이름을 참조하는 지점"을
찾아내는 방식으로 검증했습니다. 그 결과 모든 장 노트북에서 정의되지 않은 이름 참조(= 단독 실행 시
`NameError`가 날 만한 지점)가 없는 것을 확인했습니다.

## 원본 노트북에서 바로잡은 부분

- **18장**: 원본 노트북의 두 번째 그림 셀이 (같은 Colab 세션에 남아있던) 17장의 변수(`xs`, `up_good` 등)를
  실수로 그대로 참조해, 사실상 17장의 "초기조건 위반" 그림을 다시 그리고 있었습니다. 장별로 분리하면
  이 변수들이 존재하지 않아 오류가 나므로, 18장 자신의 결과(`up_bad`/`up_sa`, 고정 가중 vs 자기적응 가중)로
  바로잡아 다시 그리도록 수정했습니다. 그래프 저장 파일명도 `fig18_ic_violation.png`로 분리했습니다.

## 실행 방법

1. 각 폴더의 `.ipynb` 파일을 Google Colab에서 엽니다(GitHub에 올린 뒤에는 파일 페이지에서 "Open in Colab" 배지나
   `https://colab.research.google.com/github/ericna-kr/linving_neural_networks/blob/main/ch05/ch05.ipynb` 형식의
   주소로 바로 열 수 있습니다).
2. 런타임 유형을 GPU(T4 등)로 바꾸는 것을 권장합니다(없어도 CPU로 동작하지만 4~7·9·16~18장은 느려질 수 있습니다).
3. "런타임 > 모두 실행"으로 위에서 아래까지 그대로 실행합니다. 맨 위 공통 설정 셀들이 항상 먼저 실행됩니다.

## 검증 환경(책의 부록 C 기준)

| 패키지 | 버전 |
| --- | --- |
| PyTorch | 2.11.0+cu128 (Colab, Tesla T4) |
| snntorch / torchdiffeq / torchcde / ncps / deepxde | `%pip install -q snntorch torchdiffeq torchcde ncps deepxde torchvision`로 버전 고정 없이 설치 |

패키지 버전은 시간이 지나면 최신 버전으로 바뀔 수 있습니다. 코드의 구조와 결론은 재현되지만, 소수점 이하
수치는 라이브러리 버전·하드웨어·난수 시드에 따라 달라질 수 있습니다.

## GitHub에 올리기

이 zip을 압축 해제한 뒤, 아래 순서로 이 저장소에 올릴 수 있습니다.

```bash
cd linving_neural_networks
git init
git add .
git commit -m "Add per-chapter notebooks for 살아 움직이는 신경망"
git branch -M main
git remote add origin https://github.com/ericna-kr/linving_neural_networks.git
git push -u origin main
```

이미 원격 저장소에 커밋이 있다면 `git init` 대신 `git clone https://github.com/ericna-kr/linving_neural_networks.git`으로
받은 뒤 이 폴더의 내용을 그 안에 복사하고 `git add . && git commit && git push`를 실행하세요.

> 참고: 요청하신 저장소 주소가 `linving_neural_networks`(living이 아니라 linving)로 되어 있습니다. 오탈자가
> 아니라면 그대로 두시면 되고, 오탈자라면 GitHub에서 저장소 이름을 변경하거나 새로 만드신 뒤 위 `origin` 주소만
> 바꿔 사용하시면 됩니다.
</content>
