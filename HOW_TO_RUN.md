# 🚀 처음 해보는 사람도 3분 만에 따라하는 실행 가이드 (학부 1학년용)

이 문서는 코딩을 처음 배우는 **대학교 1학년생**도 위에서 아래로 그대로 따라 치기만 하면, 내 컴퓨터(Windows / Mac)나 웹 브라우저에서 **21자유도(팔 6관절 + 인간형 5손가락 로봇 손 15관절) 3D 로봇 시뮬레이터**를 바로 실행해 볼 수 있도록 만든 안내서입니다.

---

## 방법 A: 설치 없이 웹에서 10초 만에 바로 보기 (가장 쉬움!)

컴퓨터에 아무것도 설치할 필요 없이 인터넷 브라우저(Chrome, Edge 등)로 바로 볼 수 있습니다.

1. **웹 3D 시뮬레이터 바로 열기**
   - 👉 `https://marai-city.github.io/Digital-DNA-On-Device-Robotic-Arm-Simulator/`
   - *(GitHub 저장소 관리자가 처음 한 번만 `Settings → Pages → Source: GitHub Actions`를 켜두면 항상 열립니다.)*
2. **Google Colab에서 3D 비교 동영상 & 경량화 그래프 실행하기**
   - 👉 `https://colab.research.google.com/github/marAI-city/Digital-DNA-On-Device-Robotic-Arm-Simulator/blob/main/colab/evolve_digital_dna.ipynb`
   - 페이지가 열리면 상단 메뉴에서 **`런타임` → `모두 실행`**을 누르면 끝입니다! (구글 로그인만 필요)

---

## 방법 B: 내 컴퓨터에서 직접 코드 실행하기 (Windows 기준)

### 1단계: 필요한 프로그램 1개만 설치되어 있는지 확인하기
이 시뮬레이터는 **Node.js** 하나만 있으면 돌아갑니다. (복잡한 Python/CUDA/GPU 설치 필요 없음!)

1. 키보드에서 **`Win` 키**를 누르고 `PowerShell`을 검색해 **Windows PowerShell**을 엽니다.
2. 아래 명령어를 복사해서 붙여넣고 **Enter**를 누릅니다:
   ```powershell
   node -v
   ```
3. `v20.x.x` 또는 `v22.x.x`, `v26.x.x` 같은 숫자가 나오면 **설치 완료**입니다!
   - 만약 *"용어가 인식되지 않습니다"*라고 나오면 [https://nodejs.org](https://nodejs.org) 에서 **LTS 버전**을 받아 설치한 뒤 PowerShell을 다시 열어주세요.

---

### 2단계: 프로젝트 폴더로 이동하기
PowerShell에 아래 명령어를 복사해서 붙여넣고 **Enter**를 누릅니다.

- **이미 이 폴더가 내 PC에 있는 경우:**
  ```powershell
  cd C:\AgentWork\papers\261218_JCDE_DigitalDNA_RoboticArm\web
  ```
- **GitHub에서 새로 다운받아서 실행하는 경우:**
  ```powershell
  git clone https://github.com/marAI-city/Digital-DNA-On-Device-Robotic-Arm-Simulator.git
  cd Digital-DNA-On-Device-Robotic-Arm-Simulator\web
  ```

---

### 3단계: 필요한 라이브러리 설치하기 (최초 1회만!)
아래 명령어를 입력하고 **Enter**를 누릅니다 (인터넷 연결 필요, 약 10~20초 소요):
```powershell
npm install
```

---

### 4단계: 3D 로봇 시뮬레이터 실행하기!
아래 명령어를 입력하고 **Enter**를 누릅니다:
```powershell
npm run dev
```
화면에 아래처럼 주소가 나타나면 성공입니다:
```text
  ➜  Local:   http://localhost:5173/
```
이제 크롬(Chrome)이나 엣지(Edge) 브라우저를 열고 주소창에 **`http://localhost:5173`** 을 입력해 들어가세요!

*(종료하고 싶을 때는 PowerShell 창에서 `Ctrl + C`를 누르면 꺼집니다.)*

---

## 🎮 시뮬레이터 화면에서 꼭 눌러봐야 할 핵심 버튼 4가지

브라우저가 열리고 우측 상단이 초록색 **`500 Hz WASM Ready`**로 바뀌면 아래 순서대로 눌러보세요!

1. **로봇 손(15관절, 5손가락) 자세히 보기**
   - 3D 화면 우측 상단의 **`Close-up EE`** 버튼을 누르고 마우스 왼쪽 드래그로 돌려보면, 로봇 팔 끝에 달린 **인간형 5손가락 15관절 다관절 로봇 손(엄지·검지·중지·약지·소지)**이 실시간으로 움직이는 것을 볼 수 있습니다.
2. **2개 핵심 벤치마크 체험하기 (`▶ Run Next Trial`)**
   - **Task 1 (Baseball Grab & Roll Control)**: 매 트라이얼 광역 랜덤화되는 3D 커브볼을 5손가락으로 잡아 `+10 cm` 들어 올리고 `110°` 손목 롤 제어까지 수행합니다.
   - **Task 2 (Selective Blue-Ball Bin Pick-and-Place)**: 솔리드 벽면이 있는 Bin A의 빨간 공 2개는 건드리지 않고 파란 공만 5손가락으로 집어 Bin B로 옮깁니다.
3. **경량화 비율(%) & FLOPs 연산량 최종 비교표 보기**
   - 하단의 황금색 **`📊 4-Model Lightweighting & FLOPs Report`** 버튼을 누르세요!
   - 또는 **`⏩ Auto-Run 5 Trials`**가 끝나면 자동으로 결과창이 뜹니다.
   - 제안 모델(**Digital DNA: 761 파라미터, 6.18 KB JSON / 761 B INT8, 2.18 KFLOPs**)이 비교 대상 3종(**Static MLP**, **Edge Diffusion/ACT 12M**, **Cloud VLA 7B**) 대비 **몇 % 경량화되었는지, FLOPs 연산량이 몇 배 줄었는지** 한눈에 볼 수 있습니다.
4. **3D 실험 동영상 직접 녹화해서 저장하기**
   - 하단의 빨간색 **`🎬 Record T1→T2 Video`** 버튼을 누르면 Trial 1 → Trial 2 과정을 자동으로 3D 동영상으로 찍어서 화면에 재생해 주고 `.webm` 파일로 다운받을 수 있습니다.

---

## 🧪 자동 검증 테스트 & 3D 동영상 일괄 생성 명령어 (선택)

코드 수정 후 문제가 없는지 확인하고 싶다면 `web` 폴더에서 아래 명령어를 실행하세요:

```powershell
# 1) 21-DoF 물리 엔진, 5-Finger 잡기/선별, 4개 모델 경량화/FLOPs 단위 테스트 실행 (약 3초)
npm test

# 2) 배포용 프로덕션 빌드 확인 (약 2초)
npm run build

# 3) C99 엣지 MCU 펌웨어 FP32/INT8 동등성 검증
python ../edge_c/verify_c99_equivalence.py

# 4) Dual-Task 3D 학습 진행 동영상(.webm) 및 300-DPI 논문 그림 일괄 생성
node scripts/generate_jcde_figures.mjs
node scripts/record_dual_task_videos.mjs
```

---

## ❓ 자주 묻는 질문 (FAQ)

- **Q. PowerShell에서 `npm` 실행 시 "스크립트를 실행할 수 없습니다(ExecutionPolicy)" 오류가 떠요!**
  - A. PowerShell에 아래 한 줄을 입력하고 `Y`를 누른 뒤 다시 `npm install`을 실행하세요:
    ```powershell
    Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
    ```
- **Q. 화면이 검게 나오거나 3D가 느려요.**
  - A. Chrome/Edge 설정에서 **하드웨어 가속(WebGL)**이 켜져 있는지 확인해 주세요.
- **Q. 코드를 수정했는데 브라우저에 반영이 안 돼요.**
  - A. `npm run dev` 상태에서는 파일을 저장하면 자동 새로고침됩니다. 안 바뀌면 브라우저에서 `Ctrl + Shift + R` (강력 새로고침)을 눌러주세요.
