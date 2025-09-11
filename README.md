# 📚 AI 스토리 작가

사용자가 이야기의 시작 문장을 입력하면 AI가 자동으로 창의적인 뒷이야기를 완성해주는 웹애플리케이션입니다.

## ✨ 주요 기능

- 🤖 **AI 스토리 생성**: Google Gemini API를 사용한 창의적인 이야기 완성
- 🎨 **아름다운 UI**: 감성적이고 따뜻한 색상 테마의 반응형 디자인
- ⌨️ **편리한 입력**: Enter 키 지원, 실시간 글자수 카운트, 입력 검증
- 📋 **복사 기능**: 생성된 이야기를 클립보드에 복사
- 🔄 **새로 시작**: 한 번의 클릭으로 모든 내용 초기화
- 📱 **모바일 지원**: 반응형 디자인으로 모든 기기에서 사용 가능

## 🚀 시작하기

### 1. API 키 설정

1. [Google AI Studio](https://makersuite.google.com/app/apikey)에 접속
2. Google 계정으로 로그인
3. "Create API Key" 버튼 클릭
4. 생성된 API 키를 복사
5. `config.js` 파일을 열어 `GEMINI_API_KEY` 변수에 API 키 입력

```javascript
const GEMINI_API_KEY = '여기에_발급받은_API_키_입력';
```

### 2. 웹서버 실행

로컬 웹서버를 실행하여 애플리케이션을 실행하세요:

```bash
# Python 3 사용
python -m http.server 8000

# 또는 Python 2 사용
python -m SimpleHTTPServer 8000

# 또는 Node.js 사용 (http-server 설치 필요)
npx http-server
```

### 3. 브라우저에서 접속

웹서버가 실행되면 브라우저에서 `http://localhost:8000`으로 접속하세요.

## 📁 파일 구조

```
VIBE0911 GEMINI STORY/
├── index.html          # 메인 HTML 파일
├── style.css           # CSS 스타일시트
├── script.js           # JavaScript 로직
├── config.js           # API 설정 및 상수
└── README.md           # 프로젝트 문서
```

## 🎯 사용 방법

1. **이야기 시작 문장 입력**: 텍스트 영역에 최소 10자 이상의 시작 문장을 입력하세요
2. **이야기 만들기**: "✨ 이야기 만들기" 버튼을 클릭하거나 Ctrl+Enter를 누르세요
3. **결과 확인**: AI가 생성한 완성된 이야기를 확인하세요
4. **복사하기**: "📋 복사하기" 버튼으로 이야기를 클립보드에 복사할 수 있습니다
5. **새로 시작**: "🗑️ 새로 시작" 버튼으로 모든 내용을 초기화할 수 있습니다

## ⚙️ 설정 옵션

`config.js` 파일에서 다음 설정을 조정할 수 있습니다:

- **temperature**: 창의성 수준 (0.0 ~ 1.0, 기본값: 0.8)
- **maxOutputTokens**: 최대 출력 길이 (기본값: 1000)
- **topK, topP**: 토큰 선택 다양성 조정

## 🛠️ 기술 스택

- **Frontend**: HTML5, CSS3, Vanilla JavaScript
- **AI API**: Google Gemini Pro
- **Font**: Noto Serif KR (Google Fonts)
- **Design**: 반응형 웹 디자인, CSS Grid/Flexbox

## 🎨 디자인 특징

- **색상 테마**: 골드, 베이지, 크림 톤의 따뜻한 색상
- **타이포그래피**: 읽기 좋은 serif 폰트 사용
- **애니메이션**: 부드러운 페이드인/아웃 효과
- **반응형**: 모바일, 태블릿, 데스크톱 모든 기기 지원

## 🔧 문제 해결

### API 키 관련 오류
- API 키가 올바르게 설정되었는지 확인
- Google AI Studio에서 API 키가 활성화되어 있는지 확인
- API 키에 충분한 할당량이 남아있는지 확인

### 네트워크 오류
- 인터넷 연결 상태 확인
- 방화벽이나 프록시 설정 확인
- CORS 정책으로 인한 문제일 경우 로컬 웹서버 사용

### 이야기 생성 실패
- 입력 텍스트가 10자 이상인지 확인
- 입력 텍스트가 500자 이하인지 확인
- 다른 문장으로 다시 시도

## 📝 라이선스

이 프로젝트는 MIT 라이선스 하에 배포됩니다.

## 🤝 기여하기

버그 리포트나 기능 제안은 언제든 환영합니다!

---

**Powered by Google Gemini AI** 🤖✨
