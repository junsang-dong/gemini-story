// 전역 변수
let generatedScript = '';
let scriptHistory = [];

// 페이지 로드 시 초기화
document.addEventListener('DOMContentLoaded', function() {
    loadHistory();
    initializeFormPersistence();
    setupEventListeners();
});

// 이벤트 리스너 설정
function setupEventListeners() {
    // 폼 제출 이벤트
    document.getElementById('scriptForm').addEventListener('submit', async function(e) {
        e.preventDefault();
        await generateScript();
    });

    // 주제 입력란 포커스 이벤트
    document.getElementById('topic').addEventListener('focus', function() {
        if (this.value === '') {
            const randomTopic = sampleTopics[Math.floor(Math.random() * sampleTopics.length)];
            this.placeholder = `예: ${randomTopic}`;
        }
    });

    // API 키 저장 토글 (선택사항)
    const apiKeyInput = document.getElementById('apiKey');
    apiKeyInput.addEventListener('blur', function() {
        // API 키는 보안상 저장하지 않음
        sessionStorage.setItem('tempApiKey', this.value);
    });

    // 세션 스토리지에서 임시 API 키 복원
    const tempApiKey = sessionStorage.getItem('tempApiKey');
    if (tempApiKey) {
        apiKeyInput.value = tempApiKey;
    }
}

// 예시 주제 목록
const sampleTopics = [
    "직장인을 위한 5분 스트레칭 루틴",
    "초보자도 가능한 3가지 파스타 레시피",
    "스마트폰으로 인생샷 찍는 비법 5가지",
    "집에서 쉽게 만드는 카페 라떼",
    "옷장 정리의 신 - 미니멀 라이프 팁",
    "하루 10분으로 영어 실력 늘리기",
    "반려동물과 함께하는 홈트레이닝",
    "돈 안들이고 방 꾸미기 아이디어",
    "면접 합격률 높이는 3가지 비법",
    "집중력 향상시키는 공부법",
    "건강한 다이어트 식단 짜기",
    "부업으로 월 100만원 버는 방법"
];

// 대본 생성 함수
async function generateScript() {
    const apiKey = document.getElementById('apiKey').value.trim();
    const topic = document.getElementById('topic').value.trim();
    const style = document.getElementById('style').value;
    const duration = document.getElementById('duration').value;
    const target = document.getElementById('target').value;
    const keywords = document.getElementById('keywords').value.trim();

    // 유효성 검사
    if (!apiKey || !topic || !style || !duration || !target) {
        showError('필수 항목을 모두 입력해주세요!');
        return;
    }

    // UI 상태 변경
    setLoadingState(true);

    // 프롬프트 생성
    const prompt = createPrompt(topic, style, duration, target, keywords);

    try {
        const response = await callGeminiAPI(apiKey, prompt);
        
        if (response.candidates && response.candidates[0] && response.candidates[0].content) {
            generatedScript = response.candidates[0].content.parts[0].text;
            displayScript(generatedScript);
            saveToHistory(topic, style, duration, target, generatedScript);
        } else {
            throw new Error('응답 데이터 형식이 올바르지 않습니다.');
        }

    } catch (error) {
        console.error('Error:', error);
        handleError(error);
    } finally {
        setLoadingState(false);
    }
}

// Gemini API 호출
async function callGeminiAPI(apiKey, prompt) {
    const response = await fetch(`https://generativelanguage.googleapis.com/v1beta/models/gemini-pro:generateContent?key=${apiKey}`, {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json',
        },
        body: JSON.stringify({
            contents: [{
                parts: [{
                    text: prompt
                }]
            }],
            generationConfig: {
                temperature: 0.8,
                topK: 40,
                topP: 0.95,
                maxOutputTokens: 2048,
            },
            safetySettings: [
                {
                    category: "HARM_CATEGORY_HARASSMENT",
                    threshold: "BLOCK_MEDIUM_AND_ABOVE"
                },
                {
                    category: "HARM_CATEGORY_HATE_SPEECH",
                    threshold: "BLOCK_MEDIUM_AND_ABOVE"
                },
                {
                    category: "HARM_CATEGORY_SEXUALLY_EXPLICIT",
                    threshold: "BLOCK_MEDIUM_AND_ABOVE"
                },
                {
                    category: "HARM_CATEGORY_DANGEROUS_CONTENT",
                    threshold: "BLOCK_MEDIUM_AND_ABOVE"
                }
            ]
        })
    });

    if (!response.ok) {
        const errorData = await response.json().catch(() => null);
        if (response.status === 400) {
            throw new Error('API 키가 유효하지 않습니다. 올바른 Gemini API 키를 입력해주세요.');
        } else if (response.status === 429) {
            throw new Error('API 요청 한도를 초과했습니다. 잠시 후 다시 시도해주세요.');
        } else {
            throw new Error(`API 요청 실패: ${response.status} ${errorData?.error?.message || ''}`);
        }
    }

    return await response.json();
}

// 프롬프트 생성 함수
function createPrompt(topic, style, duration, target, keywords) {
    const keywordText = keywords ? `\n추가 키워드: ${keywords}` : '';
    
    return `당신은 전문적인 쇼츠 영상 대본 작가입니다. 다음 조건에 맞는 흥미로운 쇼츠 영상 대본을 작성해주세요.

[영상 정보]
주제: ${topic}
스타일: ${style}
길이: ${duration}
타겟 연령대: ${target}${keywordText}

[대본 작성 가이드라인]
1. 첫 3초 안에 시청자의 관심을 끌 수 있는 강력한 훅(Hook) 포함
2. ${style} 스타일에 맞는 톤앤매너 사용
3. ${duration} 길이에 맞는 적절한 분량과 페이싱
4. ${target} 연령대가 공감할 수 있는 언어와 내용 사용
5. 명확한 구조: 도입부 → 전개부 → 마무리부
6. 시각적 요소와 자막, 효과음 제안 포함
7. 바이럴 요소와 참여 유도 요소 포함
8. 해시태그 추천 포함

[출력 형식]
**🎬 제목: [매력적인 제목]**

**⏱️ 영상 길이: ${duration}**

**📝 대본:**
[시간대별 대본 내용을 자연스럽게 작성]
- 0-3초: [강력한 훅]
- 이후 시간대별로 구성

**🎥 연출 노트:**
[카메라 앵글, 자막, 효과음, 편집 포인트 등 제안]

**🎨 비주얼 가이드:**
[화면 구성, 색감, 그래픽 요소 등]

**#️⃣ 추천 해시태그:**
[관련 해시태그 5-10개]

**📊 예상 효과:**
[기대할 수 있는 반응이나 효과]

한국어로 자연스럽고 매력적인 대본을 작성해주세요.`;
}

// 대본 표시 함수
function displayScript(script) {
    document.getElementById('scriptContent').textContent = script;
    const resultDiv = document.getElementById('result');
    resultDiv.classList.add('active');
    resultDiv.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

// 대본 복사 함수
function copyScript() {
    if (!generatedScript) {
        showError('복사할 대본이 없습니다.');
        return;
    }

    navigator.clipboard.writeText(generatedScript).then(function() {
        const copyBtn = document.querySelector('.copy-btn');
        const originalText = copyBtn.textContent;
        copyBtn.textContent = '✅ 복사됨!';
        copyBtn.classList.add('copied');
        
        setTimeout(() => {
            copyBtn.textContent = originalText;
            copyBtn.classList.remove('copied');
        }, 2000);
    }).catch(function(err) {
        showError('복사에 실패했습니다. 수동으로 복사해주세요.');
        console.error('복사 오류:', err);
    });
}

// 대본 다운로드 함수
function downloadScript() {
    if (!generatedScript) {
        showError('다운로드할 대본이 없습니다.');
        return;
    }

    const topic = document.getElementById('topic').value.trim();
    const timestamp = new Date().toISOString().slice(0, 10);
    const filename = `쇼츠대본_${topic.substring(0, 20)}_${timestamp}.txt`;
    
    const blob = new Blob([generatedScript], { type: 'text/plain;charset=utf-8' });
    const url = window.URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    window.URL.revokeObjectURL(url);
}

// 히스토리 저장
function saveToHistory(topic, style, duration, target, script) {
    const historyItem = {
        id: Date.now(),
        topic: topic,
        style: style,
        duration: duration,
        target: target,
        script: script,
        timestamp: new Date().toLocaleString('ko-KR')
    };

    scriptHistory.unshift(historyItem);
    
    // 최대 10개까지만 저장
    if (scriptHistory.length > 10) {
        scriptHistory = scriptHistory.slice(0, 10);
    }

    localStorage.setItem('scriptHistory', JSON.stringify(scriptHistory));
    updateHistoryDisplay();
}

// 히스토리 불러오기
function loadHistory() {
    const saved = localStorage.getItem('scriptHistory');
    if (saved) {
        scriptHistory = JSON.parse(saved);
        updateHistoryDisplay();
    }
}

// 히스토리 표시 업데이트
function updateHistoryDisplay() {
    const historyList = document.getElementById('historyList');
    const historyDiv = document.getElementById('history');
    
    if (scriptHistory.length === 0) {
        historyDiv.classList.remove('active');
        return;
    }

    historyDiv.classList.add('active');
    
    historyList.innerHTML = scriptHistory.map(item => `
        <div class="history-item" onclick="loadFromHistory(${item.id})">
            <div class="history-item-title">${item.topic}</div>
            <div class="history-item-meta">
                ${item.style} | ${item.duration} | ${item.target} | ${item.timestamp}
            </div>
        </div>
    `).join('');

    // 히스토리 클리어 버튼 추가
    if (scriptHistory.length > 0 && !document.querySelector('.clear-history')) {
        const clearBtn = document.createElement('button');
        clearBtn.className = 'clear-history';
        clearBtn.textContent = '기록 모두 삭제';
        clearBtn.onclick = clearHistory;
        historyDiv.appendChild(clearBtn);
    }
}

// 히스토리에서 불러오기
function loadFromHistory(id) {
    const item = scriptHistory.find(h => h.id === id);
    if (item) {
        document.getElementById('topic').value = item.topic;
        document.getElementById('style').value = item.style;
        document.getElementById('duration').value = item.duration;
        document.getElementById('target').value = item.target;
        generatedScript = item.script;
        displayScript(item.script);
    }
}

// 히스토리 삭제
function clearHistory() {
    if (confirm('모든 기록을 삭제하시겠습니까?')) {
        scriptHistory = [];
        localStorage.removeItem('scriptHistory');
        updateHistoryDisplay();
    }
}

// 로딩 상태 설정
function setLoadingState(isLoading) {
    const generateBtn = document.getElementById('generateBtn');
    const loadingDiv = document.getElementById('loading');
    const resultDiv = document.getElementById('result');
    
    if (isLoading) {
        generateBtn.disabled = true;
        loadingDiv.classList.add('active');
        resultDiv.classList.remove('active');
    } else {
        generateBtn.disabled = false;
        loadingDiv.classList.remove('active');
    }
}

// 에러 표시
function showError(message) {
    const resultDiv = document.getElementById('result');
    resultDiv.innerHTML = `<div class="error">⚠️ ${message}</div>`;
    resultDiv.classList.add('active');
    resultDiv.scrollIntoView({ behavior: 'smooth' });
}

// 에러 처리
function handleError(error) {
    let message = '대본 생성 중 오류가 발생했습니다.';
    
    if (error.message.includes('API 키')) {
        message = error.message;
    } else if (error.message.includes('한도')) {
        message = error.message;
    } else if (error.message.includes('네트워크')) {
        message = '네트워크 연결을 확인해주세요.';
    } else {
        message += ` (${error.message})`;
    }
    
    showError(message);
}

// 폼 입력값 저장 및 복원
function initializeFormPersistence() {
    const inputs = ['topic', 'style', 'duration', 'target', 'keywords'];
    
    inputs.forEach(id => {
        const element = document.getElementById(id);
        
        // 저장된 값 불러오기
        const saved = localStorage.getItem(`form_${id}`);
        if (saved) {
            element.value = saved;
        }
        
        // 값 변경시 저장
        element.addEventListener('change', function() {
            localStorage.setItem(`form_${id}`, this.value);
        });
    });
}