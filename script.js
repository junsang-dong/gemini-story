// DOM 요소들
const storyInput = document.getElementById('story-input');
const generateBtn = document.getElementById('generate-btn');
const clearBtn = document.getElementById('clear-btn');
const copyBtn = document.getElementById('copy-btn');
const resultSection = document.getElementById('result-section');
const storyResult = document.getElementById('story-result');
const errorSection = document.getElementById('error-section');
const errorMessage = document.getElementById('error-message');
const charCount = document.querySelector('.char-count');
const minChars = document.querySelector('.min-chars');

// 상태 관리
let isLoading = false;
let currentStory = '';

// 초기화
document.addEventListener('DOMContentLoaded', function() {
    initializeApp();
});

function initializeApp() {
    // 입력창 자동 포커스
    storyInput.focus();
    
    // 이벤트 리스너 등록
    setupEventListeners();
    
    // 입력 검증 초기화
    validateInput();
}

function setupEventListeners() {
    // 텍스트 입력 이벤트
    storyInput.addEventListener('input', handleInputChange);
    
    // Enter 키 이벤트 (Ctrl+Enter로 실행)
    storyInput.addEventListener('keydown', handleKeyDown);
    
    // 버튼 클릭 이벤트
    generateBtn.addEventListener('click', handleGenerateStory);
    clearBtn.addEventListener('click', handleClearAll);
    copyBtn.addEventListener('click', handleCopyStory);
}

function handleInputChange() {
    validateInput();
    updateCharCount();
}

function handleKeyDown(event) {
    // Ctrl+Enter 또는 Cmd+Enter로 실행
    if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') {
        event.preventDefault();
        if (!generateBtn.disabled && !isLoading) {
            handleGenerateStory();
        }
    }
}

function validateInput() {
    const text = storyInput.value.trim();
    const isValid = text.length >= 10;
    
    generateBtn.disabled = !isValid || isLoading;
    
    // 최소 글자수 안내 업데이트
    if (text.length > 0 && text.length < 10) {
        minChars.style.color = '#DC143C';
        minChars.textContent = `최소 ${10 - text.length}자 더 입력해주세요`;
    } else {
        minChars.style.color = 'var(--text-dark)';
        minChars.textContent = '최소 10자 이상 입력해주세요';
    }
}

function updateCharCount() {
    const text = storyInput.value;
    const count = text.length;
    charCount.textContent = `${count} / 500자`;
    
    // 글자수에 따른 색상 변경
    if (count > 500) {
        charCount.style.color = '#DC143C';
    } else if (count > 400) {
        charCount.style.color = '#FF8C00';
    } else {
        charCount.style.color = 'var(--primary-color)';
    }
}

async function handleGenerateStory() {
    const userInput = storyInput.value.trim();
    
    if (!userInput || userInput.length < 10) {
        showError('최소 10자 이상의 텍스트를 입력해주세요.');
        return;
    }
    
    if (userInput.length > 500) {
        showError('입력 텍스트가 너무 깁니다. 500자 이하로 입력해주세요.');
        return;
    }
    
    try {
        setLoadingState(true);
        hideError();
        hideResult();
        
        const story = await generateStory(userInput);
        currentStory = story;
        showResult(story);
        
    } catch (error) {
        console.error('스토리 생성 오류:', error);
        console.error('에러 상세 정보:', {
            name: error.name,
            message: error.message,
            stack: error.stack
        });
        showError(getErrorMessage(error));
    } finally {
        setLoadingState(false);
    }
}

async function generateStory(userInput) {
    // API 호출을 위한 프롬프트 생성
    const prompt = PROMPT_TEMPLATE(userInput);
    
    try {
        // 직접 Gemini API 호출 (CORS 우회를 위해 no-cors 모드 사용)
        const response = await fetch(`https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key=${GEMINI_API_KEY}`, {
            method: 'POST',
            mode: 'cors',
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
                    maxOutputTokens: 1000
                }
            })
        });
        
        if (!response.ok) {
            const errorData = await response.json().catch(() => ({}));
            console.error('API 에러 응답:', errorData);
            
            if (response.status === 503) {
                throw new Error('Gemini API가 현재 과부하 상태입니다. 잠시 후 다시 시도해주세요.');
            } else if (response.status === 429) {
                throw new Error('요청 한도를 초과했습니다. 잠시 후 다시 시도해주세요.');
            } else if (response.status === 403) {
                throw new Error('API 키 권한이 없습니다. API 키를 확인해주세요.');
            } else {
                throw new Error(`API 요청 실패: ${response.status} ${response.statusText}`);
            }
        }
        
        const data = await response.json();
        console.log('API 응답 데이터:', data);
        
        if (!data.candidates || 
            !data.candidates[0] || 
            !data.candidates[0].content ||
            !data.candidates[0].content.parts ||
            !data.candidates[0].content.parts[0] ||
            !data.candidates[0].content.parts[0].text) {
            throw new Error('API 응답 형식이 올바르지 않습니다.');
        }
        
        const generatedText = data.candidates[0].content.parts[0].text.trim();
        
        if (!generatedText) {
            throw new Error('생성된 이야기가 비어있습니다.');
        }
        
        return generatedText;
        
    } catch (error) {
        console.error('API 호출 에러:', error);
        if (error.name === 'TypeError' && error.message.includes('fetch')) {
            throw new Error('네트워크 연결을 확인해주세요.');
        }
        if (error.message.includes('CORS')) {
            throw new Error('CORS 정책으로 인한 오류입니다. 브라우저 설정을 확인해주세요.');
        }
        throw error;
    }
}

function setLoadingState(loading) {
    isLoading = loading;
    generateBtn.disabled = loading || storyInput.value.trim().length < 10;
    
    const btnText = generateBtn.querySelector('.btn-text');
    const spinner = generateBtn.querySelector('.loading-spinner');
    
    if (loading) {
        btnText.style.opacity = '0';
        spinner.style.display = 'block';
        generateBtn.style.cursor = 'not-allowed';
    } else {
        btnText.style.opacity = '1';
        spinner.style.display = 'none';
        generateBtn.style.cursor = 'pointer';
    }
}

function showResult(story) {
    storyResult.textContent = story;
    resultSection.style.display = 'block';
    clearBtn.style.display = 'inline-block';
    
    // 부드러운 페이드인 애니메이션
    resultSection.style.opacity = '0';
    resultSection.style.transform = 'translateY(20px)';
    
    setTimeout(() => {
        resultSection.style.transition = 'all 0.6s ease-out';
        resultSection.style.opacity = '1';
        resultSection.style.transform = 'translateY(0)';
    }, 100);
}

function hideResult() {
    resultSection.style.display = 'none';
    clearBtn.style.display = 'none';
}

function showError(message) {
    errorMessage.textContent = message;
    errorSection.style.display = 'block';
    
    // 에러 메시지 애니메이션
    errorSection.style.opacity = '0';
    errorSection.style.transform = 'translateY(20px)';
    
    setTimeout(() => {
        errorSection.style.transition = 'all 0.6s ease-out';
        errorSection.style.opacity = '1';
        errorSection.style.transform = 'translateY(0)';
    }, 100);
}

function hideError() {
    errorSection.style.display = 'none';
}

function getErrorMessage(error) {
    // config.js의 ERROR_MESSAGES 객체 사용
    if (error.message.includes('API 키')) {
        return ERROR_MESSAGES.NO_API_KEY;
    } else if (error.message.includes('네트워크')) {
        return ERROR_MESSAGES.NETWORK_ERROR;
    } else if (error.message.includes('API 요청 실패') || error.message.includes('서버에 문제가 발생했습니다')) {
        return ERROR_MESSAGES.API_ERROR;
    } else if (error.message.includes('생성된 이야기가 비어있습니다')) {
        return ERROR_MESSAGES.EMPTY_STORY;
    } else if (error.message.includes('요청 한도를 초과했습니다')) {
        return ERROR_MESSAGES.RATE_LIMIT;
    } else if (error.message.includes('일일 사용량을 초과했습니다')) {
        return ERROR_MESSAGES.QUOTA_EXCEEDED;
    } else {
        return ERROR_MESSAGES.UNKNOWN_ERROR;
    }
}

function handleClearAll() {
    // 입력창 초기화
    storyInput.value = '';
    storyInput.focus();
    
    // 상태 초기화
    currentStory = '';
    hideResult();
    hideError();
    
    // UI 업데이트
    validateInput();
    updateCharCount();
    
    // 애니메이션 효과
    storyInput.style.transform = 'scale(0.98)';
    setTimeout(() => {
        storyInput.style.transform = 'scale(1)';
    }, 150);
}

async function handleCopyStory() {
    if (!currentStory) {
        showError('복사할 이야기가 없습니다.');
        return;
    }
    
    try {
        await navigator.clipboard.writeText(currentStory);
        
        // 복사 성공 피드백
        const originalText = copyBtn.textContent;
        copyBtn.textContent = '✅ 복사됨!';
        copyBtn.style.background = 'linear-gradient(135deg, #32CD32 0%, #228B22 100%)';
        
        setTimeout(() => {
            copyBtn.textContent = originalText;
            copyBtn.style.background = 'linear-gradient(135deg, #6B8E23 0%, #556B2F 100%)';
        }, 2000);
        
    } catch (error) {
        console.error('복사 실패:', error);
        showError('복사에 실패했습니다. 수동으로 복사해주세요.');
    }
}

// 유틸리티 함수들
function debounce(func, wait) {
    let timeout;
    return function executedFunction(...args) {
        const later = () => {
            clearTimeout(timeout);
            func(...args);
        };
        clearTimeout(timeout);
        timeout = setTimeout(later, wait);
    };
}

// 입력 검증을 디바운스 처리
const debouncedValidate = debounce(validateInput, 300);
storyInput.addEventListener('input', debouncedValidate);

// 페이지 로드 시 애니메이션
window.addEventListener('load', function() {
    document.body.style.opacity = '0';
    document.body.style.transition = 'opacity 0.5s ease-in';
    
    setTimeout(() => {
        document.body.style.opacity = '1';
    }, 100);
});
