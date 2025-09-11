// Gemini API 설정
// Google AI Studio에서 발급받은 API 키를 여기에 입력하세요
// https://makersuite.google.com/app/apikey

const GEMINI_API_KEY = 'AIzaSyCLw1cUXbOTQFR0KsS1mHK8kiOLEPeUcg0';

// API 설정 검증
if (GEMINI_API_KEY === 'YOUR_GEMINI_API_KEY_HERE' || !GEMINI_API_KEY) {
    console.warn('⚠️ Gemini API 키가 설정되지 않았습니다.');
    console.log('📝 API 키 설정 방법:');
    console.log('1. https://makersuite.google.com/app/apikey 방문');
    console.log('2. Google 계정으로 로그인');
    console.log('3. "Create API Key" 클릭');
    console.log('4. 생성된 API 키를 이 파일의 GEMINI_API_KEY 변수에 입력');
    console.log('5. 파일 저장 후 웹페이지 새로고침');
}

// API 엔드포인트 설정 (최신 버전)
const GEMINI_API_ENDPOINT = 'https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent';

// 생성 설정
const GENERATION_CONFIG = {
    temperature: 0.8,        // 창의성 수준 (0.0 ~ 1.0)
    topK: 40,               // 토큰 선택 다양성
    topP: 0.95,             // 누적 확률 임계값
    maxOutputTokens: 1000,  // 최대 출력 토큰 수
    stopSequences: []       // 중지 시퀀스
};

// 프롬프트 템플릿
const PROMPT_TEMPLATE = (userInput) => {
    return `다음 문장으로 시작하는 흥미롭고 창의적인 이야기를 500자 내외로 완성해주세요. 

요구사항:
- 감동적이고 희망적인 메시지를 담고 있어야 합니다
- 자연스럽고 읽기 쉬운 문체로 작성해주세요
- 적절한 갈등과 해결 과정을 포함해주세요
- 마무리는 긍정적이고 의미있게 해주세요

시작 문장: "${userInput}"

이야기:`;
};

// 에러 메시지 상수
const ERROR_MESSAGES = {
    NO_API_KEY: 'API 키가 설정되지 않았습니다. config.js 파일을 확인해주세요.',
    NETWORK_ERROR: '네트워크 연결을 확인해주세요.',
    API_ERROR: '서버에 문제가 발생했습니다. 잠시 후 다시 시도해주세요.',
    INVALID_RESPONSE: '서버 응답이 올바르지 않습니다.',
    EMPTY_STORY: '이야기 생성에 실패했습니다. 다른 문장으로 다시 시도해주세요.',
    RATE_LIMIT: '요청 한도를 초과했습니다. 잠시 후 다시 시도해주세요.',
    QUOTA_EXCEEDED: '일일 사용량을 초과했습니다. 내일 다시 시도해주세요.',
    UNKNOWN_ERROR: '예상치 못한 오류가 발생했습니다. 다시 시도해주세요.'
};

// API 키 유효성 검사
function validateApiKey() {
    return GEMINI_API_KEY && 
           GEMINI_API_KEY !== 'YOUR_GEMINI_API_KEY_HERE' && 
           GEMINI_API_KEY.length > 0;
}

// API 호출 함수 (대안 구현)
async function callGeminiAPI(prompt) {
    if (!validateApiKey()) {
        throw new Error(ERROR_MESSAGES.NO_API_KEY);
    }
    
    const requestBody = {
        contents: [{
            parts: [{
                text: prompt
            }]
        }],
        generationConfig: GENERATION_CONFIG
    };
    
    try {
        console.log('API 호출 시작:', {
            endpoint: GEMINI_API_ENDPOINT,
            apiKey: GEMINI_API_KEY ? `${GEMINI_API_KEY.substring(0, 10)}...` : 'undefined',
            requestBody: requestBody
        });
        
        const response = await fetch(`${GEMINI_API_ENDPOINT}?key=${GEMINI_API_KEY}`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify(requestBody)
        });
        
        console.log('API 응답 상태:', response.status, response.statusText);
        
        if (!response.ok) {
            const errorData = await response.json().catch(() => ({}));
            console.error('API 에러 응답:', {
                status: response.status,
                statusText: response.statusText,
                errorData: errorData
            });
            
            switch (response.status) {
                case 400:
                    throw new Error(ERROR_MESSAGES.INVALID_RESPONSE);
                case 429:
                    throw new Error(ERROR_MESSAGES.RATE_LIMIT);
                case 403:
                    if (errorData.error?.message?.includes('quota')) {
                        throw new Error(ERROR_MESSAGES.QUOTA_EXCEEDED);
                    }
                    throw new Error(ERROR_MESSAGES.API_ERROR);
                default:
                    throw new Error(ERROR_MESSAGES.API_ERROR);
            }
        }
        
        const data = await response.json();
        
        if (!data.candidates || 
            !data.candidates[0] || 
            !data.candidates[0].content ||
            !data.candidates[0].content.parts ||
            !data.candidates[0].content.parts[0] ||
            !data.candidates[0].content.parts[0].text) {
            throw new Error(ERROR_MESSAGES.INVALID_RESPONSE);
        }
        
        const generatedText = data.candidates[0].content.parts[0].text.trim();
        
        if (!generatedText) {
            throw new Error(ERROR_MESSAGES.EMPTY_STORY);
        }
        
        return generatedText;
        
    } catch (error) {
        if (error.name === 'TypeError' && error.message.includes('fetch')) {
            throw new Error(ERROR_MESSAGES.NETWORK_ERROR);
        }
        throw error;
    }
}

// 설정 내보내기 (다른 파일에서 사용할 수 있도록)
if (typeof module !== 'undefined' && module.exports) {
    module.exports = {
        GEMINI_API_KEY,
        GEMINI_API_ENDPOINT,
        GENERATION_CONFIG,
        PROMPT_TEMPLATE,
        ERROR_MESSAGES,
        validateApiKey,
        callGeminiAPI
    };
}
