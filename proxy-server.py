#!/usr/bin/env python3
"""
Gemini API 프록시 서버
CORS 문제를 해결하기 위한 간단한 프록시 서버
"""

from http.server import HTTPServer, BaseHTTPRequestHandler
import urllib.request
import urllib.parse
import json
import os

class ProxyHandler(BaseHTTPRequestHandler):
    def do_OPTIONS(self):
        # CORS preflight 요청 처리
        self.send_response(200)
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.end_headers()
    
    def do_POST(self):
        if self.path == '/api/generate':
            try:
                # 요청 본문 읽기
                content_length = int(self.headers['Content-Length'])
                post_data = self.rfile.read(content_length)
                request_data = json.loads(post_data.decode('utf-8'))
                
                # Gemini API 호출
                api_key = os.getenv('GEMINI_API_KEY', 'AIzaSyCLw1cUXbOTQFR0KsS1mHK8kiOLEPeUcg0')
                api_url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={api_key}"
                
                # API 요청 데이터 구성
                api_request_data = {
                    "contents": [{
                        "parts": [{
                            "text": request_data.get('prompt', '')
                        }]
                    }],
                    "generationConfig": {
                        "temperature": 0.8,
                        "topK": 40,
                        "topP": 0.95,
                        "maxOutputTokens": 1000
                    }
                }
                
                # API 호출
                req = urllib.request.Request(
                    api_url,
                    data=json.dumps(api_request_data).encode('utf-8'),
                    headers={'Content-Type': 'application/json'}
                )
                
                with urllib.request.urlopen(req) as response:
                    api_response = response.read().decode('utf-8')
                    api_data = json.loads(api_response)
                
                # CORS 헤더와 함께 응답 전송
                self.send_response(200)
                self.send_header('Access-Control-Allow-Origin', '*')
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(api_response.encode('utf-8'))
                
            except Exception as e:
                print(f"에러 발생: {e}")
                self.send_response(500)
                self.send_header('Access-Control-Allow-Origin', '*')
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                error_response = json.dumps({
                    "error": str(e)
                })
                self.wfile.write(error_response.encode('utf-8'))
        else:
            self.send_response(404)
            self.end_headers()
    
    def do_GET(self):
        if self.path == '/':
            # index.html 서빙
            try:
                with open('index.html', 'r', encoding='utf-8') as f:
                    content = f.read()
                self.send_response(200)
                self.send_header('Content-Type', 'text/html; charset=utf-8')
                self.end_headers()
                self.wfile.write(content.encode('utf-8'))
            except FileNotFoundError:
                self.send_response(404)
                self.end_headers()
        elif self.path.endswith('.css'):
            # CSS 파일 서빙
            try:
                with open(self.path[1:], 'r', encoding='utf-8') as f:
                    content = f.read()
                self.send_response(200)
                self.send_header('Content-Type', 'text/css')
                self.end_headers()
                self.wfile.write(content.encode('utf-8'))
            except FileNotFoundError:
                self.send_response(404)
                self.end_headers()
        elif self.path.endswith('.js'):
            # JavaScript 파일 서빙
            try:
                with open(self.path[1:], 'r', encoding='utf-8') as f:
                    content = f.read()
                self.send_response(200)
                self.send_header('Content-Type', 'application/javascript')
                self.end_headers()
                self.wfile.write(content.encode('utf-8'))
            except FileNotFoundError:
                self.send_response(404)
                self.end_headers()
        else:
            self.send_response(404)
            self.end_headers()

if __name__ == '__main__':
    port = 8000
    server = HTTPServer(('localhost', port), ProxyHandler)
    print(f"프록시 서버가 http://localhost:{port} 에서 실행 중입니다...")
    print("Ctrl+C를 눌러 서버를 중지하세요.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n서버가 중지되었습니다.")
        server.shutdown()
