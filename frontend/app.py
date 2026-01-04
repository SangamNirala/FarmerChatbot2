"""
Flask Frontend for Agriculture Chatbot
Simple chatbot interface to interact with the FastAPI backend
"""

from flask import Flask, render_template, request, jsonify
import requests
import os
from datetime import datetime

app = Flask(__name__)

# Backend API configuration
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8002")

@app.route('/')
def index():
    """Render the main chatbot page"""
    return render_template('index.html')

@app.route('/api/chat', methods=['POST'])
def chat():
    """
    Handle chat messages from the frontend
    Forward to backend API and return response
    """
    try:
        data = request.get_json()
        user_message = data.get('message', '').strip()
        
        if not user_message:
            return jsonify({
                'success': False,
                'error': 'Message cannot be empty'
            }), 400
        
        # Call backend API
        response = requests.post(
            f"{BACKEND_URL}/query",
            json={"question": user_message},
            timeout=30
        )
        
        if response.status_code == 200:
            backend_data = response.json()
            return jsonify({
                'success': True,
                'answer': backend_data.get('answer', 'No answer received'),
                'intent': backend_data.get('intent', 'unknown'),
                'confidence': backend_data.get('confidence', 0.0),
                'timestamp': datetime.now().isoformat()
            })
        else:
            return jsonify({
                'success': False,
                'error': f'Backend error: {response.status_code}'
            }), response.status_code
            
    except requests.exceptions.Timeout:
        return jsonify({
            'success': False,
            'error': 'Request timeout. Please try again.'
        }), 504
    except requests.exceptions.ConnectionError:
        return jsonify({
            'success': False,
            'error': 'Cannot connect to backend. Please ensure the backend is running.'
        }), 503
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'An error occurred: {str(e)}'
        }), 500

@app.route('/api/health', methods=['GET'])
def health():
    """Check health of both frontend and backend"""
    try:
        backend_response = requests.get(f"{BACKEND_URL}/health", timeout=5)
        backend_healthy = backend_response.status_code == 200
        
        return jsonify({
            'frontend': 'healthy',
            'backend': 'healthy' if backend_healthy else 'unhealthy',
            'backend_url': BACKEND_URL
        })
    except:
        return jsonify({
            'frontend': 'healthy',
            'backend': 'unhealthy',
            'backend_url': BACKEND_URL
        })

if __name__ == '__main__':
    port = int(os.getenv('FRONTEND_PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=True)
