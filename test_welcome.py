from flask import Flask, request, jsonify
from logger import setup_logger

app = Flask(__name__)

# Set up logger
logger = setup_logger()

@app.route('/welcome', methods=['GET'])
def welcome():
    """
    Returns a welcome message
    """
    logger.info(f"Request received: {request.method} {request.path}")
    return jsonify({'message': 'Welcome to the Image Similarity App!'})

if __name__ == '__main__':
    app.run(debug=True, port=5001)
